"""Hands-free voice for the rover: "Hey Simon, where is the chair?" -> a spoken answer in < 1 s.

Pipeline (one mic stream, nothing leaves the Pi until the wake word):

1. ``arecord`` streams 16 kHz mono from the USB speakerphone; the last few seconds stay in a
   ring buffer.
2. Wake word, offline: Vosk (small English model) with a tiny grammar listens for "hey simon".
3. On wake: a short chime, and the audio from just before the wake word onwards streams to
   ElevenLabs **Scribe v2 Realtime**; its server-side VAD commits the question ~0.4 s after you
   stop talking (measured on the car).  "Hey Simon where is the chair" in one breath works.
4. The question goes to the rover's answerer: LOCUS on the ESP32-S3 for where / when / what
   (milliseconds), Claude over LOCI Cloud for anything else.
5. ElevenLabs **Flash v2.5** streams raw PCM straight into ``aplay`` (first audio ~0.2-0.3 s).

Fallbacks: no key / no network -> local Whisper (tiny.en) for the question and Piper for the
answer.  Slower (seconds) but never silent.  The mic is ignored while the rover speaks, so it
does not wake itself up.

Env (all optional): ``LOCI_ROVER_VOICE`` (on|off), ``LOCI_VOICE_DEVICE`` (ALSA card name or
``auto`` = the first USB audio card), ``LOCI_VOICE_VOLUME`` (percent, default 50),
``LOCI_VOICE_WAKE`` (comma list, default "hey simon,hi simon,okay simon"),
``LOCI_VOSK_MODEL``, ``ELEVENLABS_API_KEY``, ``ELEVENLABS_VOICE_ID``,
``LOCI_VOICE_SILENCE_S`` (end-of-question silence, default 0.5), ``PIPER_MODEL_PATH``.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import json
import logging
import math
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

RATE = 16000
CHUNK = 3200  # 100 ms of s16le mono
TTS_RATE = 22050
DEFAULT_VOICE = "JBFqnCBsd6RMkjVDRZzb"  # "George"; ElevenLabs retires default voices 2026-12-31
#: the wake phrase at the start of a transcript: any one short word ("hey", "okay", or Scribe's
#: occasional "please") and then the name.
WAKE_STRIP = re.compile(
    r"^\s*(?:[a-z']{1,8}\s*[,.!]?\s*)?(?:simon|simmons?|salmon)\b[\s,.!?]*", re.I
)


def find_usb_card() -> str | None:
    """``plughw:CARD=<id>,DEV=0`` for the first USB audio card (the speakerphone)."""
    try:
        with open("/proc/asound/cards") as f:
            cards = f.read()
    except OSError:
        return None
    for m in re.finditer(r"^\s*(\d+)\s+\[(\w+)\s*\]:\s*USB-Audio", cards, re.M):
        return f"plughw:CARD={m.group(2)},DEV=0"
    return None


def chime(rate: int = TTS_RATE) -> bytes:
    """Two short rising notes (~180 ms), s16le mono."""
    out = []
    for f, dur in ((880, 0.07), (1320, 0.09)):
        t = np.arange(int(rate * dur)) / rate
        env = np.minimum(1, np.minimum(t, dur - t) / 0.01)
        out.append(0.25 * np.sin(2 * math.pi * f * t) * env)
    return (np.concatenate(out) * 32767).astype("<i2").tobytes()


@dataclass
class VoiceConfig:
    device: str = "auto"
    volume: int = 50
    wake: tuple[str, ...] = ("hey simon", "hi simon", "okay simon")
    vosk_model: str = os.path.expanduser("~/loci-handheld/models/vosk/vosk-model-small-en-us-0.15")
    eleven_key: str = ""
    voice_id: str = DEFAULT_VOICE
    silence_s: float = 0.5
    max_listen_s: float = 8.0
    piper_model: str = ""
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, env) -> VoiceConfig:
        return cls(
            device=env.get("LOCI_VOICE_DEVICE", "auto") or "auto",
            volume=int(env.get("LOCI_VOICE_VOLUME", "50") or 50),
            wake=tuple(
                w.strip().lower()
                for w in (env.get("LOCI_VOICE_WAKE") or "hey simon,hi simon,okay simon").split(",")
                if w.strip()
            ),
            vosk_model=env.get("LOCI_VOSK_MODEL", "")
            or os.path.expanduser("~/loci-handheld/models/vosk/vosk-model-small-en-us-0.15"),
            eleven_key=env.get("ELEVENLABS_API_KEY", "") or "",
            voice_id=env.get("ELEVENLABS_VOICE_ID", "") or DEFAULT_VOICE,
            silence_s=float(env.get("LOCI_VOICE_SILENCE_S", "0.5") or 0.5),
            piper_model=env.get("PIPER_MODEL_PATH", "") or "",
        )


class VoiceLoop:
    def __init__(self, cfg: VoiceConfig, answer: Callable[[str], dict]) -> None:
        self.cfg = cfg
        self.answer = answer
        self.device: str | None = None
        self.state = "starting"  # starting | idle | listening | thinking | speaking | error
        self.error: str | None = None
        self.wakes = 0
        self.turns = 0
        self.last: dict | None = None  # {id, heard, answer, engine, timings...}
        self._ring: collections.deque = collections.deque(maxlen=50)  # 5 s
        self._n = 0  # chunks ever appended to the ring
        self._live: collections.deque | None = None  # chunks for the active STT session
        self._cond = threading.Condition()
        self._mute_until = 0.0
        self._stop = threading.Event()
        self._http = None
        #: words Scribe should expect: the rover's object names (bias "couch" over "cow") + its name
        self.keyterms: list[str] = ["Simon"]
        self._whisper = None
        self._piper = None

    # -- lifecycle ------------------------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._run, name="voice", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        return {
            "state": self.state,
            "device": self.device,
            "error": self.error,
            "wakes": self.wakes,
            "turns": self.turns,
            "engine": "elevenlabs" if self.cfg.eleven_key else "local",
            "wake": list(self.cfg.wake),
            "last": self.last,
        }

    # -- audio io --------------------------------------------------------------------------
    def _set_volume(self) -> None:
        m = re.search(r"CARD=(\w+)", self.device or "")
        if not m:
            return
        with contextlib.suppress(Exception):
            subprocess.run(
                [
                    "amixer",
                    "-q",
                    "-c",
                    m.group(1),
                    "sset",
                    "Speaker",
                    f"{self.cfg.volume}%",
                    "unmute",
                ],
                timeout=3,
                check=False,
            )

    def _player(self, rate: int = TTS_RATE) -> subprocess.Popen:
        return subprocess.Popen(
            [
                "aplay",
                "-q",
                "-t",
                "raw",
                "-f",
                "S16_LE",
                "-r",
                str(rate),
                "-c",
                "1",
                "-D",
                self.device,
            ],
            stdin=subprocess.PIPE,
        )

    def _play(self, pcm: bytes, rate: int = TTS_RATE) -> None:
        p = self._player(rate)
        with contextlib.suppress(BrokenPipeError):
            p.stdin.write(pcm)
            p.stdin.close()
        p.wait()

    def _mic(self) -> None:
        """arecord -> ring buffer + live STT queue; restarts if the card goes away."""
        while not self._stop.is_set():
            dev = self.device
            proc = subprocess.Popen(
                [
                    "arecord",
                    "-q",
                    "-D",
                    dev,
                    "-f",
                    "S16_LE",
                    "-r",
                    str(RATE),
                    "-c",
                    "1",
                    "-t",
                    "raw",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            try:
                while not self._stop.is_set():
                    buf = proc.stdout.read(CHUNK)
                    if not buf:
                        break
                    with self._cond:
                        self._ring.append(buf)
                        self._n += 1
                        if self._live is not None:
                            self._live.append(buf)
                        self._cond.notify_all()
            finally:
                proc.kill()
            if not self._stop.is_set():
                self.error = "microphone stream ended; retrying"
                time.sleep(1.0)
                self.device = self._find_device() or dev

    def _find_device(self) -> str | None:
        return find_usb_card() if self.cfg.device == "auto" else self.cfg.device

    # -- main loop -----------------------------------------------------------------------
    def _run(self) -> None:
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except Exception as exc:
            self.state, self.error = "error", f"vosk missing: {exc}"
            logger.error("voice off: %s", self.error)
            return
        while not self._stop.is_set() and self.device is None:
            self.device = self._find_device()
            if self.device is None:
                self.state, self.error = "error", "no USB audio card"
                time.sleep(3)
        self._set_volume()
        SetLogLevel(-1)
        model = Model(self.cfg.vosk_model)
        grammar = sorted(set(self.cfg.wake) | {"simon", "[unk]"})
        rec = KaldiRecognizer(model, RATE, json.dumps(grammar))
        self._chime = chime()
        threading.Thread(target=self._mic, name="voice-mic", daemon=True).start()
        if self.cfg.eleven_key:
            self._warm()
        self.state, self.error = "idle", None
        logger.info("voice ready on %s, wake: %s", self.device, ", ".join(self.cfg.wake))
        read = 0
        while not self._stop.is_set():
            with self._cond:
                self._cond.wait_for(lambda r=read: self._n > r, timeout=1.0)
                chunks, read = self._since(read)
            if time.monotonic() < self._mute_until:
                continue  # our own voice / chime
            for c in chunks:
                if rec.AcceptWaveform(c):
                    text = json.loads(rec.Result()).get("text", "")
                else:
                    text = json.loads(rec.PartialResult()).get("partial", "")
                if any(w in text for w in self.cfg.wake):
                    rec.Reset()
                    self.wakes += 1
                    try:
                        self._turn()
                    except Exception as exc:
                        logger.exception("voice turn failed")
                        self.error = f"{type(exc).__name__}: {exc}"
                    self.state = "idle"
                    with self._cond:
                        read = self._seq()
                    rec.Reset()
                    break

    def _seq(self) -> int:
        return self._n

    def _since(self, read: int):
        """Chunks appended after sequence number ``read`` (bounded by the ring) and the new seq."""
        n = self._n
        k = min(len(self._ring), n - read)
        return (list(self._ring)[-k:] if k > 0 else []), n

    # -- one question ---------------------------------------------------------------------
    def _turn(self) -> None:
        t_wake = time.monotonic()
        self.state = "listening"
        preroll = list(self._ring)[-6:]  # ~0.6 s: words said right after "simon" in one breath
        with self._cond:
            self._live = collections.deque(preroll)
        threading.Thread(target=self._play, args=(self._chime,), daemon=True).start()
        try:
            heard, t_end = self._listen_eleven() if self.cfg.eleven_key else (None, None)
            engine_stt = "scribe"
            if heard is None:
                heard, t_end = self._listen_local()
                engine_stt = "whisper"
        finally:
            with self._cond:
                self._live = None
        question = WAKE_STRIP.sub("", heard or "").strip()
        t_heard = time.monotonic()
        if len(question.split()) < 2:
            self.last = {"id": self.turns, "heard": heard or "", "answer": None, "ignored": True}
            return
        self.state = "thinking"
        out = self.answer(question)
        text = out.get("answer") or "Sorry, I don't know."
        t_ans = time.monotonic()
        self.state = "speaking"
        first = self._speak(text)
        self.turns += 1
        self.last = {
            "id": self.turns,
            "heard": question,
            "answer": text,
            "engine": out.get("engine"),
            "labels": out.get("labels", []),
            "device_ms": out.get("device_ms"),
            "stt": engine_stt,
            "listen_s": round(t_heard - t_wake, 2),
            "stt_after_speech_ms": None if t_end is None else round((t_heard - t_end) * 1000),
            "answer_ms": round((t_ans - t_heard) * 1000, 1),
            "tts_first_audio_ms": None if first is None else round(first * 1000),
            "reply_ms": None if first is None else round((t_ans - t_heard + first) * 1000),
            # what the person waits: last word -> first sound of the answer
            "total_ms": None
            if first is None or t_end is None
            else round((t_ans - t_end + first) * 1000),
            "t": int(time.time() * 1000),
        }
        logger.info("voice: %r -> %r %s", question, text, self.last)

    def _next_chunks(self, timeout: float):
        with self._cond:
            self._cond.wait_for(lambda: self._live is None or len(self._live) > 0, timeout=timeout)
            if not self._live:
                return []
            out = list(self._live)
            self._live.clear()
            return out

    def _listen_eleven(self) -> tuple[str | None, float | None]:
        """Stream to Scribe v2 Realtime until it commits a transcript.  (text, t_last_voice)."""
        from urllib.parse import urlencode

        import websockets

        params = [
            ("model_id", "scribe_v2_realtime"),
            ("audio_format", "pcm_16000"),
            ("language_code", "en"),
            ("commit_strategy", "vad"),
            ("vad_silence_threshold_secs", str(self.cfg.silence_s)),
            ("vad_threshold", "0.4"),
            ("min_speech_duration_ms", "100"),
            ("min_silence_duration_ms", "100"),
        ] + [("keyterms", k) for k in self.keyterms]
        url = "wss://api.elevenlabs.io/v1/speech-to-text/realtime?" + urlencode(params)
        deadline = time.monotonic() + self.cfg.max_listen_s
        last_voice = [None]

        async def run():
            async with websockets.connect(
                url,
                additional_headers={"xi-api-key": self.cfg.eleven_key},
                max_size=None,
                open_timeout=4,
            ) as ws:
                hello = json.loads(await asyncio.wait_for(ws.recv(), 4))
                if hello.get("message_type") != "session_started":
                    raise RuntimeError(hello)
                loop = asyncio.get_running_loop()

                async def send():
                    while time.monotonic() < deadline:
                        chunks = await loop.run_in_executor(None, self._next_chunks, 0.3)
                        for c in chunks:
                            a = np.frombuffer(c, "<i2").astype(np.float32)
                            if np.sqrt((a * a).mean()) > 700:
                                last_voice[0] = time.monotonic()
                            await ws.send(
                                json.dumps(
                                    {
                                        "message_type": "input_audio_chunk",
                                        "audio_base_64": base64.b64encode(c).decode(),
                                        "commit": False,
                                        "sample_rate": RATE,
                                    }
                                )
                            )
                    await ws.send(
                        json.dumps(
                            {
                                "message_type": "input_audio_chunk",
                                "audio_base_64": "",
                                "commit": True,
                                "sample_rate": RATE,
                            }
                        )
                    )

                sender = asyncio.create_task(send())
                try:
                    while True:
                        remaining = deadline + 2.0 - time.monotonic()
                        if remaining <= 0:
                            return None
                        m = json.loads(await asyncio.wait_for(ws.recv(), remaining))
                        kind = m.get("message_type")
                        if kind == "committed_transcript":
                            text = (m.get("text") or "").strip()
                            if len(WAKE_STRIP.sub("", text).split()) >= 2:
                                return text
                            if text and time.monotonic() > deadline - self.cfg.max_listen_s + 3.0:
                                return text  # only the wake word after 3 s: give up on this turn
                        elif "error" in m:
                            raise RuntimeError(f"{kind}: {m.get('error')}")
                finally:
                    sender.cancel()

        try:
            return asyncio.run(run()), last_voice[0]
        except Exception as exc:
            self.error = f"scribe: {type(exc).__name__}: {exc}"
            logger.warning("Scribe failed, local fallback: %s", self.error)
            return None, None

    def _listen_local(self) -> tuple[str | None, float | None]:
        """Energy VAD + Whisper tiny.en (slow on the busy Pi, but offline)."""
        audio, voiced, last_voice = [], False, None
        end = time.monotonic() + self.cfg.max_listen_s
        while time.monotonic() < end:
            for c in self._next_chunks(0.3):
                audio.append(c)
                a = np.frombuffer(c, "<i2").astype(np.float32)
                if np.sqrt((a * a).mean()) > 700:
                    voiced, last_voice = True, time.monotonic()
            if voiced and last_voice and time.monotonic() - last_voice > 0.7:
                break
        if not voiced:
            return None, None
        if self._whisper is None:
            from faster_whisper import WhisperModel

            self._whisper = WhisperModel(
                "tiny.en", device="cpu", compute_type="int8", cpu_threads=3
            )
        pcm = np.frombuffer(b"".join(audio), "<i2").astype(np.float32) / 32768
        segs, _ = self._whisper.transcribe(pcm, language="en", beam_size=1, without_timestamps=True)
        return " ".join(s.text for s in segs).strip(), last_voice

    # -- speaking -------------------------------------------------------------------------
    def _client(self):
        if self._http is None:
            import httpx

            self._http = httpx.Client(
                base_url="https://api.elevenlabs.io",
                headers={"xi-api-key": self.cfg.eleven_key},
                timeout=httpx.Timeout(5.0, read=20.0),
            )
        return self._http

    def _warm(self) -> None:
        """Open the TLS connection early so the first answer doesn't pay for the handshake."""
        with contextlib.suppress(Exception):
            self._client().get("/v1/models", timeout=3.0)

    def _speak(self, text: str) -> float | None:
        """Speak ``text``; returns seconds to first audio.  ElevenLabs Flash, Piper fallback."""
        t0 = time.monotonic()
        first = None
        if self.cfg.eleven_key:
            p = self._player(TTS_RATE)
            try:
                body = {
                    "text": text,
                    "model_id": "eleven_flash_v2_5",
                    "language_code": "en",
                    "apply_text_normalization": "on",
                    "voice_settings": {
                        "stability": 0.5,
                        "similarity_boost": 0.75,
                        "style": 0,
                        "use_speaker_boost": False,
                    },
                }
                with self._client().stream(
                    "POST",
                    f"/v1/text-to-speech/{self.cfg.voice_id}/stream",
                    params={"output_format": f"pcm_{TTS_RATE}"},
                    json=body,
                ) as r:
                    r.raise_for_status()
                    for chunk in r.iter_bytes():
                        if first is None:
                            first = time.monotonic() - t0
                        p.stdin.write(chunk)
                p.stdin.close()
                p.wait()
                self._mute_until = time.monotonic() + 0.4
                return first
            except Exception as exc:
                self.error = f"tts: {type(exc).__name__}: {exc}"
                logger.warning("ElevenLabs TTS failed, Piper fallback: %s", self.error)
                with contextlib.suppress(Exception):
                    p.kill()
                if first is not None:
                    return first
        first = self._speak_piper(text, t0)
        self._mute_until = time.monotonic() + 0.4
        return first

    def _speak_piper(self, text: str, t0: float) -> float | None:
        if not self.cfg.piper_model:
            return None
        if self._piper is None:
            from piper import PiperVoice

            self._piper = PiperVoice.load(self.cfg.piper_model)
        rate = self._piper.config.sample_rate
        p = self._player(rate)
        first = None
        for ch in self._piper.synthesize(text):
            if first is None:
                first = time.monotonic() - t0
            p.stdin.write(ch.audio_int16_bytes)
        p.stdin.close()
        p.wait()
        return first
