"""Voice-loop helpers that need no microphone, speaker or network."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from demo_spatial.rover import voice  # noqa: E402


@pytest.mark.parametrize(
    "heard,question",
    [
        ("Hey Simon, where is the chair?", "where is the chair?"),
        ("Please, Simon, what did you see?", "what did you see?"),  # Scribe's take on "Hey"
        ("Okay, Simon. Where is my phone?", "Where is my phone?"),
        ("Simon what changed", "what changed"),
        ("where is the couch?", "where is the couch?"),  # no wake word left: untouched
    ],
)
def test_wake_phrase_is_stripped(heard, question):
    assert voice.WAKE_STRIP.sub("", heard) == question


def test_usb_card_is_found(tmp_path, monkeypatch):
    cards = (
        " 0 [vc4hdmi0       ]: vc4-hdmi - vc4-hdmi-0\n"
        " 2 [Device         ]: USB-Audio - USB PnP Audio Device\n"
        "                      USB PnP Audio Device at usb-xhci-hcd.1-2.2, full speed\n"
    )
    real_open = open

    def fake_open(path, *a, **kw):
        if path == "/proc/asound/cards":
            f = tmp_path / "cards"
            f.write_text(cards)
            return real_open(f, *a, **kw)
        return real_open(path, *a, **kw)

    monkeypatch.setattr("builtins.open", fake_open)
    assert voice.find_usb_card() == "plughw:CARD=Device,DEV=0"


def test_chime_is_short_and_quiet():
    pcm = np.frombuffer(voice.chime(22050), "<i2")
    assert 0.1 < len(pcm) / 22050 < 0.25 and np.abs(pcm).max() < 0.3 * 32767


def test_config_from_env():
    cfg = voice.VoiceConfig.from_env(
        {
            "LOCI_VOICE_WAKE": "hey simon, hi rover",
            "LOCI_VOICE_VOLUME": "50",
            "ELEVENLABS_API_KEY": "k",
        }
    )
    assert (
        cfg.wake == ("hey simon", "hi rover")
        and cfg.volume == 50
        and cfg.voice_id == voice.DEFAULT_VOICE
    )
