"""Answers about what the rover saw: Claude reasoning over LOCI's memory, LOCI's own wording
as the fallback.

Every question is answered from the memory only: the sightings the rover stored in LOCI Cloud
(read back from the Cloudflare Worker for the current run) when cloud sync is on, else the
local memory.  The prompt carries one line per remembered
object (label, where it is relative to the robot *now*, height, when first and last seen, how
often) plus the last few sightings of each, and Claude returns ``{"answer", "objects"}``; the
page highlights ``objects`` on the map.  Without ``ANTHROPIC_API_KEY`` (or on any API error,
timeout or refusal) the rule-based LOCI answer is returned instead, so the demo never goes
silent.

Env: ``LOCI_ROVER_LLM`` = ``claude`` (default) | ``off``; ``LOCI_ROVER_LLM_MODEL`` (default
``claude-opus-5-5``; ``claude-haiku-5-5`` is the low-latency choice);
``LOCI_ROVER_LLM_EFFORT`` (default ``low``: spoken answers, not essays);
``LOCI_ROVER_LLM_TIMEOUT_S`` (default 12).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

SYSTEM = """You are Simon, the voice of a small wheeled robot that drives around a home and \
remembers what its camera sees, using the LOCI spatial memory. Someone is asking you about \
what you saw.

Answer ONLY from the memory given in the user turn. It lists every object you remember with \
where it is relative to you right now, its height above the floor, when you first and last \
saw it, and how many times you saw it, plus its most recent sightings. If the memory does \
not contain the answer, say so plainly and, if useful, say what you did see instead. Never \
invent objects, places or times.

Your answer is spoken aloud: one to three short sentences, no lists, no markdown, no \
coordinates. Describe places the way a person would: "about two metres ahead of me and a \
bit to the left", "next to the chair", "near where I started". Say times relative to now \
("a minute ago", "about five minutes ago"). Detections can be wrong: if an object was seen \
only once or with low confidence, say "I think" or "possibly". For "what did you see" \
questions, mention the most interesting few objects, not all of them.

Also return the labels of the objects your answer is about, exactly as written in the memory."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "objects": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "objects"],
    "additionalProperties": False,
}


def _ago(ms: int, now_ms: int) -> str:
    s = max(0.0, (now_ms - ms) / 1000.0)
    if s < 60:
        return f"{int(s)} s ago"
    if s < 3600:
        return f"{s / 60:.0f} min ago"
    return f"{s / 3600:.1f} h ago"


def _relative(dx: float, dy: float, yaw: float) -> str:
    """Map offset -> 'x m ahead, y m left' in the robot's current frame."""
    c, s = math.cos(-yaw), math.sin(-yaw)
    fx, ly = c * dx - s * dy, s * dx + c * dy
    dist = math.hypot(fx, ly)
    bearing = math.degrees(math.atan2(ly, fx))
    side = (
        "ahead"
        if abs(bearing) < 30
        else "behind"
        if abs(bearing) > 150
        else ("to my left" if bearing > 0 else "to my right")
    )
    return (
        f"{dist:.1f} m {side} ({fx:+.1f} m forward, {ly:+.1f} m left; bearing {bearing:+.0f} deg)"
    )


def build_context(
    memory: Any,
    pose: tuple[float, float, float] | None,
    room_to_map: Callable,
    *,
    now_ms: int | None = None,
    per_label: int = 3,
) -> tuple[str, int]:
    now_ms = now_ms or int(time.time() * 1000)
    x0, y0, yaw = pose or (0.0, 0.0, 0.0)
    lines = [
        f"Now: {datetime.fromtimestamp(now_ms / 1000):%H:%M:%S}. "
        f"You are {math.hypot(x0, y0):.1f} m from where you started "
        "(start point = map origin, facing its +x)."
    ]
    objs = memory.current_objects(None)
    n = 0
    for o in objs:
        d = o.to_dict()
        if d.get("x_m") is None or d.get("frame") != "room":
            continue
        mx, my, mz = room_to_map((d["x_m"], d["y_m"], d["z_m"]))
        try:
            hist = memory.history(d["label"], limit=per_label)
        except Exception:
            hist = []
        n += max(1, len(hist))
        first = d.get("first_seen_ms") or d["timestamp_ms"]
        conf = d.get("confidence") or 0.0
        older = []
        for h in hist[1:]:
            hd = h.to_dict()
            if hd.get("x_m") is None:
                continue
            hx, hy, _ = room_to_map((hd["x_m"], hd["y_m"], hd["z_m"]))
            older.append(
                f"{_ago(hd['timestamp_ms'], now_ms)} at "
                f"{math.hypot(hx - mx, hy - my):.1f} m from its latest spot"
            )
        lines.append(
            f"- {d['label']}: {_relative(mx - x0, my - y0, yaw)}; "
            f"{math.hypot(mx, my):.1f} m from the start point; "
            f"height {max(0.0, mz):.1f} m; last seen {_ago(d['timestamp_ms'], now_ms)}; first seen "
            f"{_ago(first, now_ms)}; seen {len(hist) or 1}x; confidence {conf:.2f}"
            + (f"; earlier sightings: {'; '.join(older)}" if older else "")
        )
    if len(lines) == 1:
        lines.append("(nothing remembered yet)")
    # objects near each other, so the model can say "next to the chair"
    pts = []
    for o in objs:
        d = o.to_dict()
        if d.get("x_m") is not None and d.get("frame") == "room":
            mx, my, _ = room_to_map((d["x_m"], d["y_m"], d["z_m"]))
            pts.append((d["label"], mx, my))
    near = [
        f"{a} ~ {b} ({math.hypot(ax - bx, ay - by):.1f} m)"
        for i, (a, ax, ay) in enumerate(pts)
        for (b, bx, by) in pts[i + 1 :]
        if math.hypot(ax - bx, ay - by) < 1.2
    ]
    if near:
        lines.append("Close pairs: " + "; ".join(near[:30]))
    return "\n".join(lines), n


class RunClock:
    """Start time of the current demo run (``New run``), persisted next to the memory.

    Cloud reads only look at sightings since this moment, so a new run never needs the
    cloud copy of older runs deleted (the sync's delete breaker holds those back anyway)."""

    def __init__(self, path: str | None) -> None:
        self.path = path
        self._t: int | None = None

    def get(self) -> int:
        if self._t is None:
            try:
                with open(self.path or "") as f:
                    self._t = int(json.load(f)["run_start_ms"])
            except (OSError, ValueError, KeyError, TypeError):
                self._t = 0
        return self._t

    def reset(self, now_ms: int | None = None) -> int:
        self._t = int(now_ms if now_ms is not None else time.time() * 1000)
        if self.path:
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"run_start_ms": self._t}, f)
            os.replace(tmp, self.path)
        return self._t


class CloudMemory:
    """The rover's sightings as stored in LOCI Cloud (Cloudflare), read back for answers.

    ``POST spaces/<space>/query`` with a time window from the run start returns the raw
    sightings newest first; they are grouped per label into the same shape the prompt uses
    for the local memory.  Positions are the room frame the rover wrote (``frame="room"``)."""

    def __init__(
        self,
        get_client: Callable[[], Any],
        run: RunClock,
        *,
        room: str | None = "home",
        limit: int = 1000,
    ) -> None:
        self.get_client = get_client
        self.run = run
        self.room = room  # the space may hold other devices' rooms (the handheld's meeting_room)
        self.limit = limit
        self.last_ok_ms: int | None = None
        self.last_error: str | None = None
        self.last_rows = 0

    def sightings(self) -> list[dict] | None:
        client = self.get_client()
        if client is None:
            return None
        now = int(time.time() * 1000)
        body: dict[str, Any] = {
            "time": {"start": self.run.get(), "end": now + 60_000},
            "limit": self.limit,
        }
        if self.room:
            body["room"] = self.room
        try:
            res = client._authed("POST", f"spaces/{client.cfg.space}/query", body)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        rows = []
        # the deployed Worker answers {"results": [obs, ...]};
        # the typed QueryResult in cloud/workers is {"hits": [{"obs": ...}]}
        items = res.get("results")
        if items is None:
            items = [h.get("obs") or {} for h in res.get("hits", [])]
        for o in items:
            if o.get("frame") != "room" or not o.get("label"):
                continue
            rows.append(o)
        self.last_ok_ms, self.last_error, self.last_rows = now, None, len(rows)
        return rows


def build_cloud_context(
    rows: list[dict], pose, room_to_map: Callable, *, now_ms: int | None = None, per_label: int = 3
) -> tuple[str, int, list[dict]]:
    """Prompt memory text from cloud sightings (newest first) + per-label summaries for the UI."""
    now_ms = now_ms or int(time.time() * 1000)
    x0, y0, yaw = pose or (0.0, 0.0, 0.0)
    by: dict[str, list[dict]] = {}
    for o in sorted(rows, key=lambda r: -int(r.get("t") or 0)):
        by.setdefault(str(o["label"]), []).append(o)
    lines = [
        f"Now: {datetime.fromtimestamp(now_ms / 1000):%H:%M:%S}. "
        f"You are {math.hypot(x0, y0):.1f} m from where you started "
        "(start point = map origin, facing its +x). Memory source: LOCI Cloud."
    ]
    pts, summary = [], []
    for label, obs in sorted(by.items(), key=lambda kv: -int(kv[1][0].get("t") or 0)):
        last = obs[0]
        mx, my, mz = room_to_map((last["x"], last["y"], last["z"]))
        first_t = min(int(o.get("t") or 0) for o in obs)
        older = []
        for o in obs[1:per_label]:
            hx, hy, _ = room_to_map((o["x"], o["y"], o["z"]))
            older.append(
                f"{_ago(int(o['t']), now_ms)} at "
                f"{math.hypot(hx - mx, hy - my):.1f} m from its latest spot"
            )
        conf = max(float(o.get("confidence") or 0.0) for o in obs)
        lines.append(
            f"- {label}: {_relative(mx - x0, my - y0, yaw)}; "
            f"{math.hypot(mx, my):.1f} m from the start point; "
            f"height {max(0.0, mz):.1f} m; last seen {_ago(int(last['t']), now_ms)}; "
            f"first seen {_ago(first_t, now_ms)}; "
            f"seen {len(obs)}x; confidence {conf:.2f}"
            + (f"; earlier sightings: {'; '.join(older)}" if older else "")
        )
        pts.append((label, mx, my))
        summary.append({"label": label, "sightings": len(obs)})
    if len(lines) == 1:
        lines.append("(nothing remembered yet in this run)")
    near = [
        f"{a} ~ {b} ({math.hypot(ax - bx, ay - by):.1f} m)"
        for i, (a, ax, ay) in enumerate(pts)
        for (b, bx, by) in pts[i + 1 :]
        if math.hypot(ax - bx, ay - by) < 1.2
    ]
    if near:
        lines.append("Close pairs: " + "; ".join(near[:30]))
    return "\n".join(lines), len(rows), summary


# ---------------------------------------------------------------------------------------
# Fast path: LOCUS on the ESP32-S3 + templates (no network, no model)
# ---------------------------------------------------------------------------------------

#: spoken words -> COCO class names
SYNONYMS = {
    "sofa": "couch",
    "settee": "couch",
    "television": "tv",
    "telly": "tv",
    "monitor": "tv",
    "screen": "tv",
    "plant": "potted plant",
    "flower": "potted plant",
    "flowers": "potted plant",
    "phone": "cell phone",
    "mobile": "cell phone",
    "smartphone": "cell phone",
    "bag": "backpack",
    "rucksack": "backpack",
    "purse": "handbag",
    "fridge": "refrigerator",
    "mug": "cup",
    "coffee cup": "cup",
    "glass": "wine glass",
    "table": "dining table",
    "desk": "dining table",
    "teddy": "teddy bear",
    "bear": "teddy bear",
    "ball": "sports ball",
    "computer": "laptop",
    "notebook": "laptop",
    "kitty": "cat",
    "puppy": "dog",
    "bike": "bicycle",
    "luggage": "suitcase",
    "controller": "remote",
    "tv remote": "remote",
    "books": "book",
}


def resolve_label(name: str) -> str | None:
    from .detector import COCO80

    n = " ".join(name.lower().replace("the ", " ").replace("my ", " ").split())
    for cand in (n, n[:-1] if n.endswith("s") else n, n[:-2] if n.endswith("es") else n):
        if cand in COCO80:
            return cand
        if cand in SYNONYMS:
            return SYNONYMS[cand]
    for word in reversed(n.split()):  # "the red chair" -> chair
        w = word[:-1] if word.endswith("s") and word[:-1] in COCO80 else word
        if w in COCO80:
            return w
        if w in SYNONYMS:
            return SYNONYMS[w]
    return None


def _say_dist(d: float) -> str:
    if d < 0.6:
        return "right next to me"
    if d < 1.25:
        return "about a metre away"
    r = round(d * 2) / 2
    return f"about {r:g} metres away"


def _say_dir(fx: float, ly: float) -> str:
    b = math.degrees(math.atan2(ly, fx))
    a = abs(b)
    side = "left" if b > 0 else "right"
    if a < 20:
        return "straight ahead"
    if a < 60:
        return f"ahead on my {side}"
    if a < 120:
        return f"to my {side}"
    if a < 160:
        return f"behind me on the {side}"
    return "behind me"


def _say_when(t_ms: int, now_ms: int) -> str:
    s = max(0.0, (now_ms - t_ms) / 1000.0)
    if s < 10:
        return "just now"
    if s < 60:
        return f"{int(s // 5 * 5)} seconds ago"
    if s < 120:
        return "a minute ago"
    if s < 3600:
        return f"{int(s // 60)} minutes ago"
    return f"{s / 3600:.0f} hours ago"


def _rel(x: float, y: float, pose) -> tuple[float, float, float]:
    x0, y0, yaw = pose or (0.0, 0.0, 0.0)
    dx, dy = x - x0, y - y0
    c, s = math.cos(-yaw), math.sin(-yaw)
    fx, ly = c * dx - s * dy, s * dx + c * dy
    return math.hypot(fx, ly), fx, ly


def _place(x: float, y: float, pose) -> str:
    d, fx, ly = _rel(x, y, pose)
    return _say_dist(d) if d < 0.6 else f"{_say_dist(d)}, {_say_dir(fx, ly)}"


def _name(label: str) -> str:
    return {"tv": "TV"}.get(label, label)


def _article(label: str) -> str:
    return ("an " if label[0] in "aeiou" else "a ") + _name(label)


def locus_answer(locus: Any, text: str, pose, *, now_ms: int | None = None) -> dict | None:
    """Answer where / when / what-did-you-see from LOCUS, or None to let the slow path answer."""
    from demo_spatial.app.voice_pipeline import parse_intent

    if locus is None or not getattr(locus, "ok", False):
        return None
    now_ms = now_ms or int(time.time() * 1000)
    intent = parse_intent(text)
    if intent.kind in ("where_is", "history"):
        label = resolve_label(intent.object_name or "")
        if label is None:
            return None  # an object LOCUS has no class for: Claude can still try
        hits = locus.where(label, k=4)
        if not hits:
            return {
                "answer": f"I haven't seen {_article(label)} yet.",
                "labels": [],
                "n_sightings": 0,
            }
        h = hits[0]
        ans = (
            f"The {_name(label)} is {_place(h.x_m, h.y_m, pose)}. "
            f"I saw it {_say_when(h.t_ms, now_ms)}."
        )
        older = [o for o in hits[1:] if math.hypot(o.x_m - h.x_m, o.y_m - h.y_m) > 0.75]
        if older:
            o = older[0]
            moved = math.hypot(o.x_m - h.x_m, o.y_m - h.y_m)
            when = _say_when(o.t_ms, now_ms)
            ans += f" Before that, {when}, it was about {moved:.0f} metres from there."
        return {"answer": ans, "labels": [label], "n_sightings": len(hits)}
    if intent.kind == "list_objects":
        x0, y0, _ = pose or (0.0, 0.0, 0.0)
        hits = locus.around(x0, y0, radius_m=25.0, k=32)
        latest: dict[str, Any] = {}
        for h in hits:  # newest first
            latest.setdefault(h.label, h)
        if not latest:
            return {
                "answer": "I haven't seen anything yet. Drive me around!",
                "labels": [],
                "n_sightings": 0,
            }
        items = list(latest.values())[:4]  # four is about as many as people take in by ear
        parts = [f"{_article(h.label)} {_place(h.x_m, h.y_m, pose)}" for h in items]
        lead = f"I've seen {len(latest)} thing{'s' if len(latest) != 1 else ''}"
        listed = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
        more = f", plus {len(latest) - len(items)} more" if len(latest) > len(items) else ""
        return {
            "answer": f"{lead}: {listed}{more}.",
            "labels": list(latest),
            "n_sightings": len(hits),
        }
    return None


class RoverAnswerer:
    def __init__(
        self,
        memory: Any,
        fallback: Callable[[str], dict],
        pose: Callable[[], Any],
        room_to_map: Callable,
        env: dict | None = None,
        *,
        cloud: CloudMemory | None = None,
        locus: Callable[[], Any] | None = None,
    ) -> None:
        e = os.environ if env is None else env
        self.memory = memory
        self.cloud = cloud
        self.locus = locus  # () -> LocusMemory | None: the fast path
        self.fast = (e.get("LOCI_ROVER_FAST", "1") or "1") not in ("0", "false", "no")
        self.fallback = fallback
        self.pose = pose
        self.room_to_map = room_to_map
        self.mode = (e.get("LOCI_ROVER_LLM", "claude") or "claude").lower()
        self.model = e.get("LOCI_ROVER_LLM_MODEL", "claude-opus-5-5") or "claude-opus-5-5"
        self.effort = e.get("LOCI_ROVER_LLM_EFFORT", "low") or "low"
        self.timeout = float(e.get("LOCI_ROVER_LLM_TIMEOUT_S", "12") or 12)
        self._client = None
        self.last_error: str | None = None
        if self.mode == "claude":
            try:
                import anthropic

                self._client = anthropic.Anthropic(timeout=self.timeout, max_retries=1)
            except Exception as exc:  # no SDK or no credentials
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Claude answers off (%s); using LOCI phrasing", self.last_error)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def __call__(self, text: str) -> dict:
        t0 = time.perf_counter()
        if self.fast and self.locus is not None:
            dev = self.locus()
            try:
                out = locus_answer(dev, text, self.pose())
            except Exception as exc:  # the fast path must never cost the answer
                logger.warning("LOCUS answer failed: %s", exc)
                out = None
            if out is not None:
                out.update(
                    engine="LOCUS · ESP32-S3",
                    memory_source="locus",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    device_ms=getattr(dev, "last_query_ms", None),
                    results=[],
                )
                return out
        if self._client is None:
            out = self.fallback(text)
            out["engine"] = "loci"
            return out
        try:
            source = "local"
            rows = self.cloud.sightings() if self.cloud is not None else None
            if rows is not None:
                ctx, n, _ = build_cloud_context(rows, self.pose(), self.room_to_map)
                source = "cloud"
            else:
                ctx, n = build_context(self.memory, self.pose(), self.room_to_map)
            resp = self._client.beta.messages.create(
                model=self.model,
                max_tokens=2048,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=SYSTEM,
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": SCHEMA},
                },
                messages=[{"role": "user", "content": f"Memory:\n{ctx}\n\nQuestion: {text}"}],
            )
            if resp.stop_reason == "refusal":
                raise RuntimeError("refused")
            body = next(b.text for b in resp.content if b.type == "text")
            data = json.loads(body)
            return {
                "answer": data["answer"],
                "labels": [str(x) for x in data.get("objects", [])],
                "engine": f"claude ({resp.model})",
                "memory_source": source,
                "n_sightings": n,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "results": [],
            }
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Claude answer failed (%s); LOCI fallback", self.last_error)
            out = self.fallback(text)
            out["engine"] = "loci (fallback)"
            return out
