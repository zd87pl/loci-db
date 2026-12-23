#!/usr/bin/env python3
"""LOCI × JEPA-style predictor × Jev System-1 gate demo.

A short camera-diff loop:

1. Seed spatial memory with a familiar desk view.
2. Repeat the same view: novelty stays quiet and Jev is never called.
3. A mug appears: LOCI novelty wakes Jev, which returns typed
   ``Choice`` / ``Noul`` / ``Score`` answers and a hard ``act`` route.
4. An ambiguous / safety-looking change routes to ``escalate``.
5. A lighting flicker routes to ``ignore``.

Runs offline with :class:`~loci.jev_wakeup.MockJevClient` and no API key.
Set ``TYPESAFE_API_KEY`` and/or ``TYPESAFE_BASE_URL`` (hosted TypeSafe AI,
local ``JevAny``, or ``SimpleJev``) to target a live ``/v1/systemone``
endpoint. Pass ``--mock`` to force the offline stub even when those env
vars are set.

Usage:
    python examples/jev_gate_demo.py
    python examples/jev_gate_demo.py --json
    python examples/jev_gate_demo.py --live
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from loci import Choice, MockJevClient, Noul, NoveltyJevGate, Score

VECTOR_DIM = 8
DESK = (0.25, 0.30, 0.55)
# Tiny 1x1 PNG so the optional Box path can run without image libraries.
_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf"
    b"\xc0\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _basis(index: int) -> list[float]:
    vec = [0.0] * VECTOR_DIM
    vec[index] = 1.0
    return vec


def jepa_identity(embedding: list[float]) -> list[float]:
    """Stand-in for a JEPA / V-JEPA 2 predictor: identity on the current embedding.

    A real stack would pass ``predictor_fn=vjepa_predict`` so novelty is scored
    against the world model's forecast rather than the raw observation.
    """
    return list(embedding)


def _live_requested(force_live: bool, force_mock: bool) -> bool:
    if force_mock:
        return False
    if force_live:
        return True
    return bool(os.environ.get("TYPESAFE_API_KEY") or os.environ.get("TYPESAFE_BASE_URL"))


def run_demo(*, live: bool = False, include_box: bool = False) -> dict[str, Any]:
    """Run the deterministic LOCI × Jev patrol and return a result dict."""
    mock = None if live else MockJevClient()
    questions = {
        "route": Choice(
            instructions=(
                "Given `prior` recalled spatial memory and `observation` of the current "
                "view, choose the robot routing action."
            ),
            criteria={
                "act": "The spatial change is real and the robot should act on it now.",
                "ignore": "The change is noise, lighting, or otherwise not actionable.",
                "escalate": "The change is ambiguous or safety-critical and needs slower review.",
            },
        ),
        "actionable": Noul(
            instructions="Is the observed spatial change a real, actionable event?",
        ),
        "severity": Score(
            instructions="How severe is the observed spatial change?",
            criteria=["negligible", "minor", "moderate", "severe"],
        ),
    }
    gate = NoveltyJevGate(
        jev_client=mock,
        questions=questions,
        mock=not live,
        include_box=include_box,
        trigger_threshold=0.25,
        reset_threshold=0.15,
        warmup_frames=1,
        vector_size=VECTOR_DIM,
        predictor_fn=jepa_identity,
        scene_id="jev_gate_demo",
    )

    events: list[dict[str, Any]] = []

    def step(
        name: str,
        frame: Any,
        t: int,
        embedding: list[float],
        *,
        label: str,
        image: bytes | None = None,
    ) -> None:
        decision = gate.observe(
            frame,
            DESK,
            t,
            embedding,
            metadata={"label": label},
            observation={"label": label, "text": name},
            image=image,
        )
        events.append(
            {
                "name": name,
                "t": t,
                "label": label,
                "triggered": decision.triggered,
                "jev_called": decision.jev_called,
                "route": decision.route,
                "reason": decision.reason,
                "novelty_score": decision.novelty_score,
                "answers": {key: value.to_dict() for key, value in decision.answers.items()},
            }
        )

    empty = _basis(0)
    mug = _basis(1)
    flicker = _basis(2)
    hazard = _basis(3)

    step("seed empty desk", "empty desk", 0, empty, label="empty")
    step("quiet repeat", "empty desk", 1_000, empty, label="empty")
    step(
        "mug appears",
        "mug on desk",
        2_000,
        mug,
        label="mug",
        image=_PNG_1X1 if include_box else None,
    )
    step("mug still there", "mug on desk", 3_000, mug, label="mug")
    step("lighting flicker", "desk glare", 4_000, flicker, label="lighting flicker")
    step("flicker settles as mug", "mug on desk", 5_000, mug, label="mug")
    step("ambiguous hazard", "unknown obstacle", 6_000, hazard, label="ambiguous hazard")

    jev_calls = mock.calls if mock is not None else []
    return {
        "mode": "live" if live else "mock",
        "frames": len(events),
        "jev_calls": gate.stats.jev_calls,
        "quiet_passes": gate.stats.quiet_passes,
        "routes": {
            "act": gate.stats.routes_act,
            "ignore": gate.stats.routes_ignore,
            "escalate": gate.stats.routes_escalate,
        },
        "events": events,
        "mock_request_count": len(jev_calls),
        "stats": gate.stats.to_dict(),
    }


def _print_human(result: dict[str, Any]) -> None:
    print("LOCI × Jev System-1 novelty gate demo")
    print("====================================")
    print(f"Mode:          {result['mode']}")
    print(f"Frames:        {result['frames']}")
    print(f"Quiet passes:  {result['quiet_passes']}  (no Jev call)")
    print(f"Jev calls:     {result['jev_calls']}")
    print(
        "Routes:        "
        f"act={result['routes']['act']}  "
        f"ignore={result['routes']['ignore']}  "
        f"escalate={result['routes']['escalate']}"
    )
    print()
    print(f"{'Event':<22} {'Nov':>6} {'Jev':>5} {'Route':<10} Reason")
    print("-" * 62)
    for event in result["events"]:
        print(
            f"{event['name']:<22} {event['novelty_score']:6.3f} "
            f"{'yes' if event['jev_called'] else 'no':>5} "
            f"{event['route']:<10} {event['reason']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print structured JSON")
    parser.add_argument("--live", action="store_true", help="call a live Jev endpoint")
    parser.add_argument("--mock", action="store_true", help="force offline MockJevClient")
    parser.add_argument("--box", action="store_true", help="include Box questions + a tiny PNG")
    args = parser.parse_args(argv)
    live = _live_requested(args.live, args.mock)
    result = run_demo(live=live, include_box=args.box)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_human(result)
        if not live:
            print()
            print("Offline mock mode. Set TYPESAFE_API_KEY or TYPESAFE_BASE_URL, or pass --live,")
            print("to query TypeSafe AI / local SimpleJev / JevAny at POST {base}/v1/systemone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
