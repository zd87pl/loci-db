#!/usr/bin/env python3
"""Novelty-triggered VLM wakeup gate demo — zero dependencies, deterministic.

Simulates a 1,000-frame room monitoring stream at 1 fps (~16.7 minutes) with
three spatial room zones, Gaussian sensor noise, five single-frame transient
glitches (lighting flicker / passing insect / shadow), and exactly three real
persistent object changes:

  1. Mug placed on desk   (frame 228, (0.25, 0.30, 0.55))
  2. Box moved onto shelf (frame 548, (0.65, 0.45, 0.40))
  3. Chair removed        (frame 823, (0.45, 0.72, 0.30)) — reverts to empty
     floor, exercising ``novelty_mode="latest"``.

Runs purely locally using ``LocalLociClient`` (no Docker, no Qdrant server, no
network calls).

Usage:
    python examples/vlm_wakeup_demo.py
    python examples/vlm_wakeup_demo.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from typing import Any

from loci import GateConfig, NoveltyVLMGate

SEED = 42
NUM_FRAMES = 1000
FPS = 1.0
FRAME_INTERVAL_MS = 1000
VECTOR_DIM = 64
NOISE_SIGMA = 0.02
DWELL_FRAMES = 5
WARMUP_FRAMES = 3
RECALL_WINDOW_FRAMES = 3

# Gate parameters tuned for calm indoor monitoring at 1 fps.
GATE_TRIGGER_THRESHOLD = 0.25
GATE_RESET_THRESHOLD = 0.12
GATE_MIN_CONSECUTIVE_FRAMES = 2
GATE_COOLDOWN_MS = 5000
GATE_CELL_COOLDOWN_MS = 10000
GATE_SPATIAL_RADIUS = 0.15
GATE_CELL_RESOLUTION = 8

XYZ = tuple[float, float, float]


@dataclass(frozen=True)
class RoomZone:
    name: str
    xyz: XYZ


@dataclass(frozen=True)
class PersistentChange:
    name: str
    zone: str
    onset_frame: int
    before_state: str
    after_state: str


@dataclass(frozen=True)
class TransientGlitch:
    frame: int
    zone: str
    label: str
    strength: float


ZONES: tuple[RoomZone, ...] = (
    RoomZone("desk", (0.25, 0.30, 0.55)),
    RoomZone("shelf", (0.65, 0.45, 0.40)),
    RoomZone("chair", (0.45, 0.72, 0.30)),
)
ZONE_BY_NAME: dict[str, RoomZone] = {z.name: z for z in ZONES}

# Placed at the start of uniform 5-frame dwell blocks (after 3-frame warmup
# seeding desk/shelf/chair at frames 0, 1, 2) so the camera observes each
# persistent change on consecutive frames without special-casing the schedule.
REAL_CHANGES: tuple[PersistentChange, ...] = (
    PersistentChange(
        name="mug_placed_on_desk",
        zone="desk",
        onset_frame=228,
        before_state="desk_empty",
        after_state="desk_with_mug",
    ),
    PersistentChange(
        name="box_moved_onto_shelf",
        zone="shelf",
        onset_frame=548,
        before_state="shelf_empty",
        after_state="shelf_with_box",
    ),
    PersistentChange(
        name="chair_removed",
        zone="chair",
        onset_frame=823,
        before_state="chair_present",
        after_state="floor_empty",
    ),
)

# Single-frame transients placed at the start of dwell blocks so the very next
# frame in the same zone returns to baseline, demonstrating debounce rejection.
TRANSIENT_GLITCHES: tuple[TransientGlitch, ...] = (
    TransientGlitch(frame=93, zone="desk", label="lighting_flicker", strength=1.0),
    TransientGlitch(frame=368, zone="shelf", label="passing_insect", strength=1.2),
    TransientGlitch(frame=473, zone="shelf", label="brief_shadow", strength=0.9),
    TransientGlitch(frame=678, zone="desk", label="specular_glare", strength=1.1),
    TransientGlitch(frame=928, zone="chair", label="passing_insect", strength=1.2),
)
GLITCH_BY_FRAME: dict[int, TransientGlitch] = {g.frame: g for g in TRANSIENT_GLITCHES}


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [1.0] + [0.0] * (len(vec) - 1)
    return [v / norm for v in vec]


def _rand_unit(rng: random.Random, dim: int) -> list[float]:
    return _normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])


def _mix_unit(base: list[float], delta: list[float], weight: float) -> list[float]:
    return _normalize([b + weight * d for b, d in zip(base, delta, strict=True)])


def _add_noise(rng: random.Random, vec: list[float], sigma: float) -> list[float]:
    return _normalize([v + rng.gauss(0.0, sigma) for v in vec])


def _build_embeddings(rng: random.Random) -> dict[str, list[float]]:
    """Build deterministic unit embeddings for baseline and changed zone states."""
    # Baseline empty surfaces.
    desk_empty = _rand_unit(rng, VECTOR_DIM)
    shelf_empty = _rand_unit(rng, VECTOR_DIM)
    floor_empty = _rand_unit(rng, VECTOR_DIM)

    # Distinct object deltas producing clear cosine shifts (> 0.55 distance).
    mug_delta = _rand_unit(rng, VECTOR_DIM)
    box_delta = _rand_unit(rng, VECTOR_DIM)
    chair_delta = _rand_unit(rng, VECTOR_DIM)

    return {
        "desk_empty": desk_empty,
        "desk_with_mug": _mix_unit(desk_empty, mug_delta, 1.35),
        "shelf_empty": shelf_empty,
        "shelf_with_box": _mix_unit(shelf_empty, box_delta, 1.60),
        # Chair is present from frame 0, then removed back to floor_empty.
        "chair_present": _mix_unit(floor_empty, chair_delta, 1.85),
        "floor_empty": floor_empty,
    }


def _zone_for_frame(frame_index: int) -> RoomZone:
    """Seed all 3 zones during warmup, then sweep in uniform 5-frame dwells."""
    if frame_index < len(ZONES):
        return ZONES[frame_index]
    block = (frame_index - len(ZONES)) // DWELL_FRAMES
    return ZONES[block % len(ZONES)]


def _state_for_zone(zone_name: str, frame_index: int) -> str:
    if zone_name == "desk":
        return "desk_with_mug" if frame_index >= 228 else "desk_empty"
    if zone_name == "shelf":
        return "shelf_with_box" if frame_index >= 548 else "shelf_empty"
    return "floor_empty" if frame_index >= 823 else "chair_present"


def _build_report(
    *,
    config: GateConfig,
    gate: NoveltyVLMGate,
    wakeups: list[dict[str, Any]],
    glitch_outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    stats = gate.stats
    unmatched_wakeups = list(wakeups)
    events: list[dict[str, Any]] = []
    detected_count = 0

    for change in REAL_CHANGES:
        match_idx: int | None = None
        for idx, wakeup in enumerate(unmatched_wakeups):
            delay = wakeup["frame"] - change.onset_frame
            if 0 <= delay <= RECALL_WINDOW_FRAMES and wakeup["zone"] == change.zone:
                match_idx = idx
                break

        if match_idx is not None:
            matched = unmatched_wakeups.pop(match_idx)
            matched["matched_event"] = change.name
            detected_count += 1
            events.append(
                {
                    "name": change.name,
                    "zone": change.zone,
                    "xyz": list(ZONE_BY_NAME[change.zone].xyz),
                    "onset_frame": change.onset_frame,
                    "trigger_frame": matched["frame"],
                    "delay_frames": matched["frame"] - change.onset_frame,
                    "novelty_score": round(matched["novelty_score"], 4),
                    "roi_cell": list(matched["roi_cell"]),
                    "roi": matched["roi"],
                    "detected": True,
                }
            )
        else:
            events.append(
                {
                    "name": change.name,
                    "zone": change.zone,
                    "xyz": list(ZONE_BY_NAME[change.zone].xyz),
                    "onset_frame": change.onset_frame,
                    "trigger_frame": None,
                    "delay_frames": None,
                    "novelty_score": None,
                    "roi_cell": None,
                    "roi": None,
                    "detected": False,
                }
            )

    false_wakeups = len(unmatched_wakeups)
    recall_pct = (detected_count / len(REAL_CHANGES)) * 100.0
    duration_s = NUM_FRAMES / FPS

    return {
        "seed": SEED,
        "total_frames": stats.frames_seen,
        "fps": FPS,
        "duration_s": duration_s,
        "duration_min": round(duration_s / 60.0, 2),
        "vector_dim": VECTOR_DIM,
        "noise_sigma": NOISE_SIGMA,
        "dwell_frames": DWELL_FRAMES,
        "real_changes": len(REAL_CHANGES),
        "transient_glitches": len(TRANSIENT_GLITCHES),
        "recall_window_frames": RECALL_WINDOW_FRAMES,
        "config": {
            "trigger_threshold": config.trigger_threshold,
            "reset_threshold": config.reset_threshold,
            "min_consecutive_frames": config.min_consecutive_frames,
            "cooldown_ms": config.cooldown_ms,
            "cell_cooldown_ms": config.cell_cooldown_ms,
            "spatial_radius": config.spatial_radius,
            "cell_resolution": config.cell_resolution,
            "novelty_mode": config.novelty_mode,
            "warmup_frames": config.warmup_frames,
            "remember_on_wakeup": config.remember_on_wakeup,
            "per_cell_state": config.per_cell_state,
            "derive_roi": config.derive_roi,
        },
        "vlm_calls": stats.vlm_calls,
        "calls_saved": stats.calls_saved,
        "savings_pct": round(stats.savings_pct, 2),
        "detected_changes": detected_count,
        "recall_pct": round(recall_pct, 2),
        "false_wakeups": false_wakeups,
        "latency_ms": {
            "p50": round(stats.latency_p50_ms, 4),
            "p99": round(stats.latency_p99_ms, 4),
            "mean": round(stats.latency_mean_ms, 4),
        },
        "suppression": {
            "below_threshold": stats.suppressed_below_threshold,
            "hysteresis": stats.suppressed_by_hysteresis,
            "debounce": stats.suppressed_by_debounce,
            "cooldown": stats.suppressed_by_cooldown,
            "cell_cooldown": stats.suppressed_by_cell_cooldown,
            "warmup": stats.warmup_frames,
        },
        "events": events,
        "glitches": glitch_outcomes,
        "wakeups": wakeups,
    }


def _format_summary(report: dict[str, Any]) -> str:
    lat = report["latency_ms"]
    sup = report["suppression"]
    lines = [
        "LOCI Novelty-Triggered VLM Wakeup Gate Demo",
        "=" * 43,
        f"Stream:             {report['total_frames']} frames @ {report['fps']:.0f} fps "
        f"(~{report['duration_min']:.1f} min, {report['vector_dim']}-d unit vecs, "
        f"seed={report['seed']})",
        f"Real changes:       {report['real_changes']} persistent  "
        f"(+ {report['transient_glitches']} single-frame transient glitches)",
        f"VLM calls made:     {report['vlm_calls']} / {report['total_frames']}",
        f"VLM calls saved:    {report['calls_saved']} ({report['savings_pct']:.1f}%)",
        f"Change recall:      {report['detected_changes']}/{report['real_changes']} "
        f"({report['recall_pct']:.1f}%, within {report['recall_window_frames']} frames)",
        f"False wakeups:      {report['false_wakeups']}",
        f"Gate latency (ms):  p50={lat['p50']:.4f}  p99={lat['p99']:.4f}  mean={lat['mean']:.4f}",
        "",
        "Per-event detections:",
        f"  {'Event':<22} {'Onset':>5} {'Trigger':>7} {'Delay':>5} {'Novelty':>7}  {'ROI Cell'}",
        f"  {'-' * 22} {'-' * 5} {'-' * 7} {'-' * 5} {'-' * 7}  {'-' * 11}",
    ]
    for ev in report["events"]:
        trigger = str(ev["trigger_frame"]) if ev["trigger_frame"] is not None else "MISS"
        delay = str(ev["delay_frames"]) if ev["delay_frames"] is not None else "-"
        novelty = f"{ev['novelty_score']:.4f}" if ev["novelty_score"] is not None else "-"
        cell = str(tuple(ev["roi_cell"])) if ev["roi_cell"] is not None else "-"
        lines.append(
            f"  {ev['name']:<22} {ev['onset_frame']:>5} {trigger:>7} "
            f"{delay:>5} {novelty:>7}  {cell}"
        )

    lines.extend(
        [
            "",
            "Suppression breakdown:",
            f"  below_threshold:  {sup['below_threshold']}",
            f"  hysteresis:       {sup['hysteresis']}",
            f"  debounce:         {sup['debounce']}",
            f"  cooldown:         {sup['cooldown']}",
            f"  cell_cooldown:    {sup['cell_cooldown']}",
            f"  warmup:           {sup['warmup']}",
            "",
            "Transient glitches rejected:",
        ]
    )
    for g in report["glitches"]:
        lines.append(
            f"  frame {g['frame']:>3} ({g['zone']:<5}, {g['label']:<16}): "
            f"novelty={g['novelty_score']:.4f} -> {g['reason']}"
        )

    return "\n".join(lines)


def run_demo(*, as_json: bool = False) -> dict[str, Any]:
    """Run the deterministic 1,000-frame room monitoring wakeup demo.

    Args:
        as_json: When True, prints structured JSON; otherwise prints a
            compact plain-text summary table.

    Returns:
        Structured report dictionary containing parameters, metrics, per-event
        detections, glitch outcomes, and wakeup records.
    """
    rng = random.Random(SEED)
    embeddings = _build_embeddings(rng)
    wakeups: list[dict[str, Any]] = []
    glitch_outcomes: list[dict[str, Any]] = []

    def on_novelty(
        frame: dict[str, Any],
        xyz: XYZ,
        t: int,
        novelty_score: float,
        roi: Any,
    ) -> str:
        wakeups.append(
            {
                "frame": frame["frame_index"],
                "zone": frame["zone"],
                "t_ms": t,
                "xyz": list(xyz),
                "novelty_score": round(novelty_score, 4),
                "roi_cell": list(roi.cell) if roi is not None else None,
                "roi": roi.to_dict() if roi is not None else None,
                "matched_event": None,
            }
        )
        return "vlm_invoked"

    config = GateConfig(
        trigger_threshold=GATE_TRIGGER_THRESHOLD,
        reset_threshold=GATE_RESET_THRESHOLD,
        min_consecutive_frames=GATE_MIN_CONSECUTIVE_FRAMES,
        cooldown_ms=GATE_COOLDOWN_MS,
        cell_cooldown_ms=GATE_CELL_COOLDOWN_MS,
        spatial_radius=GATE_SPATIAL_RADIUS,
        cell_resolution=GATE_CELL_RESOLUTION,
        novelty_mode="latest",
        warmup_frames=WARMUP_FRAMES,
        remember_on_wakeup=True,
        per_cell_state=True,
        derive_roi=True,
        scene_id="room_monitor_demo",
        vector_size=VECTOR_DIM,
    )
    gate = NoveltyVLMGate(on_novelty=on_novelty, config=config)

    for frame_index in range(NUM_FRAMES):
        zone = _zone_for_frame(frame_index)
        t_ms = frame_index * FRAME_INTERVAL_MS
        state_name = _state_for_zone(zone.name, frame_index)
        base_vec = embeddings[state_name]

        glitch = GLITCH_BY_FRAME.get(frame_index)
        if glitch is not None:
            spike_dir = _rand_unit(rng, VECTOR_DIM)
            obs_vec = _mix_unit(base_vec, spike_dir, glitch.strength * 2.0)
        else:
            obs_vec = _add_noise(rng, base_vec, NOISE_SIGMA)

        decision = gate.observe(
            {"frame_index": frame_index, "zone": zone.name, "t_ms": t_ms},
            zone.xyz,
            t_ms,
            obs_vec,
        )

        if glitch is not None:
            glitch_outcomes.append(
                {
                    "frame": frame_index,
                    "zone": zone.name,
                    "xyz": list(zone.xyz),
                    "label": glitch.label,
                    "novelty_score": round(decision.novelty_score, 4),
                    "reason": decision.reason,
                    "triggered": decision.triggered,
                }
            )

    report = _build_report(
        config=config,
        gate=gate,
        wakeups=wakeups,
        glitch_outcomes=glitch_outcomes,
    )
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_summary(report))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic 1,000-frame LOCI VLM wakeup gate demo.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON instead of the plain-text summary.",
    )
    args = parser.parse_args(argv)
    run_demo(as_json=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
