#!/usr/bin/env python3
"""Deterministic noisy-room benchmark for online two-tier spatial anchor memory.

Evaluates :class:`loci.temporal.anchors.AnchorMemory` against a raw-frame
baseline (latest raw observation stored per ``(scene_id, cell_id)``) using
fixed seeds, injected logical timestamps (zero wall clock), and realistic
embedding noise + continuous pose jitter.

Phases:
1. Warm-up (60 s at 2 Hz): 8 static room landmarks placed across the room.
2. Steady-state noisy stream (600 s at 2 Hz, >10,000 raw observations):
   ongoing static landmark observations (some frequent, some moderate, some
   infrequent), 25 transient walk-through bursts (1-3 frames, 0.5-1.5 s),
   40 single-frame sensor glitches, 8 real persistent object moves (4 in-place
   replacements + 4 relocations to empty cells, persisting >= 20 s), and
   immediate post-transient background re-observation after occluding bursts
   and glitches to measure exit-afterimage false positives.
3. Abandonment / Ebbinghaus forgetting phase: stop observing the 2 infrequent
   landmarks while reinforcing the remaining landmarks every 15 min past the
   decay horizon.

Run:
    uv run --all-groups python benchmarks/memory_consolidation_benchmark.py \\
        --output benchmarks/results/memory_consolidation_latest.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import platform
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from loci.schema import WorldState
from loci.temporal.anchors import AnchorMemory, AnchorPolicy, _encode_spatial_cell

DEFAULT_SEED = 42
DEFAULT_HELD_OUT_SEEDS = (101, 202, 303)
DEFAULT_VECTOR_DIM = 64
BASE_MS = 1_700_000_000_000
STEP_MS = 500  # 2 Hz
SCENE_ID = "noisy_living_room"

# Default scenario dimensions (kept realistic, not tuned to flatter numbers).
NUM_LANDMARKS = 8
WARMUP_SECONDS = 60
STEADY_SECONDS = 600
FORGET_PHASE_HOURS = 18
FORGET_REINFORCE_INTERVAL_MS = 900_000  # 15 min
NUM_TRANSIENT_BURSTS = 25
NUM_SINGLE_FRAME_GLITCHES = 40
NUM_INPLACE_MOVES = 4
NUM_RELOCATED_MOVES = 4
MIN_MOVE_PERSIST_SECONDS = 20
EMBEDDING_NOISE_SIGMA = 0.055
EVENT_NOISE_SIGMA = 0.03
POSE_JITTER_SIGMA = 0.008

# Transparent conservative byte estimate per stored record:
# raw observation assumes float32 payload + fixed metadata;
# anchor and buffer records charge float64 centroid + extra bookkeeping.
_RAW_META_BYTES = 64
_ANCHOR_META_BYTES = 160
_BUFFER_META_BYTES = 112


@dataclass(frozen=True)
class _Landmark:
    index: int
    label: str
    pos: tuple[float, float, float]
    home_cell_id: int
    vector: list[float]
    cadence_ticks: int  # 1 = every tick (2 Hz), 2 = 1 Hz, etc.
    abandoned_in_phase3: bool
    near_boundary: bool


@dataclass(frozen=True)
class _StreamEvent:
    timestamp_ms: int
    state: WorldState
    kind: str  # warmup | static | burst | glitch | exit_afterimage | move | forget_reinforce
    event_id: str | None
    landmark_index: int | None
    home_cell_id: int | None
    encoded_cell_id: int


def _normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return values
    return [v / norm for v in values]


def _cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)
    return max(-1.0, min(1.0, sim))


def _random_unit_vector(rng: random.Random, dim: int) -> list[float]:
    return _normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])


def _noisy_vector(
    rng: random.Random,
    base: list[float],
    sigma: float,
) -> list[float]:
    return _normalize([v + rng.gauss(0.0, sigma) for v in base])


def _jitter_pos(
    rng: random.Random,
    pos: tuple[float, float, float],
    sigma: float,
) -> tuple[float, float, float]:
    def clamp(val: float) -> float:
        return max(0.0, min(1.0, val))

    return (
        clamp(pos[0] + rng.gauss(0.0, sigma)),
        clamp(pos[1] + rng.gauss(0.0, sigma)),
        clamp(pos[2] + rng.gauss(0.0, sigma)),
    )


def _dist_3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _is_near_cell_boundary(
    pos: tuple[float, float, float],
    order: int,
    margin: float,
) -> bool:
    """Return True if any axis lies within *margin* of a Hilbert cell boundary."""
    side = (1 << order) - 1
    for coord in pos:
        scaled = coord * side
        frac = scaled - math.floor(scaled)
        dist_to_half = abs(frac - 0.5) / side
        if dist_to_half <= margin:
            return True
    return False


def _sample_distinct_positions(
    rng: random.Random,
    count: int,
    *,
    existing: list[tuple[float, float, float]],
    used_cells: set[int],
    order: int,
    min_distance: float = 0.16,
) -> list[tuple[float, float, float]]:
    """Sample continuous room positions in [0.08, 0.92]^3 with distinct home cells."""
    chosen: list[tuple[float, float, float]] = []
    all_positions = list(existing)
    all_cells = set(used_cells)
    while len(chosen) < count:
        candidate = (
            rng.uniform(0.08, 0.92),
            rng.uniform(0.08, 0.92),
            rng.uniform(0.08, 0.92),
        )
        cell_id = _encode_spatial_cell(*candidate, order)
        if cell_id in all_cells:
            continue
        if any(_dist_3d(candidate, prev) < min_distance for prev in all_positions):
            continue
        chosen.append(candidate)
        all_positions.append(candidate)
        all_cells.add(cell_id)
    return chosen


def _build_scenario(
    *,
    seed: int,
    vector_dim: int,
    spatial_order: int,
    warmup_seconds: int,
    steady_seconds: int,
    forget_phase_hours: int,
    num_bursts: int,
    num_glitches: int,
    num_inplace_moves: int,
    num_relocated_moves: int,
) -> tuple[list[_StreamEvent], dict[str, Any]]:
    """Generate a repeatable noisy-room observation stream (zero wall clock)."""
    rng = random.Random(seed)
    positions = _sample_distinct_positions(
        rng,
        NUM_LANDMARKS,
        existing=[],
        used_cells=set(),
        order=spatial_order,
    )
    used_cells = {_encode_spatial_cell(*p, spatial_order) for p in positions}

    # 4 frequent (2 Hz), 2 moderate (2 Hz, kept through Phase 3), 2 infrequent
    # (1 Hz in steady state, abandoned in Phase 3 for Ebbinghaus forgetting).
    cadences = [1, 1, 1, 1, 1, 1, 2, 2]
    landmarks: list[_Landmark] = []
    for idx, pos in enumerate(positions):
        home_cell = _encode_spatial_cell(*pos, spatial_order)
        landmarks.append(
            _Landmark(
                index=idx,
                label=f"landmark_{idx}",
                pos=pos,
                home_cell_id=home_cell,
                vector=_random_unit_vector(rng, vector_dim),
                cadence_ticks=cadences[idx],
                abandoned_in_phase3=idx >= (NUM_LANDMARKS - 2),
                near_boundary=_is_near_cell_boundary(
                    pos,
                    spatial_order,
                    margin=2.0 * POSE_JITTER_SIGMA,
                ),
            )
        )

    relocated_positions = _sample_distinct_positions(
        rng,
        num_relocated_moves,
        existing=positions,
        used_cells=used_cells,
        order=spatial_order,
    )

    warmup_ticks = max(1, (warmup_seconds * 1000) // STEP_MS)
    steady_ticks = max(1, (steady_seconds * 1000) // STEP_MS)
    min_move_ticks = max(1, (MIN_MOVE_PERSIST_SECONDS * 1000) // STEP_MS)

    events: list[_StreamEvent] = []

    def emit(
        *,
        timestamp_ms: int,
        base_pos: tuple[float, float, float],
        base_vec: list[float],
        noise_sigma: float,
        kind: str,
        label: str,
        event_id: str | None = None,
        landmark_index: int | None = None,
        home_cell_id: int | None = None,
    ) -> None:
        pos = _jitter_pos(rng, base_pos, POSE_JITTER_SIGMA)
        cell_id = _encode_spatial_cell(*pos, spatial_order)
        state = WorldState(
            x=pos[0],
            y=pos[1],
            z=pos[2],
            timestamp_ms=timestamp_ms,
            vector=_noisy_vector(rng, base_vec, noise_sigma),
            scene_id=SCENE_ID,
            scale_level="patch",
            confidence=1.0,
            metadata={"kind": kind, "label": label, "event_id": event_id},
        )
        events.append(
            _StreamEvent(
                timestamp_ms=timestamp_ms,
                state=state,
                kind=kind,
                event_id=event_id,
                landmark_index=landmark_index,
                home_cell_id=home_cell_id,
                encoded_cell_id=cell_id,
            )
        )

    # Phase 1: Warm-up (static room landmarks at 2 Hz).
    t_ms = BASE_MS
    for _tick in range(warmup_ticks):
        for lm in landmarks:
            emit(
                timestamp_ms=t_ms,
                base_pos=lm.pos,
                base_vec=lm.vector,
                noise_sigma=EMBEDDING_NOISE_SIGMA,
                kind="warmup",
                label=lm.label,
                landmark_index=lm.index,
                home_cell_id=lm.home_cell_id,
            )
        t_ms += STEP_MS

    steady_start_ms = t_ms

    # Schedule persistent moves cleanly inside steady state (leaving >= min_move_ticks
    # before Phase 2 ends so every move has ample dwell time).
    active_lm_indices = [lm.index for lm in landmarks if not lm.abandoned_in_phase3]
    inplace_targets = active_lm_indices[:num_inplace_moves]
    total_moves = num_inplace_moves + num_relocated_moves
    latest_move_start = max(1, steady_ticks - min_move_ticks - 10)
    move_start_ticks: list[int] = []
    if total_moves > 0:
        span = max(1, latest_move_start - 20)
        for i in range(total_moves):
            base_tick = 20 + int((i * span) / total_moves)
            jitter = rng.randint(0, max(0, min(10, span // max(1, total_moves) - 1)))
            move_start_ticks.append(min(latest_move_start, base_tick + jitter))

    move_specs: list[dict[str, Any]] = []
    # Current active appearance per landmark (updated after in-place replacement).
    lm_current_vec: dict[int, list[float]] = {lm.index: lm.vector for lm in landmarks}
    inplace_activation: dict[int, tuple[int, str, list[float]]] = {}
    relocated_specs: list[tuple[int, str, tuple[float, float, float], list[float], int]] = []

    for i in range(num_inplace_moves):
        lm_idx = inplace_targets[i]
        start_tick = move_start_ticks[i]
        move_id = f"move_inplace_{i}"
        new_vec = _random_unit_vector(rng, vector_dim)
        inplace_activation[lm_idx] = (start_tick, move_id, new_vec)
        move_specs.append(
            {
                "event_id": move_id,
                "move_type": "inplace_replacement",
                "start_ms": steady_start_ms + start_tick * STEP_MS,
                "home_cell_id": landmarks[lm_idx].home_cell_id,
                "landmark_index": lm_idx,
            }
        )

    for j in range(num_relocated_moves):
        start_tick = move_start_ticks[num_inplace_moves + j]
        move_id = f"move_relocated_{j}"
        rel_pos = relocated_positions[j]
        rel_vec = _random_unit_vector(rng, vector_dim)
        rel_cell = _encode_spatial_cell(*rel_pos, spatial_order)
        relocated_specs.append((start_tick, move_id, rel_pos, rel_vec, rel_cell))
        move_specs.append(
            {
                "event_id": move_id,
                "move_type": "relocation",
                "start_ms": steady_start_ms + start_tick * STEP_MS,
                "home_cell_id": rel_cell,
                "landmark_index": None,
            }
        )

    # Schedule non-overlapping transient bursts (1-3 frames = 0.5-1.5 s) and
    # single-frame sensor glitches on landmark cells, avoiding the first few
    # ticks of in-place moves so events stay cleanly attributable.
    reserved: set[tuple[int, int]] = set()
    for lm_idx, (start_tick, _move_id, _vec) in inplace_activation.items():
        for dt in range(max(0, start_tick - 2), min(steady_ticks, start_tick + min_move_ticks + 4)):
            reserved.add((lm_idx, dt))

    burst_schedule: dict[tuple[int, int], tuple[str, list[float]]] = {}
    exit_afterimage_schedule: dict[tuple[int, int], str] = {}
    glitch_schedule: dict[tuple[int, int], tuple[str, list[float]]] = {}

    def try_place_window(
        *,
        duration_ticks: int,
        candidates: list[int],
    ) -> tuple[int, int] | None:
        max_start = steady_ticks - duration_ticks - 2
        if max_start <= 2:
            return None
        for _ in range(500):
            lm_idx = rng.choice(candidates)
            start_tick = rng.randint(2, max_start)
            # Align with cadence when cadence_ticks > 1 so exit bg is scheduled naturally.
            if landmarks[lm_idx].cadence_ticks > 1:
                start_tick -= start_tick % landmarks[lm_idx].cadence_ticks
                if start_tick < 2 or start_tick > max_start:
                    continue
            slots = [(lm_idx, t) for t in range(start_tick, start_tick + duration_ticks + 2)]
            if any(slot in reserved for slot in slots):
                continue
            for slot in slots:
                reserved.add(slot)
            return lm_idx, start_tick
        return None

    for b in range(num_bursts):
        duration = rng.randint(1, 3)  # 0.5 s - 1.5 s span (dwell 0, 500, or 1000 ms)
        placed = try_place_window(duration_ticks=duration, candidates=active_lm_indices)
        if placed is None:
            continue
        lm_idx, start_tick = placed
        event_id = f"burst_{b}"
        burst_vec = _random_unit_vector(rng, vector_dim)
        for offset in range(duration):
            burst_schedule[(lm_idx, start_tick + offset)] = (event_id, burst_vec)
        exit_afterimage_schedule[(lm_idx, start_tick + duration)] = event_id

    for g in range(num_glitches):
        placed = try_place_window(duration_ticks=1, candidates=active_lm_indices)
        if placed is None:
            continue
        lm_idx, start_tick = placed
        event_id = f"glitch_{g}"
        glitch_vec = _random_unit_vector(rng, vector_dim)
        glitch_schedule[(lm_idx, start_tick)] = (event_id, glitch_vec)
        exit_afterimage_schedule[(lm_idx, start_tick + 1)] = event_id

    # Phase 2: Steady-state noisy stream.
    for tick in range(steady_ticks):
        tick_ms = steady_start_ms + tick * STEP_MS
        for lm in landmarks:
            # Check in-place persistent move activation.
            activation = inplace_activation.get(lm.index)
            if activation is not None and tick >= activation[0]:
                start_tick, move_id, new_vec = activation
                lm_current_vec[lm.index] = new_vec
                if tick < start_tick + min_move_ticks:
                    emit(
                        timestamp_ms=tick_ms,
                        base_pos=lm.pos,
                        base_vec=new_vec,
                        noise_sigma=EMBEDDING_NOISE_SIGMA,
                        kind="move",
                        label=move_id,
                        event_id=move_id,
                        landmark_index=lm.index,
                        home_cell_id=lm.home_cell_id,
                    )
                    continue

            key = (lm.index, tick)
            if key in burst_schedule:
                event_id, burst_vec = burst_schedule[key]
                emit(
                    timestamp_ms=tick_ms,
                    base_pos=lm.pos,
                    base_vec=burst_vec,
                    noise_sigma=EVENT_NOISE_SIGMA,
                    kind="burst",
                    label=event_id,
                    event_id=event_id,
                    landmark_index=lm.index,
                    home_cell_id=lm.home_cell_id,
                )
            elif key in glitch_schedule:
                event_id, glitch_vec = glitch_schedule[key]
                emit(
                    timestamp_ms=tick_ms,
                    base_pos=lm.pos,
                    base_vec=glitch_vec,
                    noise_sigma=EVENT_NOISE_SIGMA,
                    kind="glitch",
                    label=event_id,
                    event_id=event_id,
                    landmark_index=lm.index,
                    home_cell_id=lm.home_cell_id,
                )
            elif key in exit_afterimage_schedule:
                event_id = exit_afterimage_schedule[key]
                emit(
                    timestamp_ms=tick_ms,
                    base_pos=lm.pos,
                    base_vec=lm_current_vec[lm.index],
                    noise_sigma=EMBEDDING_NOISE_SIGMA,
                    kind="exit_afterimage",
                    label=lm.label,
                    event_id=event_id,
                    landmark_index=lm.index,
                    home_cell_id=lm.home_cell_id,
                )
            elif tick % lm.cadence_ticks == 0:
                emit(
                    timestamp_ms=tick_ms,
                    base_pos=lm.pos,
                    base_vec=lm_current_vec[lm.index],
                    noise_sigma=EMBEDDING_NOISE_SIGMA,
                    kind="static",
                    label=lm.label,
                    landmark_index=lm.index,
                    home_cell_id=lm.home_cell_id,
                )

        # Relocated persistent objects observed at 2 Hz from move start onward.
        for start_tick, move_id, rel_pos, rel_vec, rel_cell in relocated_specs:
            if tick >= start_tick:
                kind = "move" if tick < start_tick + min_move_ticks else "static"
                emit(
                    timestamp_ms=tick_ms,
                    base_pos=rel_pos,
                    base_vec=rel_vec,
                    noise_sigma=EMBEDDING_NOISE_SIGMA,
                    kind=kind,
                    label=move_id,
                    event_id=move_id if kind == "move" else None,
                    landmark_index=None,
                    home_cell_id=rel_cell,
                )

    # Phase 3: Abandonment / Ebbinghaus forgetting phase.
    # Stop observing the 2 infrequent landmarks while reinforcing the others
    # every 15 minutes through the forgetting horizon.
    phase3_start_ms = steady_start_ms + steady_ticks * STEP_MS
    phase3_end_ms = phase3_start_ms + forget_phase_hours * 3_600_000
    t_ms = phase3_start_ms + FORGET_REINFORCE_INTERVAL_MS
    while t_ms <= phase3_end_ms:
        for lm in landmarks:
            if lm.abandoned_in_phase3:
                continue
            emit(
                timestamp_ms=t_ms,
                base_pos=lm.pos,
                base_vec=lm_current_vec[lm.index],
                noise_sigma=EMBEDDING_NOISE_SIGMA,
                kind="forget_reinforce",
                label=lm.label,
                landmark_index=lm.index,
                home_cell_id=lm.home_cell_id,
            )
        t_ms += FORGET_REINFORCE_INTERVAL_MS

    meta: dict[str, Any] = {
        "landmarks": landmarks,
        "move_specs": move_specs,
        "relocated_specs": relocated_specs,
        "num_bursts_scheduled": len({eid for eid, _ in burst_schedule.values()}),
        "num_glitches_scheduled": len(glitch_schedule),
        "phase3_end_ms": phase3_end_ms,
        "steady_start_ms": steady_start_ms,
        "phase3_start_ms": phase3_start_ms,
        "landmarks_near_boundary": sum(1 for lm in landmarks if lm.near_boundary),
        "abandoned_home_cells": {lm.home_cell_id for lm in landmarks if lm.abandoned_in_phase3},
        "retained_home_cells": {lm.home_cell_id for lm in landmarks if not lm.abandoned_in_phase3},
    }
    return events, meta


def _safe_rate(num: int, den: int) -> float:
    return 0.0 if den == 0 else num / den


def _safe_ratio(num: float, den: float) -> float:
    return 0.0 if den <= 0.0 else num / den


def _estimate_bytes(
    *,
    raw_observations: int,
    anchor_count: int,
    buffer_count: int,
    vector_dim: int,
) -> tuple[int, int]:
    raw_bytes = raw_observations * (vector_dim * 4 + _RAW_META_BYTES)
    anchor_bytes = anchor_count * (vector_dim * 8 + _ANCHOR_META_BYTES)
    buffer_bytes = buffer_count * (vector_dim * 8 + _BUFFER_META_BYTES)
    return raw_bytes, anchor_bytes + buffer_bytes


def _policy_to_dict(policy: AnchorPolicy) -> dict[str, Any]:
    return asdict(policy)


def _evaluate_stream(
    *,
    seed: int,
    policy: AnchorPolicy,
    vector_dim: int = DEFAULT_VECTOR_DIM,
    warmup_seconds: int = WARMUP_SECONDS,
    steady_seconds: int = STEADY_SECONDS,
    forget_phase_hours: int = FORGET_PHASE_HOURS,
    num_bursts: int = NUM_TRANSIENT_BURSTS,
    num_glitches: int = NUM_SINGLE_FRAME_GLITCHES,
    num_inplace_moves: int = NUM_INPLACE_MOVES,
    num_relocated_moves: int = NUM_RELOCATED_MOVES,
) -> dict[str, Any]:
    """Run one deterministic seed and return all benchmark metrics."""
    events, meta = _build_scenario(
        seed=seed,
        vector_dim=vector_dim,
        spatial_order=policy.spatial_order,
        warmup_seconds=warmup_seconds,
        steady_seconds=steady_seconds,
        forget_phase_hours=forget_phase_hours,
        num_bursts=num_bursts,
        num_glitches=num_glitches,
        num_inplace_moves=num_inplace_moves,
        num_relocated_moves=num_relocated_moves,
    )

    memory = AnchorMemory(policy)
    raw_latest_by_cell: dict[tuple[str, int], list[float]] = {}
    threshold = policy.novelty_threshold

    peak_total = 0
    peak_anchors = 0
    peak_buffer = 0

    # Novelty counters segmented by observation kind.
    burst_obs = 0
    exit_obs = 0
    static_obs = 0

    raw_burst_fp = 0
    raw_exit_fp = 0
    raw_static_fp = 0

    inst_burst_fp = 0
    inst_exit_fp = 0
    inst_static_fp = 0

    pers_burst_fp = 0
    pers_exit_fp = 0
    pers_static_fp = 0

    transient_promoted_obs = 0
    transient_vectors_by_cell: dict[int, list[list[float]]] = {}

    # Persistent move tracking.
    move_start_by_id: dict[str, int] = {
        spec["event_id"]: spec["start_ms"] for spec in meta["move_specs"]
    }
    move_first_confirm_ms: dict[str, int] = {}
    move_first_instant_ms: dict[str, int] = {}
    move_promoted_ids: set[str] = set()

    # Cell-boundary jitter diagnostics across non-transient observations.
    landmark_eval_obs = 0
    boundary_flip_obs = 0
    all_tracked_eval_obs = 0
    all_tracked_boundary_flip_obs = 0
    jitter_instant_fp = 0
    jitter_persistent_fp = 0
    jitter_promoted_anchors: set[str] = set()

    for ev in events:
        cell_key = (ev.state.scene_id, ev.encoded_cell_id)
        prev_raw = raw_latest_by_cell.get(cell_key)
        raw_score = 1.0 if prev_raw is None else 1.0 - max(0.0, _cosine(ev.state.vector, prev_raw))
        raw_is_novel = raw_score >= threshold
        raw_latest_by_cell[cell_key] = ev.state.vector

        obs = memory.observe(ev.state)
        total_retained = obs.active_anchors + obs.buffer_size
        if total_retained > peak_total:
            peak_total = total_retained
        if obs.active_anchors > peak_anchors:
            peak_anchors = obs.active_anchors
        if obs.buffer_size > peak_buffer:
            peak_buffer = obs.buffer_size

        is_landmark_boundary_flip = (
            ev.landmark_index is not None
            and ev.home_cell_id is not None
            and ev.encoded_cell_id != ev.home_cell_id
        )
        is_tracked_boundary_flip = (
            ev.kind not in ("burst", "glitch")
            and ev.home_cell_id is not None
            and ev.encoded_cell_id != ev.home_cell_id
        )
        if ev.kind not in ("burst", "glitch") and ev.home_cell_id is not None:
            all_tracked_eval_obs += 1
            if is_tracked_boundary_flip:
                all_tracked_boundary_flip_obs += 1
                if obs.action == "promoted" and obs.anchor_id is not None:
                    jitter_promoted_anchors.add(obs.anchor_id)

        if ev.kind in ("burst", "glitch"):
            burst_obs += 1
            if raw_is_novel:
                raw_burst_fp += 1
            if obs.novelty.is_novel:
                inst_burst_fp += 1
            if obs.novelty.is_persistent_novel:
                pers_burst_fp += 1
            if obs.action == "promoted":
                transient_promoted_obs += 1
            transient_vectors_by_cell.setdefault(ev.encoded_cell_id, []).append(ev.state.vector)
        elif ev.kind == "exit_afterimage":
            exit_obs += 1
            if raw_is_novel:
                raw_exit_fp += 1
            if obs.novelty.is_novel:
                inst_exit_fp += 1
            if obs.novelty.is_persistent_novel:
                pers_exit_fp += 1
            landmark_eval_obs += 1
            if is_landmark_boundary_flip:
                boundary_flip_obs += 1
                if obs.novelty.is_novel:
                    jitter_instant_fp += 1
                if obs.novelty.is_persistent_novel:
                    jitter_persistent_fp += 1
        elif ev.kind == "static":
            static_obs += 1
            if raw_is_novel:
                raw_static_fp += 1
            if obs.novelty.is_novel:
                inst_static_fp += 1
            if obs.novelty.is_persistent_novel:
                pers_static_fp += 1
            if ev.landmark_index is not None:
                landmark_eval_obs += 1
                if is_landmark_boundary_flip:
                    boundary_flip_obs += 1
                    if obs.novelty.is_novel:
                        jitter_instant_fp += 1
                    if obs.novelty.is_persistent_novel:
                        jitter_persistent_fp += 1
        elif ev.kind in ("warmup", "forget_reinforce") and ev.landmark_index is not None:
            landmark_eval_obs += 1
            if is_landmark_boundary_flip:
                boundary_flip_obs += 1
                if obs.novelty.is_novel:
                    jitter_instant_fp += 1
                if obs.novelty.is_persistent_novel:
                    jitter_persistent_fp += 1
        elif ev.kind == "move" and ev.event_id is not None:
            if obs.novelty.is_novel and ev.event_id not in move_first_instant_ms:
                move_first_instant_ms[ev.event_id] = ev.timestamp_ms
            if obs.novelty.is_persistent_novel and ev.event_id not in move_first_confirm_ms:
                move_first_confirm_ms[ev.event_id] = ev.timestamp_ms
            if obs.action == "promoted":
                move_promoted_ids.add(ev.event_id)

    final_now_ms = int(meta["phase3_end_ms"])
    memory.consolidate(now_ms=final_now_ms)
    stats = memory.stats(now_ms=final_now_ms)
    live_anchors = memory.anchors(now_ms=final_now_ms)

    # Also detect any delayed promotion of a transient pattern into live anchors.
    transient_matching_anchors = 0
    for anchor in live_anchors:
        candidates = transient_vectors_by_cell.get(anchor.cell_id)
        if candidates and any(
            _cosine(anchor.vector, vec) >= policy.merge_similarity for vec in candidates
        ):
            transient_matching_anchors += 1
    transient_promoted_count = max(transient_promoted_obs, transient_matching_anchors)

    # Ebbinghaus forgetting accounting using home cells (and exact landmark match).
    live_cells = {a.cell_id for a in live_anchors}
    abandoned_cells: set[int] = meta["abandoned_home_cells"]
    retained_cells: set[int] = meta["retained_home_cells"]
    forgotten_abandoned = sum(1 for c in abandoned_cells if c not in live_cells)
    retained_reinforced = sum(1 for c in retained_cells if c in live_cells)

    # Also compute effective half-life stats for surviving reinforced anchors.
    reinforced_half_lives = [
        a.effective_half_life_ms for a in live_anchors if a.cell_id in retained_cells
    ]
    mean_reinforced_half_life_h = (
        statistics.fmean(reinforced_half_lives) / 3_600_000.0 if reinforced_half_lives else 0.0
    )

    # Persistent move recall & detection latency.
    total_moves = len(move_start_by_id)
    latencies = [
        move_first_confirm_ms[mid] - move_start_by_id[mid] for mid in sorted(move_first_confirm_ms)
    ]
    instant_latencies = [
        move_first_instant_ms[mid] - move_start_by_id[mid] for mid in sorted(move_first_instant_ms)
    ]

    raw_observations = stats.observations_seen
    anchor_count = stats.active_anchors
    buffer_count = stats.buffer_size
    total_retained_records = anchor_count + buffer_count
    raw_bytes, total_bytes = _estimate_bytes(
        raw_observations=raw_observations,
        anchor_count=anchor_count,
        buffer_count=buffer_count,
        vector_dim=vector_dim,
    )

    raw_transient_total_fp = raw_burst_fp + raw_exit_fp
    inst_transient_total_fp = inst_burst_fp + inst_exit_fp
    pers_transient_total_fp = pers_burst_fp + pers_exit_fp
    transient_total_obs = burst_obs + exit_obs

    suppression_vs_raw = (
        1.0 - (pers_transient_total_fp / raw_transient_total_fp)
        if raw_transient_total_fp > 0
        else 1.0
    )
    suppression_vs_instant = (
        1.0 - (pers_transient_total_fp / inst_transient_total_fp)
        if inst_transient_total_fp > 0
        else 1.0
    )

    return {
        "seed": seed,
        "storage": {
            "raw_observations": raw_observations,
            "raw_baseline_latest_per_cell_records": len(raw_latest_by_cell),
            "anchor_count": anchor_count,
            "buffer_count": buffer_count,
            "total_retained_records": total_retained_records,
            "peak_anchor_count": peak_anchors,
            "peak_buffer_count": peak_buffer,
            "peak_total_retained_records": peak_total,
            "compression_ratio_total": round(
                _safe_ratio(raw_observations, total_retained_records), 2
            ),
            "compression_ratio_peak": round(_safe_ratio(raw_observations, peak_total), 2),
            "compression_ratio_anchors_only": round(_safe_ratio(raw_observations, anchor_count), 2),
            "raw_estimated_bytes": raw_bytes,
            "total_estimated_bytes": total_bytes,
            "byte_compression_ratio": round(_safe_ratio(raw_bytes, total_bytes), 2),
            "byte_model": {
                "raw_record_bytes": vector_dim * 4 + _RAW_META_BYTES,
                "anchor_record_bytes": vector_dim * 8 + _ANCHOR_META_BYTES,
                "buffer_record_bytes": vector_dim * 8 + _BUFFER_META_BYTES,
            },
            "merged_hits": stats.total_hits_compacted,
            "total_reinforced": stats.total_reinforced,
            "total_promoted": stats.total_promoted,
            "total_merged": stats.total_merged,
            "forgotten_anchors": stats.total_forgotten,
            "evicted_buffer_entries": stats.total_evicted,
        },
        "novelty": {
            "burst_and_glitch_obs": burst_obs,
            "exit_afterimage_obs": exit_obs,
            "transient_total_obs": transient_total_obs,
            "static_obs": static_obs,
            "num_bursts_scheduled": meta["num_bursts_scheduled"],
            "num_glitches_scheduled": meta["num_glitches_scheduled"],
            "raw_baseline_burst_fp_count": raw_burst_fp,
            "raw_baseline_burst_fp_rate": round(_safe_rate(raw_burst_fp, burst_obs), 4),
            "raw_baseline_exit_afterimage_fp_count": raw_exit_fp,
            "raw_baseline_exit_afterimage_fp_rate": round(_safe_rate(raw_exit_fp, exit_obs), 4),
            "raw_baseline_transient_total_fp_count": raw_transient_total_fp,
            "raw_baseline_transient_total_fp_rate": round(
                _safe_rate(raw_transient_total_fp, transient_total_obs), 4
            ),
            "raw_baseline_static_fp_count": raw_static_fp,
            "raw_baseline_static_fp_rate": round(_safe_rate(raw_static_fp, static_obs), 4),
            "anchor_instant_burst_fp_count": inst_burst_fp,
            "anchor_instant_burst_fp_rate": round(_safe_rate(inst_burst_fp, burst_obs), 4),
            "anchor_instant_exit_afterimage_fp_count": inst_exit_fp,
            "anchor_instant_exit_afterimage_fp_rate": round(_safe_rate(inst_exit_fp, exit_obs), 4),
            "anchor_instant_transient_total_fp_count": inst_transient_total_fp,
            "anchor_instant_transient_total_fp_rate": round(
                _safe_rate(inst_transient_total_fp, transient_total_obs), 4
            ),
            "anchor_instant_static_fp_count": inst_static_fp,
            "anchor_instant_static_fp_rate": round(_safe_rate(inst_static_fp, static_obs), 4),
            "anchor_persistent_burst_fp_count": pers_burst_fp,
            "anchor_persistent_burst_fp_rate": round(_safe_rate(pers_burst_fp, burst_obs), 4),
            "anchor_persistent_exit_afterimage_fp_count": pers_exit_fp,
            "anchor_persistent_exit_afterimage_fp_rate": round(
                _safe_rate(pers_exit_fp, exit_obs), 4
            ),
            "anchor_persistent_transient_total_fp_count": pers_transient_total_fp,
            "anchor_persistent_transient_total_fp_rate": round(
                _safe_rate(pers_transient_total_fp, transient_total_obs), 4
            ),
            "anchor_persistent_static_fp_count": pers_static_fp,
            "anchor_persistent_static_fp_rate": round(_safe_rate(pers_static_fp, static_obs), 4),
            "transient_suppression_rate": round(suppression_vs_raw, 4),
            "transient_suppression_vs_instant_rate": round(suppression_vs_instant, 4),
            "transient_promoted_count": transient_promoted_count,
            "transient_promoted_obs": transient_promoted_obs,
            "transient_matching_live_anchors": transient_matching_anchors,
        },
        "persistent_move_recall": {
            "total_moves": total_moves,
            "detected_moves": len(latencies),
            "promoted_moves": len(move_promoted_ids),
            "recall": round(_safe_rate(len(latencies), total_moves), 4),
            "mean_detection_latency_ms": round(statistics.fmean(latencies), 1)
            if latencies
            else 0.0,
            "max_detection_latency_ms": max(latencies) if latencies else 0,
            "mean_instant_detection_latency_ms": round(statistics.fmean(instant_latencies), 1)
            if instant_latencies
            else 0.0,
        },
        "ebbinghaus_forgetting": {
            "abandoned_landmarks": len(abandoned_cells),
            "forgotten_abandoned": forgotten_abandoned,
            "retained_reinforced": retained_reinforced,
            "expected_reinforced": len(retained_cells),
            "forget_phase_hours": forget_phase_hours,
            "mean_reinforced_effective_half_life_hours": round(mean_reinforced_half_life_h, 2),
        },
        "jitter_diagnostics": {
            "landmarks_total": NUM_LANDMARKS,
            "landmarks_near_boundary": meta["landmarks_near_boundary"],
            "expected_object_states": NUM_LANDMARKS + num_inplace_moves + num_relocated_moves,
            "excess_promoted_anchors": max(
                0,
                stats.total_promoted - (NUM_LANDMARKS + num_inplace_moves + num_relocated_moves),
            ),
            "landmark_eval_obs": landmark_eval_obs,
            "boundary_flip_obs": boundary_flip_obs,
            "boundary_flip_rate": round(_safe_rate(boundary_flip_obs, landmark_eval_obs), 4),
            "all_tracked_eval_obs": all_tracked_eval_obs,
            "all_tracked_boundary_flip_obs": all_tracked_boundary_flip_obs,
            "all_tracked_boundary_flip_rate": round(
                _safe_rate(all_tracked_boundary_flip_obs, all_tracked_eval_obs), 4
            ),
            "jitter_instant_fp_count": jitter_instant_fp,
            "jitter_persistent_fp_count": jitter_persistent_fp,
            "jitter_promoted_anchors": len(jitter_promoted_anchors),
        },
    }


def _aggregate_seeds(per_seed: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not per_seed:
        return {}
    extractors = {
        "compression_ratio_total": lambda r: float(r["storage"]["compression_ratio_total"]),
        "compression_ratio_peak": lambda r: float(r["storage"]["compression_ratio_peak"]),
        "byte_compression_ratio": lambda r: float(r["storage"]["byte_compression_ratio"]),
        "transient_suppression_rate": lambda r: float(r["novelty"]["transient_suppression_rate"]),
        "transient_promoted_count": lambda r: float(r["novelty"]["transient_promoted_count"]),
        "raw_baseline_exit_afterimage_fp_rate": lambda r: float(
            r["novelty"]["raw_baseline_exit_afterimage_fp_rate"]
        ),
        "anchor_instant_exit_afterimage_fp_rate": lambda r: float(
            r["novelty"]["anchor_instant_exit_afterimage_fp_rate"]
        ),
        "anchor_persistent_exit_afterimage_fp_rate": lambda r: float(
            r["novelty"]["anchor_persistent_exit_afterimage_fp_rate"]
        ),
        "anchor_persistent_static_fp_rate": lambda r: float(
            r["novelty"]["anchor_persistent_static_fp_rate"]
        ),
        "persistent_move_recall": lambda r: float(r["persistent_move_recall"]["recall"]),
        "mean_detection_latency_ms": lambda r: float(
            r["persistent_move_recall"]["mean_detection_latency_ms"]
        ),
        "max_detection_latency_ms": lambda r: float(
            r["persistent_move_recall"]["max_detection_latency_ms"]
        ),
        "forgotten_abandoned": lambda r: float(r["ebbinghaus_forgetting"]["forgotten_abandoned"]),
        "retained_reinforced": lambda r: float(r["ebbinghaus_forgetting"]["retained_reinforced"]),
        "boundary_flip_rate": lambda r: float(r["jitter_diagnostics"]["boundary_flip_rate"]),
        "jitter_persistent_fp_count": lambda r: float(
            r["jitter_diagnostics"]["jitter_persistent_fp_count"]
        ),
        "jitter_promoted_anchors": lambda r: float(
            r["jitter_diagnostics"]["jitter_promoted_anchors"]
        ),
        "excess_promoted_anchors": lambda r: float(
            r["jitter_diagnostics"]["excess_promoted_anchors"]
        ),
    }
    agg: dict[str, dict[str, float]] = {}
    for metric_name, fn in extractors.items():
        vals = [fn(r) for r in per_seed]
        agg[metric_name] = {
            "min": round(min(vals), 4),
            "mean": round(statistics.fmean(vals), 4),
            "max": round(max(vals), 4),
        }
    return agg


def run_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    held_out_seeds: tuple[int, ...] = DEFAULT_HELD_OUT_SEEDS,
    vector_dim: int = DEFAULT_VECTOR_DIM,
    policy: AnchorPolicy | None = None,
    warmup_seconds: int = WARMUP_SECONDS,
    steady_seconds: int = STEADY_SECONDS,
    forget_phase_hours: int = FORGET_PHASE_HOURS,
    num_bursts: int = NUM_TRANSIENT_BURSTS,
    num_glitches: int = NUM_SINGLE_FRAME_GLITCHES,
    num_inplace_moves: int = NUM_INPLACE_MOVES,
    num_relocated_moves: int = NUM_RELOCATED_MOVES,
    tuning_info: dict[str, Any] | None = None,
    include_neighbor_comparison: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the noisy-room benchmark on *seed* and validate on *held_out_seeds*."""
    active_policy = policy if policy is not None else AnchorPolicy()
    train = _evaluate_stream(
        seed=seed,
        policy=active_policy,
        vector_dim=vector_dim,
        warmup_seconds=warmup_seconds,
        steady_seconds=steady_seconds,
        forget_phase_hours=forget_phase_hours,
        num_bursts=num_bursts,
        num_glitches=num_glitches,
        num_inplace_moves=num_inplace_moves,
        num_relocated_moves=num_relocated_moves,
    )

    held_out_runs = [
        _evaluate_stream(
            seed=h_seed,
            policy=active_policy,
            vector_dim=vector_dim,
            warmup_seconds=warmup_seconds,
            steady_seconds=steady_seconds,
            forget_phase_hours=forget_phase_hours,
            num_bursts=num_bursts,
            num_glitches=num_glitches,
            num_inplace_moves=num_inplace_moves,
            num_relocated_moves=num_relocated_moves,
        )
        for h_seed in held_out_seeds
    ]

    neighbor_section: dict[str, Any] | None = None
    if include_neighbor_comparison:
        neighbor_policy = dataclasses.replace(active_policy, match_neighbor_cells=True)
        neighbor_train = _evaluate_stream(
            seed=seed,
            policy=neighbor_policy,
            vector_dim=vector_dim,
            warmup_seconds=warmup_seconds,
            steady_seconds=steady_seconds,
            forget_phase_hours=forget_phase_hours,
            num_bursts=num_bursts,
            num_glitches=num_glitches,
            num_inplace_moves=num_inplace_moves,
            num_relocated_moves=num_relocated_moves,
        )
        neighbor_held_runs = [
            _evaluate_stream(
                seed=h_seed,
                policy=neighbor_policy,
                vector_dim=vector_dim,
                warmup_seconds=warmup_seconds,
                steady_seconds=steady_seconds,
                forget_phase_hours=forget_phase_hours,
                num_bursts=num_bursts,
                num_glitches=num_glitches,
                num_inplace_moves=num_inplace_moves,
                num_relocated_moves=num_relocated_moves,
            )
            for h_seed in held_out_seeds
        ]
        neighbor_section = {
            "policy": _policy_to_dict(neighbor_policy),
            "train_seed": neighbor_train,
            "held_out_seeds": {
                "runs": neighbor_held_runs,
                "aggregate": _aggregate_seeds(neighbor_held_runs),
            },
        }

    result: dict[str, Any] = {
        "config": {
            "seed": seed,
            "held_out_seeds": list(held_out_seeds),
            "vector_dim": vector_dim,
            "scene_id": SCENE_ID,
            "step_ms": STEP_MS,
            "warmup_seconds": warmup_seconds,
            "steady_seconds": steady_seconds,
            "forget_phase_hours": forget_phase_hours,
            "num_landmarks": NUM_LANDMARKS,
            "num_bursts": num_bursts,
            "num_glitches": num_glitches,
            "num_inplace_moves": num_inplace_moves,
            "num_relocated_moves": num_relocated_moves,
            "embedding_noise_sigma": EMBEDDING_NOISE_SIGMA,
            "event_noise_sigma": EVENT_NOISE_SIGMA,
            "pose_jitter_sigma": POSE_JITTER_SIGMA,
            "policy": _policy_to_dict(active_policy),
            "platform": platform.machine(),
            "python": platform.python_version(),
        },
        "storage": train["storage"],
        "novelty": train["novelty"],
        "persistent_move_recall": train["persistent_move_recall"],
        "ebbinghaus_forgetting": train["ebbinghaus_forgetting"],
        "jitter_diagnostics": train["jitter_diagnostics"],
        "held_out_seeds": {
            "runs": held_out_runs,
            "aggregate": _aggregate_seeds(held_out_runs),
        },
        "neighbor_matching": neighbor_section,
        "tuning": tuning_info
        if tuning_info is not None
        else {
            "applied": False,
            "method": "analytical_defaults",
            "note": "No parameter sweep metadata attached to this run.",
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        result["output_path"] = str(output_path)

    return result


def format_markdown(result: dict[str, Any]) -> str:
    """Format benchmark results as a concise markdown report."""
    cfg = result["config"]
    storage = result["storage"]
    novelty = result["novelty"]
    recall = result["persistent_move_recall"]
    forget = result["ebbinghaus_forgetting"]
    jitter = result["jitter_diagnostics"]
    held_agg = result.get("held_out_seeds", {}).get("aggregate", {})

    lines = [
        "",
        "## LOCI Memory Consolidation Benchmark",
        "",
        (
            f"Configuration: seed={cfg['seed']}, held_out={cfg['held_out_seeds']}, "
            f"dim={cfg['vector_dim']}, raw_obs={storage['raw_observations']}, "
            f"warmup={cfg['warmup_seconds']}s, steady={cfg['steady_seconds']}s, "
            f"forget={cfg['forget_phase_hours']}h"
        ),
        "",
        "| Category | Metric | Value |",
        "|:--|:--|--:|",
        (
            f"| Storage | final retained (anchors + buffer) | "
            f"{storage['total_retained_records']} "
            f"({storage['anchor_count']} + {storage['buffer_count']}) |"
        ),
        f"| Storage | peak retained | {storage['peak_total_retained_records']} |",
        f"| Storage | compression ratio (total) | {storage['compression_ratio_total']:.2f}x |",
        f"| Storage | compression ratio (peak) | {storage['compression_ratio_peak']:.2f}x |",
        (
            f"| Storage | compression ratio (anchors only) | "
            f"{storage['compression_ratio_anchors_only']:.2f}x |"
        ),
        f"| Storage | byte compression ratio | {storage['byte_compression_ratio']:.2f}x |",
        (
            f"| Novelty | raw baseline burst FP rate | "
            f"{novelty['raw_baseline_burst_fp_rate']:.4f} "
            f"({novelty['raw_baseline_burst_fp_count']}/{novelty['burst_and_glitch_obs']}) |"
        ),
        (
            f"| Novelty | raw baseline exit-afterimage FP rate | "
            f"{novelty['raw_baseline_exit_afterimage_fp_rate']:.4f} "
            f"({novelty['raw_baseline_exit_afterimage_fp_count']}"
            f"/{novelty['exit_afterimage_obs']}) |"
        ),
        (
            f"| Novelty | anchor instant exit-afterimage FP rate | "
            f"{novelty['anchor_instant_exit_afterimage_fp_rate']:.4f} "
            f"({novelty['anchor_instant_exit_afterimage_fp_count']}"
            f"/{novelty['exit_afterimage_obs']}) |"
        ),
        (
            f"| Novelty | anchor persistent transient FP rate | "
            f"{novelty['anchor_persistent_transient_total_fp_rate']:.4f} "
            f"({novelty['anchor_persistent_transient_total_fp_count']}"
            f"/{novelty['transient_total_obs']}) |"
        ),
        (
            f"| Novelty | transient suppression vs raw | "
            f"{novelty['transient_suppression_rate'] * 100:.2f}% |"
        ),
        f"| Novelty | transient promoted count | {novelty['transient_promoted_count']} |",
        (
            f"| Moves | persistent move recall | "
            f"{recall['recall'] * 100:.1f}% "
            f"({recall['detected_moves']}/{recall['total_moves']}) |"
        ),
        (
            f"| Moves | mean / max detection latency | "
            f"{recall['mean_detection_latency_ms']:.1f} / "
            f"{recall['max_detection_latency_ms']} ms |"
        ),
        (
            f"| Forgetting | forgotten abandoned / retained reinforced | "
            f"{forget['forgotten_abandoned']}/{forget['abandoned_landmarks']} ; "
            f"{forget['retained_reinforced']}/{forget['expected_reinforced']} |"
        ),
        (
            f"| Jitter | boundary-flip rate (near-boundary landmarks) | "
            f"{jitter['boundary_flip_rate']:.4f} "
            f"({jitter['boundary_flip_obs']}/{jitter['landmark_eval_obs']}, "
            f"{jitter['landmarks_near_boundary']}/{jitter['landmarks_total']} near edge) |"
        ),
        (
            f"| Jitter | jitter persistent FPs / promoted anchors | "
            f"{jitter['jitter_persistent_fp_count']} / {jitter['jitter_promoted_anchors']} |"
        ),
    ]

    if held_agg:
        lines.extend(
            [
                "",
                "### Held-out seed aggregate (min / mean / max)",
                "",
                "| Metric | Min | Mean | Max |",
                "|:--|--:|--:|--:|",
            ]
        )
        for key in (
            "compression_ratio_total",
            "compression_ratio_peak",
            "transient_suppression_rate",
            "transient_promoted_count",
            "persistent_move_recall",
            "mean_detection_latency_ms",
            "forgotten_abandoned",
            "boundary_flip_rate",
            "jitter_persistent_fp_count",
            "jitter_promoted_anchors",
            "excess_promoted_anchors",
        ):
            if key in held_agg:
                s = held_agg[key]
                lines.append(f"| {key} | {s['min']} | {s['mean']} | {s['max']} |")

    neighbor = result.get("neighbor_matching")
    if neighbor is not None:
        nt = neighbor["train_seed"]
        nh = neighbor.get("held_out_seeds", {}).get("aggregate", {})
        lines.extend(
            [
                "",
                "### Strict cell vs `match_neighbor_cells=True` (1-ring 27-cell check)",
                "",
                (
                    "| Metric | Strict (seed) | Neighbor (seed) "
                    "| Strict (held-out mean) | Neighbor (held-out mean) |"
                ),
                "|:--|--:|--:|--:|--:|",
                (
                    f"| total_promoted | {storage['total_promoted']} | "
                    f"{nt['storage']['total_promoted']} | - | - |"
                ),
                (
                    f"| excess_promoted_anchors | {jitter['excess_promoted_anchors']} | "
                    f"{nt['jitter_diagnostics']['excess_promoted_anchors']} | "
                    f"{held_agg.get('excess_promoted_anchors', {}).get('mean', '-')} | "
                    f"{nh.get('excess_promoted_anchors', {}).get('mean', '-')} |"
                ),
                (
                    f"| compression_ratio_total | {storage['compression_ratio_total']:.2f}x | "
                    f"{nt['storage']['compression_ratio_total']:.2f}x | "
                    f"{held_agg.get('compression_ratio_total', {}).get('mean', '-')} | "
                    f"{nh.get('compression_ratio_total', {}).get('mean', '-')} |"
                ),
                (
                    f"| compression_ratio_peak | {storage['compression_ratio_peak']:.2f}x | "
                    f"{nt['storage']['compression_ratio_peak']:.2f}x | "
                    f"{held_agg.get('compression_ratio_peak', {}).get('mean', '-')} | "
                    f"{nh.get('compression_ratio_peak', {}).get('mean', '-')} |"
                ),
                (
                    f"| byte_compression_ratio | {storage['byte_compression_ratio']:.2f}x | "
                    f"{nt['storage']['byte_compression_ratio']:.2f}x | "
                    f"{held_agg.get('byte_compression_ratio', {}).get('mean', '-')} | "
                    f"{nh.get('byte_compression_ratio', {}).get('mean', '-')} |"
                ),
                (
                    f"| transient_suppression_rate | {novelty['transient_suppression_rate']:.4f} | "
                    f"{nt['novelty']['transient_suppression_rate']:.4f} | "
                    f"{held_agg.get('transient_suppression_rate', {}).get('mean', '-')} | "
                    f"{nh.get('transient_suppression_rate', {}).get('mean', '-')} |"
                ),
                (
                    "| anchor_persistent_static_fp_count | "
                    f"{novelty['anchor_persistent_static_fp_count']} | "
                    f"{nt['novelty']['anchor_persistent_static_fp_count']} | - | - |"
                ),
                (
                    f"| persistent_move_recall | {recall['recall']:.4f} | "
                    f"{nt['persistent_move_recall']['recall']:.4f} | "
                    f"{held_agg.get('persistent_move_recall', {}).get('mean', '-')} | "
                    f"{nh.get('persistent_move_recall', {}).get('mean', '-')} |"
                ),
                (
                    f"| mean_detection_latency_ms | {recall['mean_detection_latency_ms']:.1f} | "
                    f"{nt['persistent_move_recall']['mean_detection_latency_ms']:.1f} | "
                    f"{held_agg.get('mean_detection_latency_ms', {}).get('mean', '-')} | "
                    f"{nh.get('mean_detection_latency_ms', {}).get('mean', '-')} |"
                ),
                (
                    f"| max_detection_latency_ms | {recall['max_detection_latency_ms']} | "
                    f"{nt['persistent_move_recall']['max_detection_latency_ms']} | "
                    f"{held_agg.get('max_detection_latency_ms', {}).get('mean', '-')} | "
                    f"{nh.get('max_detection_latency_ms', {}).get('mean', '-')} |"
                ),
            ]
        )

    lines.extend(
        [
            "",
            (
                f"**Headline:** {storage['compression_ratio_total']:.2f}x total compression "
                f"({storage['compression_ratio_peak']:.2f}x peak), "
                f"{novelty['transient_suppression_rate'] * 100:.2f}% transient FP suppression "
                f"with {novelty['transient_promoted_count']} transient promotions, "
                f"{recall['recall'] * 100:.1f}% persistent move recall."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _default_output_path() -> Path:
    return Path(__file__).resolve().parent / "results" / "memory_consolidation_latest.json"


def _parse_held_out_seeds(values: list[str] | None) -> tuple[int, ...]:
    if not values:
        return DEFAULT_HELD_OUT_SEEDS
    parsed: list[int] = []
    for item in values:
        for part in item.split(","):
            stripped = part.strip()
            if stripped:
                parsed.append(int(stripped))
    return tuple(parsed) if parsed else DEFAULT_HELD_OUT_SEEDS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the deterministic noisy-room memory consolidation benchmark"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--held-out-seeds",
        nargs="*",
        default=None,
        help="Held-out seeds (space- or comma-separated). Default: 101 202 303",
    )
    parser.add_argument("--vector-dim", type=int, default=DEFAULT_VECTOR_DIM)
    parser.add_argument("--tuning-json", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=_default_output_path())
    parser.add_argument("--no-write", action="store_true", help="Do not write JSON results")
    args = parser.parse_args()

    held_out = _parse_held_out_seeds(args.held_out_seeds)
    output_path = None if args.no_write else args.output
    tuning_info = None
    if args.tuning_json is not None:
        tuning_info = json.loads(args.tuning_json.read_text(encoding="utf-8"))
        raw_tsv = tuning_info.get("results_tsv_path")
        if isinstance(raw_tsv, str) and Path(raw_tsv).is_absolute():
            marker = "scratch/"
            idx = raw_tsv.find(marker)
            tuning_info["results_tsv_path"] = raw_tsv[idx:] if idx >= 0 else Path(raw_tsv).name
    result = run_benchmark(
        seed=args.seed,
        held_out_seeds=held_out,
        vector_dim=args.vector_dim,
        tuning_info=tuning_info,
        output_path=output_path,
    )
    print(format_markdown(result))
    if output_path is not None:
        print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
