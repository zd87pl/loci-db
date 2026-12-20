#!/usr/bin/env python3
"""Online two-tier spatial anchor memory demo — zero external dependencies.

Walks through the full :class:`loci.temporal.anchors.AnchorMemory` lifecycle
using a fixed random seed and injected logical timestamps (no wall clock,
no Docker, no Qdrant):

1. Warm-up static room landmarks into Tier 2 spatial anchors.
2. Observe a brief person walk-through (buffered, never promoted, zero exit
   afterimage when the background landmark returns).
3. Observe a real persistent object move (fires ``is_persistent_novel=True``
   on confirmation before promotion, then settles low once promoted).
4. Fast-forward logical time so an abandoned landmark decays and is forgotten
   while a heavily reinforced landmark survives via Ebbinghaus stability growth.
5. Print final stats and compression summary.

Run:
    uv run python examples/memory_consolidation.py
"""

from __future__ import annotations

import math
import random

from loci import AnchorMemory, AnchorPolicy, WorldState

SEED = 42
VECTOR_DIM = 32
SCENE_ID = "studio_room"
BASE_MS = 1_700_000_000_000
STEP_MS = 500  # 2 Hz


def _normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return values
    return [v / norm for v in values]


def _random_unit_vector(rng: random.Random, dim: int = VECTOR_DIM) -> list[float]:
    return _normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])


def _noisy_vector(
    rng: random.Random,
    base: list[float],
    sigma: float = 0.04,
) -> list[float]:
    return _normalize([v + rng.gauss(0.0, sigma) for v in base])


def _make_state(
    *,
    pos: tuple[float, float, float],
    timestamp_ms: int,
    vector: list[float],
    label: str,
) -> WorldState:
    return WorldState(
        x=pos[0],
        y=pos[1],
        z=pos[2],
        timestamp_ms=timestamp_ms,
        vector=vector,
        scene_id=SCENE_ID,
        scale_level="patch",
        confidence=1.0,
        metadata={"label": label},
    )


def main() -> None:
    rng = random.Random(SEED)

    # Short half-life so decay and Ebbinghaus retention are visible in minutes.
    policy = AnchorPolicy(
        ring_capacity=64,
        ring_window_ms=10_000,
        min_hits=3,
        min_persist_ms=2_000,
        spatial_order=4,
        merge_similarity=0.85,
        novelty_threshold=0.35,
        base_half_life_ms=60_000.0,
        stability_growth=0.5,
        max_half_life_ms=600_000.0,
        reinforce_boost=0.35,
        forget_threshold=0.1,
        auto_consolidate=True,
    )
    memory = AnchorMemory(policy)

    # Place 4 static landmarks cleanly near interior cell centers (1/15 spacing).
    landmarks = [
        ("desk", (2 / 15, 3 / 15, 2 / 15), _random_unit_vector(rng)),
        ("table", (6 / 15, 3 / 15, 2 / 15), _random_unit_vector(rng)),
        ("shelf", (10 / 15, 7 / 15, 4 / 15), _random_unit_vector(rng)),
        ("plant", (12 / 15, 11 / 15, 2 / 15), _random_unit_vector(rng)),
    ]

    # 1. Warm-up: observe every landmark at 2 Hz for 10 seconds (80 observations).
    t_ms = BASE_MS
    for _tick in range(20):
        for label, pos, vec in landmarks:
            memory.observe(
                _make_state(
                    pos=pos,
                    timestamp_ms=t_ms,
                    vector=_noisy_vector(rng, vec),
                    label=label,
                )
            )
        t_ms += STEP_MS

    # Give the "desk" landmark extra reinforcement to highlight Ebbinghaus stability.
    desk_label, desk_pos, desk_vec = landmarks[0]
    for _ in range(40):
        memory.observe(
            _make_state(
                pos=desk_pos,
                timestamp_ms=t_ms,
                vector=_noisy_vector(rng, desk_vec),
                label=desk_label,
            )
        )
        t_ms += STEP_MS

    warmup_stats = memory.stats()
    print("1. Warm-up complete")
    print(
        f"   observations={warmup_stats.observations_seen}, "
        f"active_anchors={warmup_stats.active_anchors}, "
        f"buffer={warmup_stats.buffer_size}"
    )

    # 2. Transient person walk-through in front of the desk (3 frames, 1.0 s < 2.0 s).
    person_vec = _random_unit_vector(rng)
    print("\n2. Transient person walk-through (1.0 s dwell < min_persist_ms=2.0 s)")
    for step in range(3):
        res = memory.observe(
            _make_state(
                pos=desk_pos,
                timestamp_ms=t_ms,
                vector=_noisy_vector(rng, person_vec, sigma=0.02),
                label="person_passing",
            )
        )
        print(
            f"   frame {step + 1}: action={res.action:<10} "
            f"is_novel={str(res.novelty.is_novel):<5} "
            f"is_persistent_novel={str(res.novelty.is_persistent_novel):<5} "
            f"score={res.novelty.score:.3f}"
        )
        t_ms += STEP_MS

    # Immediately re-observe the desk background to check for exit afterimage.
    exit_res = memory.observe(
        _make_state(
            pos=desk_pos,
            timestamp_ms=t_ms,
            vector=_noisy_vector(rng, desk_vec),
            label=desk_label,
        )
    )
    print(
        f"   exit bg: action={exit_res.action:<10} "
        f"is_novel={str(exit_res.novelty.is_novel):<5} "
        f"is_persistent_novel={str(exit_res.novelty.is_persistent_novel):<5} "
        f"score={exit_res.novelty.score:.3f} "
        f"(active_anchors={exit_res.active_anchors})"
    )
    t_ms += STEP_MS

    # 3. Real persistent object move: a new coffee box replaces the table view.
    _, table_pos, _ = landmarks[1]
    new_object_vec = _random_unit_vector(rng)
    print("\n3. Real persistent object move on table (2 Hz for 4.0 s)")
    for step in range(8):
        res = memory.observe(
            _make_state(
                pos=table_pos,
                timestamp_ms=t_ms,
                vector=_noisy_vector(rng, new_object_vec, sigma=0.03),
                label="moved_box",
            )
        )
        print(
            f"   frame {step + 1}: action={res.action:<10} "
            f"is_novel={str(res.novelty.is_novel):<5} "
            f"is_persistent_novel={str(res.novelty.is_persistent_novel):<5} "
            f"persistent_score={res.novelty.persistent_score:.3f}"
        )
        t_ms += STEP_MS

    # 4. Ebbinghaus decay: stop observing "plant" (abandoned) and fast-forward time.
    # Keep checking "desk" (heavily reinforced) once while letting "plant" decay.
    print("\n4. Fast-forward Ebbinghaus decay (abandon 'plant', reinforce 'desk')")
    for minute in (3, 6, 9):
        t_jump = t_ms + minute * 60_000
        # Consolidate at the new logical time before reinforcing so forgetting is visible inline.
        report = memory.consolidate(now_ms=t_jump)
        # Keep the desk reinforced at each checkpoint; leave plant/shelf/table alone.
        memory.observe(
            _make_state(
                pos=desk_pos,
                timestamp_ms=t_jump,
                vector=_noisy_vector(rng, desk_vec),
                label=desk_label,
            )
        )
        print(
            f"   +{minute} min: active={report.active_anchors}, "
            f"forgotten_this_step={report.forgotten}, evicted={report.evicted}"
        )

    final_now_ms = t_ms + 9 * 60_000
    print("\n5. Surviving anchors after decay")
    for anchor in memory.anchors(now_ms=final_now_ms):
        label = anchor.metadata.get("label", "unknown")
        print(
            f"   {anchor.anchor_id} label={label:<10} hits={anchor.hit_count:<3} "
            f"strength={anchor.strength:.3f} half_life={anchor.effective_half_life_ms / 1000:.1f}s"
        )

    stats = memory.stats(now_ms=final_now_ms)
    print("\nFinal stats")
    print(f"   observations_seen    = {stats.observations_seen}")
    print(f"   active_anchors       = {stats.active_anchors}")
    print(f"   buffer_size          = {stats.buffer_size}/{stats.buffer_capacity}")
    print(f"   total_hits_compacted = {stats.total_hits_compacted}")
    print(f"   total_promoted       = {stats.total_promoted}")
    print(f"   total_reinforced     = {stats.total_reinforced}")
    print(f"   total_forgotten      = {stats.total_forgotten}")
    print(f"   total_evicted        = {stats.total_evicted}")
    print(f"   compression_ratio    = {stats.compression_ratio:.2f}x")
    print(f"   mean_strength        = {stats.mean_strength:.3f}")


if __name__ == "__main__":
    main()
