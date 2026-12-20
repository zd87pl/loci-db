"""Unit and integration tests for online two-tier spatial anchor memory."""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any

import numpy as np
import pytest

import loci
import loci.temporal as loci_temporal
from loci import AnchorMemory, AnchorPolicy, LocalLociClient, WorldState
from loci.temporal import (
    AnchorStats,
    ConsolidationPolicy,
    ConsolidationReport,
    NoveltyResult,
    ObservationResult,
    SpatialAnchor,
)
from loci.temporal import anchors as anchors_mod
from loci.temporal.decay import decay_score, lambda_from_half_life


def _state(
    *,
    x: float = 0.25,
    y: float = 0.25,
    z: float = 0.25,
    t: int = 0,
    vec: list[float] | None = None,
    scene_id: str = "room-1",
    confidence: float = 1.0,
    scale_level: str = "patch",
    metadata: dict[str, Any] | None = None,
) -> WorldState:
    return WorldState(
        x=x,
        y=y,
        z=z,
        timestamp_ms=t,
        vector=[1.0, 0.0, 0.0, 0.0] if vec is None else list(vec),
        scene_id=scene_id,
        confidence=confidence,
        scale_level=scale_level,
        metadata={} if metadata is None else copy.deepcopy(metadata),
    )


def _promote_basic(
    mem: AnchorMemory,
    *,
    x: float = 0.25,
    y: float = 0.25,
    z: float = 0.25,
    vec: list[float] | None = None,
    start_ms: int = 0,
    step_ms: int = 1000,
    hits: int = 3,
    scene_id: str = "room-1",
    metadata: dict[str, Any] | None = None,
) -> list[ObservationResult]:
    results: list[ObservationResult] = []
    for i in range(hits):
        results.append(
            mem.observe(
                _state(
                    x=x,
                    y=y,
                    z=z,
                    t=start_ms + i * step_ms,
                    vec=vec,
                    scene_id=scene_id,
                    metadata=metadata,
                )
            )
        )
    return results


# ----------------------------------------------------------------------
# Public exports & AnchorPolicy validation
# ----------------------------------------------------------------------


def test_public_exports() -> None:
    assert loci.AnchorMemory is AnchorMemory
    assert loci.AnchorPolicy is AnchorPolicy
    assert "AnchorMemory" in loci.__all__
    assert "AnchorPolicy" in loci.__all__

    expected_temporal = {
        "AnchorMemory": AnchorMemory,
        "AnchorPolicy": AnchorPolicy,
        "AnchorStats": AnchorStats,
        "ConsolidationReport": ConsolidationReport,
        "NoveltyResult": NoveltyResult,
        "ObservationResult": ObservationResult,
        "SpatialAnchor": SpatialAnchor,
    }
    for name, symbol in expected_temporal.items():
        assert getattr(loci_temporal, name) is symbol
        assert name in loci_temporal.__all__


def test_anchor_policy_is_frozen_with_valid_boundary_defaults() -> None:
    policy = AnchorPolicy()
    assert policy.auto_consolidate is True
    assert policy.weight_novelty_by_strength is False
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.min_hits = 5  # type: ignore[misc]

    # Boundary values that must succeed.
    edge = AnchorPolicy(
        ring_capacity=1,
        ring_window_ms=0,
        min_hits=1,
        min_persist_ms=0,
        spatial_order=1,
        merge_similarity=1.0,
        novelty_threshold=0.0,
        base_half_life_ms=1.0,
        stability_growth=0.0,
        max_half_life_ms=1.0,
        reinforce_boost=0.0,
        forget_threshold=0.0,
        max_anchors=1,
        max_anchors_per_cell=1,
    )
    assert edge.spatial_order == 1

    upper = AnchorPolicy(
        spatial_order=21,
        novelty_threshold=1.0,
        reinforce_boost=1.0,
    )
    assert upper.spatial_order == 21


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ring_capacity": 0},
        {"ring_capacity": -1},
        {"ring_capacity": True},
        {"ring_capacity": False},
        {"ring_window_ms": -1},
        {"ring_window_ms": True},
        {"min_hits": 0},
        {"min_hits": -2},
        {"min_hits": True},
        {"min_persist_ms": -1},
        {"min_persist_ms": False},
        {"spatial_order": 0},
        {"spatial_order": 22},
        {"spatial_order": -1},
        {"spatial_order": True},
        {"merge_similarity": 0.0},
        {"merge_similarity": -0.5},
        {"merge_similarity": 1.01},
        {"merge_similarity": math.nan},
        {"merge_similarity": math.inf},
        {"merge_similarity": -math.inf},
        {"novelty_threshold": -0.01},
        {"novelty_threshold": 1.01},
        {"novelty_threshold": math.nan},
        {"novelty_threshold": math.inf},
        {"base_half_life_ms": 0.0},
        {"base_half_life_ms": -100.0},
        {"base_half_life_ms": math.nan},
        {"base_half_life_ms": math.inf},
        {"stability_growth": -0.01},
        {"stability_growth": math.nan},
        {"stability_growth": math.inf},
        {"base_half_life_ms": 10_000.0, "max_half_life_ms": 9_999.0},
        {"max_half_life_ms": math.nan},
        {"max_half_life_ms": math.inf},
        {"reinforce_boost": -0.01},
        {"reinforce_boost": 1.01},
        {"reinforce_boost": math.nan},
        {"reinforce_boost": math.inf},
        {"forget_threshold": -0.01},
        {"forget_threshold": 1.0},
        {"forget_threshold": 1.5},
        {"forget_threshold": math.nan},
        {"forget_threshold": math.inf},
        {"max_anchors": 0},
        {"max_anchors": -3},
        {"max_anchors": True},
        {"max_anchors_per_cell": 0},
        {"max_anchors_per_cell": -1},
        {"max_anchors_per_cell": False},
        {"match_neighbor_cells": 1},
        {"match_neighbor_cells": 0},
        {"match_neighbor_cells": "true"},
        {"match_neighbor_cells": None},
    ],
)
def test_anchor_policy_rejects_invalid_bounds(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        AnchorPolicy(**kwargs)


# ----------------------------------------------------------------------
# Ring buffer bounds & bypass
# ----------------------------------------------------------------------


def test_ring_capacity_fifo_eviction_counts_accurately() -> None:
    policy = AnchorPolicy(
        ring_capacity=2,
        ring_window_ms=60_000,
        min_hits=2,
        min_persist_ms=1_000,
    )
    mem = AnchorMemory(policy)

    r1 = mem.observe(_state(t=0, vec=[1.0, 0.0, 0.0, 0.0]))
    r2 = mem.observe(_state(t=100, vec=[0.0, 1.0, 0.0, 0.0]))
    assert r1.action == "buffered" and r1.evicted == 0 and r1.buffer_size == 1
    assert r2.action == "buffered" and r2.evicted == 0 and r2.buffer_size == 2

    # Third distinct observation evicts r1 (FIFO).
    r3 = mem.observe(_state(t=200, vec=[0.0, 0.0, 1.0, 0.0]))
    assert r3.action == "buffered"
    assert r3.evicted == 1
    assert r3.buffer_size == 2
    assert mem.stats().total_evicted == 1

    # Confirming r1 does NOT promote because r1 was evicted; it evicts r2 instead.
    r4 = mem.observe(_state(t=2_000, vec=[1.0, 0.0, 0.0, 0.0]))
    assert r4.action == "buffered"
    assert r4.evicted == 1
    assert r4.buffer_size == 2
    assert mem.stats().total_evicted == 2

    # r3 is still in the buffer, so a second hit promotes r3.
    r5 = mem.observe(_state(t=2_500, vec=[0.0, 0.0, 1.0, 0.0]))
    assert r5.action == "promoted"
    assert r5.evicted == 0
    assert r5.buffer_size == 1
    assert mem.stats().total_evicted == 2


def test_ring_window_age_expiry_and_zero_disables_expiry() -> None:
    policy = AnchorPolicy(
        ring_capacity=16,
        ring_window_ms=5_000,
        min_hits=2,
        min_persist_ms=1_000,
    )
    mem = AnchorMemory(policy)

    mem.observe(_state(t=0, vec=[1.0, 0.0, 0.0, 0.0]))
    # Advance to t=6_000: t=0 entry is older than ring_window_ms=5_000 and expires.
    r = mem.observe(_state(t=6_000, vec=[1.0, 0.0, 0.0, 0.0]))
    assert r.action == "buffered"
    assert r.evicted == 1
    assert r.buffer_size == 1
    assert mem.stats().total_evicted == 1

    # Explicit consolidate(now_ms=...) also expires the remaining entry.
    report = mem.consolidate(now_ms=20_000)
    assert report.evicted == 1
    assert report.buffer_size == 0
    assert mem.stats().total_evicted == 2

    # ring_window_ms=0 disables age expiry entirely.
    no_expiry = AnchorMemory(
        AnchorPolicy(ring_capacity=8, ring_window_ms=0, min_hits=2, min_persist_ms=1_000)
    )
    no_expiry.observe(_state(t=0, vec=[1.0, 0.0, 0.0, 0.0]))
    promoted = no_expiry.observe(_state(t=1_000_000, vec=[1.0, 0.0, 0.0, 0.0]))
    assert promoted.action == "promoted"
    assert promoted.evicted == 0


def test_stale_on_arrival_unmatched_observation_evicted_without_slot() -> None:
    policy = AnchorPolicy(
        ring_capacity=1,
        ring_window_ms=5_000,
        min_hits=2,
        min_persist_ms=1_000,
    )
    mem = AnchorMemory(policy)

    mem.observe(_state(t=10_000, vec=[0.0, 1.0, 0.0, 0.0]))
    stale = mem.observe(_state(t=4_999, vec=[1.0, 0.0, 0.0, 0.0]))
    assert stale.action == "evicted"
    assert stale.anchor_id is None
    assert stale.evicted == 1
    assert stale.buffer_size == 1
    assert mem.stats().total_evicted == 1

    # Existing buffer entry at t=10_000 was NOT displaced by the stale arrival.
    confirm = mem.observe(_state(t=11_500, vec=[0.0, 1.0, 0.0, 0.0]))
    assert confirm.action == "promoted"
    assert confirm.buffer_size == 0
    assert mem.stats().total_evicted == 1


def test_direct_reinforcement_bypasses_ring_buffer() -> None:
    policy = AnchorPolicy(
        ring_capacity=1,
        ring_window_ms=30_000,
        min_hits=2,
        min_persist_ms=1_000,
    )
    mem = AnchorMemory(policy)

    _promote_basic(mem, vec=[1.0, 0.0, 0.0, 0.0], start_ms=0, step_ms=1_000, hits=2)
    assert mem.stats().active_anchors == 1
    assert mem.stats().buffer_size == 0

    # Place a pending candidate in the single ring slot.
    pending = mem.observe(_state(t=2_000, vec=[0.0, 1.0, 0.0, 0.0]))
    assert pending.action == "buffered"
    assert pending.buffer_size == 1

    # Flood static background chatter matching the live anchor.
    for i in range(25):
        res = mem.observe(_state(t=2_100 + i * 50, vec=[1.0, 0.0, 0.0, 0.0]))
        assert res.action == "reinforced"
        assert res.buffer_size == 1
        assert res.evicted == 0

    # Pending candidate survived intact and promotes without needing a second slot.
    promoted = mem.observe(_state(t=3_500, vec=[0.0, 1.0, 0.0, 0.0]))
    assert promoted.action == "promoted"
    assert promoted.active_anchors == 2
    assert promoted.buffer_size == 0
    assert promoted.evicted == 0
    assert mem.stats().total_evicted == 0


# ----------------------------------------------------------------------
# Persistence-gated promotion
# ----------------------------------------------------------------------


def test_persistence_gating_rejects_glitches_bursts_and_sparse_pairs() -> None:
    policy = AnchorPolicy(min_hits=3, min_persist_ms=2_000, ring_window_ms=30_000)
    mem = AnchorMemory(policy)

    # Single-frame glitch never promotes.
    r_single = mem.observe(_state(x=0.1, y=0.1, z=0.1, t=0, vec=[1.0, 0.0, 0.0, 0.0]))
    assert r_single.action == "buffered"
    assert mem.consolidate(now_ms=10_000).promoted == 0
    assert mem.stats().active_anchors == 0

    # Fast burst: hits=4 >= min_hits(3), dwell=600 < min_persist_ms(2000).
    for i in range(4):
        res = mem.observe(_state(x=0.5, y=0.5, z=0.5, t=10_000 + i * 200, vec=[0.0, 1.0, 0.0, 0.0]))
        assert res.action == "buffered"
    assert mem.consolidate(now_ms=11_000).promoted == 0
    assert mem.stats().active_anchors == 0

    # Slow sparse pair: hits=2 < min_hits(3), dwell=5000 >= min_persist_ms(2000).
    assert (
        mem.observe(_state(x=0.9, y=0.9, z=0.9, t=20_000, vec=[0.0, 0.0, 1.0, 0.0])).action
        == "buffered"
    )
    assert (
        mem.observe(_state(x=0.9, y=0.9, z=0.9, t=25_000, vec=[0.0, 0.0, 1.0, 0.0])).action
        == "buffered"
    )
    assert mem.consolidate(now_ms=26_000).promoted == 0
    assert mem.stats().active_anchors == 0

    # Persistent object: hits=3, dwell=2000 -> promotes.
    res_list = _promote_basic(
        mem, x=0.3, y=0.7, z=0.2, vec=[0.0, 0.0, 0.0, 1.0], start_ms=30_000, step_ms=1_000, hits=3
    )
    assert [r.action for r in res_list] == ["buffered", "buffered", "promoted"]
    assert res_list[-1].anchor_id is not None
    assert mem.stats().active_anchors == 1


def test_min_persist_zero_and_min_hits_one_edge_modes() -> None:
    hits_only = AnchorMemory(AnchorPolicy(min_hits=3, min_persist_ms=0))
    outcomes = [hits_only.observe(_state(t=1000)) for _ in range(3)]
    assert [o.action for o in outcomes] == ["buffered", "buffered", "promoted"]

    single_hit = AnchorMemory(AnchorPolicy(min_hits=1, min_persist_ms=0))
    first = single_hit.observe(_state(t=500))
    assert first.action == "promoted"
    assert first.anchor_id is not None
    assert first.active_anchors == 1
    assert first.buffer_size == 0

    # min_hits=1 with min_persist_ms > 0 still waits for dwell time to be reached.
    single_hit_dwell = AnchorMemory(AnchorPolicy(min_hits=1, min_persist_ms=1_000))
    assert single_hit_dwell.observe(_state(t=0)).action == "buffered"
    assert single_hit_dwell.observe(_state(t=1_000)).action == "promoted"


def test_auto_consolidate_false_defers_promotion_until_consolidate() -> None:
    mem = AnchorMemory(
        AnchorPolicy(
            min_hits=3,
            min_persist_ms=2_000,
            ring_window_ms=30_000,
            auto_consolidate=False,
        )
    )
    for i in range(4):
        res = mem.observe(_state(t=i * 1_000))
        assert res.action == "buffered"
        assert res.active_anchors == 0
        assert res.buffer_size == i + 1

    assert mem.anchors() == []
    report = mem.consolidate(now_ms=4_000)
    assert isinstance(report, ConsolidationReport)
    assert report.now_ms == 4_000
    assert report.promoted == 1
    assert report.merged == 0
    assert report.forgotten == 0
    assert report.evicted == 0
    assert report.active_anchors == 1
    assert report.buffer_size == 0

    anchors = mem.anchors(now_ms=4_000)
    assert len(anchors) == 1
    assert anchors[0].hit_count == 4
    assert anchors[0].first_seen_ms == 0
    assert anchors[0].last_seen_ms == 3_000


# ----------------------------------------------------------------------
# Compaction & duplicate merging
# ----------------------------------------------------------------------


def test_compaction_100_identical_observations_to_single_anchor() -> None:
    mem = AnchorMemory(AnchorPolicy(min_hits=3, min_persist_ms=2_000))
    vec = [0.6, 0.8, 0.0, 0.0]
    actions: list[str] = []
    for i in range(100):
        res = mem.observe(_state(x=0.2, y=0.3, z=0.4, t=i * 1_000, vec=vec))
        actions.append(res.action)

    assert actions[:2] == ["buffered", "buffered"]
    assert actions[2] == "promoted"
    assert actions[3:] == ["reinforced"] * 97

    anchors = mem.anchors()
    assert len(anchors) == 1
    a = anchors[0]
    assert a.hit_count == 100
    assert a.first_seen_ms == 0
    assert a.last_seen_ms == 99_000
    assert math.isclose(a.x, 0.2, abs_tol=1e-12)
    assert math.isclose(a.y, 0.3, abs_tol=1e-12)
    assert math.isclose(a.z, 0.4, abs_tol=1e-12)
    assert np.allclose(a.vector, vec, atol=1e-12)

    stats = mem.stats()
    assert stats.observations_seen == 100
    assert stats.active_anchors == 1
    assert stats.buffer_size == 0
    assert stats.total_promoted == 1
    assert stats.total_reinforced == 97
    assert stats.total_hits_compacted == 99
    assert math.isclose(stats.compression_ratio, 100.0, rel_tol=1e-12)


def test_compact_merges_drifted_duplicates_and_does_not_promote_buffer() -> None:
    mem = AnchorMemory(
        AnchorPolicy(
            min_hits=2,
            min_persist_ms=1_000,
            merge_similarity=0.90,
            ring_window_ms=60_000,
            auto_consolidate=True,
        )
    )
    # Create two distinct anchors in the same cell (~60 deg apart, cosine=0.5 < 0.90).
    a_vec = [1.0, 0.0, 0.0, 0.0]
    b_vec = [0.5, math.sqrt(3.0) / 2.0, 0.0, 0.0]
    _promote_basic(mem, vec=a_vec, start_ms=0, step_ms=1_000, hits=2)
    _promote_basic(mem, vec=b_vec, start_ms=2_000, step_ms=1_000, hits=2)
    assert len(mem.anchors()) == 2

    # Drift both centroids toward the midpoint [cos(30), sin(30), 0, 0] while
    # each step stays >= merge_similarity (cos(15) ~ 0.966 >= 0.90) with its
    # own anchor and < 0.90 with the other anchor until after reinforcement.
    theta_a = math.radians(20.0)
    theta_b = math.radians(40.0)
    drift_a = [math.cos(theta_a), math.sin(theta_a), 0.0, 0.0]
    drift_b = [math.cos(theta_b), math.sin(theta_b), 0.0, 0.0]
    drift_steps = 15
    for k in range(drift_steps):
        ra = mem.observe(_state(t=4_000 + k * 200, vec=drift_a))
        rb = mem.observe(_state(t=4_100 + k * 200, vec=drift_b))
        assert ra.action == "reinforced"
        assert rb.action == "reinforced"

    before_anchors = mem.anchors()
    assert len(before_anchors) == 2
    cos_ab = float(
        np.dot(before_anchors[0].vector, before_anchors[1].vector)
        / (np.linalg.norm(before_anchors[0].vector) * np.linalg.norm(before_anchors[1].vector))
    )
    assert cos_ab >= 0.90
    total_hits_before = sum(a.hit_count for a in before_anchors)

    # Also add a buffered entry in another cell that would be eligible if promoted.
    mem_no_auto = AnchorMemory(
        AnchorPolicy(
            min_hits=2,
            min_persist_ms=1_000,
            merge_similarity=0.90,
            ring_window_ms=60_000,
            auto_consolidate=False,
        )
    )
    _promote_basic(mem_no_auto, vec=a_vec, start_ms=0, step_ms=1_000, hits=2)
    _promote_basic(mem_no_auto, vec=b_vec, start_ms=2_000, step_ms=1_000, hits=2)
    assert mem_no_auto.consolidate(now_ms=4_000).promoted == 2
    for k in range(drift_steps):
        assert mem_no_auto.observe(_state(t=4_200 + k * 200, vec=drift_a)).action == "reinforced"
        assert mem_no_auto.observe(_state(t=4_300 + k * 200, vec=drift_b)).action == "reinforced"

    # Buffer an eligible candidate in a second cell before compact().
    mem_no_auto.observe(_state(x=0.9, y=0.9, z=0.9, t=10_000, vec=[0.0, 0.0, 1.0, 0.0]))
    mem_no_auto.observe(_state(x=0.9, y=0.9, z=0.9, t=12_000, vec=[0.0, 0.0, 1.0, 0.0]))
    assert mem_no_auto.stats().buffer_size == 2

    compact_report = mem_no_auto.compact(now_ms=12_000)
    assert compact_report.promoted == 0
    assert compact_report.evicted == 0
    assert compact_report.merged == 1
    assert compact_report.active_anchors == 1
    assert compact_report.buffer_size == 2

    merged_anchors = mem_no_auto.anchors(now_ms=12_000)
    assert len(merged_anchors) == 1
    assert merged_anchors[0].hit_count == total_hits_before
    assert merged_anchors[0].first_seen_ms == 0
    assert merged_anchors[0].last_seen_ms == 4_300 + (drift_steps - 1) * 200
    stats = mem_no_auto.stats(now_ms=12_000)
    assert stats.total_merged == 1
    assert stats.total_hits_compacted == total_hits_before - 1

    # Also compact the auto_consolidate=True instance and confirm consistency.
    report = mem.compact(now_ms=10_000)
    assert report.merged == 1
    assert report.active_anchors == 1
    assert mem.stats(now_ms=10_000).total_hits_compacted == total_hits_before - 1


# ----------------------------------------------------------------------
# Ebbinghaus / exponential decay, forgetting & caps
# ----------------------------------------------------------------------


def test_constant_exponential_decay_when_stability_growth_is_zero() -> None:
    half_life = 10_000.0
    mem = AnchorMemory(
        AnchorPolicy(
            min_hits=2,
            min_persist_ms=1_000,
            base_half_life_ms=half_life,
            max_half_life_ms=100_000.0,
            stability_growth=0.0,
            forget_threshold=0.05,
        )
    )
    _promote_basic(mem, start_ms=0, step_ms=1_000, hits=20)
    last_seen = 19_000
    lam = lambda_from_half_life(half_life)

    for age_ms in (0, 2_500, 10_000, 20_000, 35_000):
        a = mem.anchors(now_ms=last_seen + age_ms)[0]
        expected = decay_score(1.0, float(age_ms), lam)
        assert math.isclose(a.effective_half_life_ms, half_life, rel_tol=1e-12)
        assert math.isclose(a.strength, expected, abs_tol=1e-9)


def test_ebbinghaus_stability_growth_and_max_half_life_cap() -> None:
    base_hl = 10_000.0
    max_hl = 30_000.0
    alpha = 0.5
    mem = AnchorMemory(
        AnchorPolicy(
            min_hits=3,
            min_persist_ms=200,
            base_half_life_ms=base_hl,
            max_half_life_ms=max_hl,
            stability_growth=alpha,
            forget_threshold=0.01,
        )
    )
    # End all three streams at t=500_000 so all three anchors share identical
    # age and initial strength=1.0 (most-hit first so clock starts at 500_000).
    for x, hits in ((0.9, 500), (0.5, 50), (0.1, 3)):
        _promote_basic(
            mem,
            x=x,
            y=x,
            z=x,
            start_ms=500_000 - (hits - 1) * 100,
            step_ms=100,
            hits=hits,
        )

    # Query after 40s.
    by_x = {round(a.x, 1): a for a in mem.anchors(now_ms=540_000)}
    weak, strong, capped = by_x[0.1], by_x[0.5], by_x[0.9]
    assert (weak.hit_count, strong.hit_count, capped.hit_count) == (3, 50, 500)

    assert strong.strength > weak.strength
    assert capped.strength > strong.strength
    expected_weak_hl = base_hl * (1.0 + alpha * math.log1p(weak.hit_count - 1))
    expected_strong_hl = base_hl * (1.0 + alpha * math.log1p(strong.hit_count - 1))
    assert math.isclose(weak.effective_half_life_ms, expected_weak_hl, rel_tol=1e-12)
    assert math.isclose(strong.effective_half_life_ms, expected_strong_hl, rel_tol=1e-12)
    assert math.isclose(capped.effective_half_life_ms, max_hl, rel_tol=1e-12)

    # Even the capped anchor eventually decays below forget_threshold.
    assert mem.anchors(now_ms=500_000 + 300_000) == []


def test_no_double_decay_across_repeated_checkpoints_and_reinforce_clamps() -> None:
    policy = AnchorPolicy(
        min_hits=2,
        min_persist_ms=1_000,
        base_half_life_ms=20_000.0,
        max_half_life_ms=100_000.0,
        stability_growth=0.5,
        reinforce_boost=0.35,
        forget_threshold=0.05,
    )
    checkpointed = AnchorMemory(policy)
    untouched = AnchorMemory(policy)

    _promote_basic(checkpointed, start_ms=0, step_ms=1_000, hits=4)
    _promote_basic(untouched, start_ms=0, step_ms=1_000, hits=4)

    for t in (5_000, 9_000, 14_000, 19_000, 23_000):
        # Observe an unrelated cell plus call compact() and consolidate().
        checkpointed.observe(_state(x=0.9, y=0.9, z=0.9, t=t, vec=[0.0, 0.0, 0.0, 1.0]))
        checkpointed.compact(now_ms=t)
        checkpointed.consolidate(now_ms=t)

    a_chk = [a for a in checkpointed.anchors(now_ms=30_000) if a.x < 0.5][0]
    a_ref = untouched.anchors(now_ms=30_000)[0]
    assert math.isclose(a_chk.strength, a_ref.strength, abs_tol=1e-12)

    # Reinforcement restores strength clamped at 1.0.
    reinforce_res = untouched.observe(_state(t=31_000))
    assert reinforce_res.action == "reinforced"
    a_after = untouched.anchors(now_ms=31_000)[0]
    assert a_after.strength < 1.0
    for k in range(5):
        untouched.observe(_state(t=31_100 + k * 100))
    assert math.isclose(untouched.anchors(now_ms=31_500)[0].strength, 1.0, abs_tol=1e-12)


def test_forgetting_read_only_vs_prune_and_out_of_order_no_undecay() -> None:
    mem = AnchorMemory(
        AnchorPolicy(
            min_hits=2,
            min_persist_ms=1_000,
            base_half_life_ms=1_000.0,
            max_half_life_ms=1_000.0,
            stability_growth=0.0,
            reinforce_boost=0.35,
            forget_threshold=0.25,
        )
    )
    _promote_basic(mem, start_ms=0, step_ms=1_000, hits=2, metadata={"gen": "initial"})

    # After 3 half-lives (3_000ms after t=1_000), strength = 0.125 < 0.25.
    assert mem.anchors(now_ms=4_000) == []
    with_forgotten = mem.anchors(now_ms=4_000, include_forgotten=True)
    assert len(with_forgotten) == 1
    assert math.isclose(with_forgotten[0].strength, 0.125, abs_tol=1e-9)
    # Read-only anchors() must not prune or advance _clock_ms.
    assert mem.stats().total_forgotten == 0
    assert len(mem.anchors(now_ms=1_000)) == 1

    # Advance clock to t=2_000 via another cell (strength checkpoints to 0.5).
    mem.observe(_state(x=0.9, y=0.9, z=0.9, t=2_000, vec=[0.0, 1.0, 0.0, 0.0]))
    a_at_2k = [a for a in mem.anchors(now_ms=2_000) if a.x < 0.5][0]
    assert math.isclose(a_at_2k.strength, 0.5, abs_tol=1e-9)

    # Out-of-order reinforcement at t=500 must NOT un-decay; it reinforces from 0.5 -> 0.85.
    ooo = mem.observe(_state(t=500, metadata={"gen": "stale"}))
    assert ooo.action == "reinforced"
    a_after_ooo = [a for a in mem.anchors() if a.x < 0.5][0]
    assert math.isclose(a_after_ooo.strength, 0.85, abs_tol=1e-9)
    assert a_after_ooo.first_seen_ms == 0
    assert a_after_ooo.last_seen_ms == 1_000
    assert a_after_ooo.metadata == {"gen": "initial"}

    # Earlier explicit now_ms passed to consolidate() must not roll back clock or un-decay.
    mem.consolidate(now_ms=100)
    a_after_early_consolidate = [a for a in mem.anchors() if a.x < 0.5][0]
    assert math.isclose(a_after_early_consolidate.strength, 0.85, abs_tol=1e-9)

    # compact() permanently prunes forgotten anchors.
    report = mem.compact(now_ms=10_000)
    assert report.forgotten == 1
    assert report.active_anchors == 0
    assert mem.anchors(now_ms=10_000, include_forgotten=True) == []
    assert mem.stats(now_ms=10_000).total_forgotten == 1


def test_max_anchors_and_max_anchors_per_cell_evict_lowest_strength() -> None:
    mem_cell = AnchorMemory(
        AnchorPolicy(
            min_hits=2,
            min_persist_ms=1_000,
            base_half_life_ms=10_000.0,
            max_half_life_ms=10_000.0,
            stability_growth=0.0,
            forget_threshold=0.01,
            max_anchors_per_cell=2,
        )
    )
    # Three orthogonal anchors in the same cell at staggered times.
    _promote_basic(mem_cell, vec=[1.0, 0.0, 0.0, 0.0], start_ms=0, step_ms=1_000, hits=2)
    _promote_basic(mem_cell, vec=[0.0, 1.0, 0.0, 0.0], start_ms=5_000, step_ms=1_000, hits=2)
    _promote_basic(mem_cell, vec=[0.0, 0.0, 1.0, 0.0], start_ms=10_000, step_ms=1_000, hits=2)

    kept_cell = mem_cell.anchors()
    assert len(kept_cell) == 2
    assert {a.anchor_id for a in kept_cell} == {"anchor-000002", "anchor-000003"}
    assert mem_cell.stats().total_forgotten == 1

    mem_global = AnchorMemory(
        AnchorPolicy(
            min_hits=2,
            min_persist_ms=1_000,
            base_half_life_ms=10_000.0,
            max_half_life_ms=10_000.0,
            stability_growth=0.0,
            forget_threshold=0.01,
            max_anchors=2,
            auto_consolidate=False,
        )
    )
    _promote_basic(mem_global, x=0.1, y=0.1, z=0.1, start_ms=0, step_ms=1_000, hits=2)
    _promote_basic(mem_global, x=0.5, y=0.5, z=0.5, start_ms=5_000, step_ms=1_000, hits=2)
    _promote_basic(mem_global, x=0.9, y=0.9, z=0.9, start_ms=10_000, step_ms=1_000, hits=2)
    report = mem_global.consolidate(now_ms=12_000)
    assert report.promoted == 3
    assert report.forgotten == 1
    assert report.active_anchors == 2
    assert {round(a.x, 1) for a in mem_global.anchors()} == {0.5, 0.9}
    assert mem_global.stats().total_forgotten == 1


# ----------------------------------------------------------------------
# Novelty scoring & strict read-only contract
# ----------------------------------------------------------------------


def test_novelty_unchanged_walkthrough_persistent_move_and_vacated_cell() -> None:
    mem = AnchorMemory(
        AnchorPolicy(
            min_hits=3,
            min_persist_ms=2_000,
            novelty_threshold=0.35,
            base_half_life_ms=10_000.0,
            max_half_life_ms=10_000.0,
            stability_growth=0.0,
            forget_threshold=0.25,
        )
    )
    bg = [1.0, 0.0, 0.0, 0.0]
    walker = [0.0, 1.0, 0.0, 0.0]
    new_obj = [0.0, 0.0, 1.0, 0.0]

    _promote_basic(mem, vec=bg, start_ms=0, step_ms=1_000, hits=3)

    # Unchanged room stays low.
    steady = mem.observe(_state(t=3_000, vec=bg))
    assert steady.action == "reinforced"
    assert math.isclose(steady.novelty.score, 0.0, abs_tol=1e-9)
    assert steady.novelty.is_novel is False
    assert steady.novelty.persistent_score == 0.0
    assert steady.novelty.is_persistent_novel is False

    # Brief walk-through (2 frames, 500ms) -> instant novel, NOT persistent novel.
    w1 = mem.observe(_state(t=4_000, vec=walker))
    w2 = mem.observe(_state(t=4_500, vec=walker))
    for w in (w1, w2):
        assert w.action == "buffered"
        assert w.novelty.is_novel is True
        assert w.novelty.is_persistent_novel is False
        assert w.novelty.persistent_score == 0.0

    # Immediate return to background produces zero exit afterimage.
    back = mem.observe(_state(t=5_000, vec=bg))
    assert back.action == "reinforced"
    assert math.isclose(back.novelty.score, 0.0, abs_tol=1e-9)
    assert back.novelty.is_novel is False
    assert back.novelty.persistent_score == 0.0
    assert back.novelty.is_persistent_novel is False

    # Real persistent object move fires is_persistent_novel=True BEFORE promotion.
    m1 = mem.observe(_state(t=6_000, vec=new_obj))
    m2 = mem.observe(_state(t=7_000, vec=new_obj))
    assert m1.action == "buffered" and m1.novelty.is_persistent_novel is False
    assert m2.action == "buffered" and m2.novelty.is_persistent_novel is False

    # Read-only novelty() agrees with the upcoming confirmation observation.
    preview = mem.novelty(_state(t=8_000, vec=new_obj))
    assert preview.is_persistent_novel is True
    assert preview.candidate_hits == 3
    assert preview.candidate_dwell_ms == 2_000
    assert math.isclose(preview.persistent_score, preview.score, abs_tol=1e-12)

    m3 = mem.observe(_state(t=8_000, vec=new_obj))
    assert m3.action == "promoted"
    assert m3.novelty.is_persistent_novel is True
    assert math.isclose(m3.novelty.score, 1.0, abs_tol=1e-9)
    assert math.isclose(m3.novelty.persistent_score, 1.0, abs_tol=1e-9)
    assert m3.novelty.candidate_hits == 3
    assert m3.novelty.candidate_dwell_ms == 2_000

    # Once promoted, the settled object reports low novelty.
    settled = mem.observe(_state(t=9_000, vec=new_obj))
    assert settled.action == "reinforced"
    assert math.isclose(settled.novelty.score, 0.0, abs_tol=1e-9)
    assert settled.novelty.is_novel is False
    assert settled.novelty.is_persistent_novel is False

    # Vacated cell after forgetting returns novelty == 1.0.
    vacated = mem.novelty(_state(t=100_000, vec=bg), now_ms=100_000)
    assert vacated.score == 1.0
    assert vacated.matched_anchor_id is None
    assert vacated.matched_anchor_strength == 0.0


def test_weight_novelty_by_strength_true_vs_false() -> None:
    common = dict(
        min_hits=2,
        min_persist_ms=1_000,
        base_half_life_ms=10_000.0,
        max_half_life_ms=10_000.0,
        stability_growth=0.0,
        forget_threshold=0.1,
    )
    unweighted = AnchorMemory(AnchorPolicy(weight_novelty_by_strength=False, **common))
    weighted = AnchorMemory(AnchorPolicy(weight_novelty_by_strength=True, **common))
    _promote_basic(unweighted, start_ms=0, step_ms=1_000, hits=2)
    _promote_basic(weighted, start_ms=0, step_ms=1_000, hits=2)

    # Exactly one half-life after last_seen_ms=1_000 -> strength = 0.5.
    probe = _state(t=11_000)
    n_unweighted = unweighted.novelty(probe, now_ms=11_000)
    n_weighted = weighted.novelty(probe, now_ms=11_000)

    assert math.isclose(n_unweighted.matched_anchor_strength, 0.5, abs_tol=1e-9)
    assert math.isclose(n_unweighted.score, 0.0, abs_tol=1e-9)
    assert math.isclose(n_weighted.matched_anchor_strength, 0.5, abs_tol=1e-9)
    assert math.isclose(n_weighted.score, 0.5, abs_tol=1e-9)


def test_novelty_is_strictly_read_only() -> None:
    mem = AnchorMemory(AnchorPolicy(min_hits=2, min_persist_ms=1_000))
    _promote_basic(mem, start_ms=0, step_ms=1_000, hits=2)
    mem.observe(_state(t=1_500, vec=[0.0, 1.0, 0.0, 0.0]))
    before_stats = mem.stats()
    before_anchors = mem.anchors()

    # Probe with matching vector, confirmation-ready candidate, and future timestamp.
    mem.novelty(_state(t=500_000, vec=[1.0, 0.0, 0.0, 0.0]), now_ms=500_000)
    res = mem.novelty(_state(t=3_000, vec=[0.0, 1.0, 0.0, 0.0]))
    assert res.is_persistent_novel is True
    assert mem.novelty(_state(t=3_500, vec=[0.0, 0.0, 1.0, 0.0])).score == 1.0
    with pytest.raises(ValueError):
        mem.novelty(_state(t=3_600, vec=[1.0, 0.0]))  # dimension mismatch

    # Nothing mutated: stats, clock, buffer, and anchors are identical.
    assert mem.stats() == before_stats
    assert mem.stats().now_ms == 1_500
    assert mem.anchors() == before_anchors


# ----------------------------------------------------------------------
# 3D Hilbert parity, validation, isolation & stats
# ----------------------------------------------------------------------


@pytest.mark.parametrize("order", [1, 4, 8, 12])
def test_hilbert_3d_rust_and_python_fallback_parity(
    monkeypatch: pytest.MonkeyPatch, order: int
) -> None:
    if not anchors_mod._RUST_AVAILABLE:
        pytest.skip("loci_core native extension not installed")

    rng = np.random.default_rng(12345 + order)
    points: list[tuple[float, float, float]] = [
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
        (0.0, 0.5, 1.0),
        (1.0 / 3.0, 2.0 / 3.0, 0.25),
    ]
    # Include exact half-to-even tie points for the cell grid.
    side = (1 << order) - 1
    points.append((0.5 / side, 1.5 / side, 0.0))
    for _ in range(25):
        p = rng.random(3)
        points.append((float(p[0]), float(p[1]), float(p[2])))

    rust_ids = [anchors_mod._encode_spatial_cell(x, y, z, order) for x, y, z in points]
    monkeypatch.setattr(anchors_mod, "_RUST_AVAILABLE", False)
    py_ids = [anchors_mod._encode_spatial_cell(x, y, z, order) for x, y, z in points]
    assert py_ids == rust_ids


def test_zero_norm_vectors_and_invalid_inputs() -> None:
    mem = AnchorMemory(AnchorPolicy(min_hits=2, min_persist_ms=1_000))

    # Zero-norm vectors never produce NaN and have cosine similarity 0.0.
    z1 = mem.observe(_state(t=0, vec=[0.0, 0.0, 0.0, 0.0]))
    z2 = mem.observe(_state(t=1_500, vec=[0.0, 0.0, 0.0, 0.0]))
    assert z1.action == "buffered"
    assert z2.action == "buffered"
    assert z1.novelty.best_similarity == 0.0
    assert z2.novelty.best_similarity == 0.0
    assert mem.consolidate(now_ms=2_000).promoted == 0

    # Empty, wrong-rank, non-finite vectors, and dimension mismatch raise ValueError.
    with pytest.raises(ValueError):
        mem.observe(_state(t=2_100, vec=[]))
    with pytest.raises(ValueError):
        mem.observe(_state(t=2_100, vec=[[1.0, 0.0]]))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mem.observe(_state(t=2_100, vec=[math.nan, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        mem.observe(_state(t=2_100, vec=[math.inf, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        mem.observe(_state(t=2_100, vec=[-math.inf, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        mem.observe(_state(t=2_100, vec=[1.0, 0.0]))

    # Non-finite coordinates and confidence rejected by anchors.py even if WorldState is bypassed.
    bad_coord = _state(t=2_100)
    object.__setattr__(bad_coord, "x", math.nan)
    with pytest.raises(ValueError):
        mem.observe(bad_coord)

    bad_inf = _state(t=2_100)
    object.__setattr__(bad_inf, "z", math.inf)
    with pytest.raises(ValueError):
        mem.observe(bad_inf)

    bad_conf = _state(t=2_100)
    object.__setattr__(bad_conf, "confidence", math.nan)
    with pytest.raises(ValueError):
        mem.observe(bad_conf)

    # Invalid now_ms rejected.
    with pytest.raises(ValueError):
        mem.consolidate(now_ms=-1)
    with pytest.raises(ValueError):
        mem.anchors(now_ms=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mem.stats(now_ms=-5)


def test_mutation_isolation_snapshot_detachment_and_to_world_state() -> None:
    mem = AnchorMemory(AnchorPolicy(min_hits=2, min_persist_ms=1_000))
    raw_vec = [1.0, 0.0, 0.0, 0.0]
    raw_meta: dict[str, Any] = {"tags": ["chair"], "nested": {"count": 1}}

    s1 = WorldState(
        x=0.2,
        y=0.3,
        z=0.4,
        timestamp_ms=0,
        vector=raw_vec,
        scene_id="office",
        scale_level="frame",
        confidence=0.9,
        metadata=raw_meta,
    )
    mem.observe(s1)
    raw_vec[0] = -999.0
    raw_meta["tags"].append("mutated")
    raw_meta["nested"]["count"] = 999

    s2 = _state(
        x=0.2,
        y=0.3,
        z=0.4,
        t=1_500,
        vec=[1.0, 0.0, 0.0, 0.0],
        scene_id="office",
        scale_level="frame",
        confidence=0.9,
        metadata={"tags": ["chair"], "nested": {"count": 1}},
    )
    res = mem.observe(s2)
    assert res.action == "promoted"

    snap = mem.anchors()[0]
    assert math.isclose(snap.vector[0], 1.0, abs_tol=1e-12)
    assert snap.metadata == {"tags": ["chair"], "nested": {"count": 1}}

    # Mutating snapshot must not affect stored anchor.
    snap.vector[0] = 42.0
    snap.metadata["tags"].append("corrupt")
    fresh = mem.anchors()[0]
    assert math.isclose(fresh.vector[0], 1.0, abs_tol=1e-12)
    assert fresh.metadata == {"tags": ["chair"], "nested": {"count": 1}}

    # to_world_state() round-trips fields and detaches metadata & vector.
    ws = fresh.to_world_state()
    assert ws.id == fresh.anchor_id
    assert ws.scene_id == "office"
    assert ws.timestamp_ms == 1_500
    assert (ws.x, ws.y, ws.z) == (fresh.x, fresh.y, fresh.z)
    assert ws.scale_level == "frame"
    assert math.isclose(ws.confidence, 0.9, abs_tol=1e-12)
    assert ws.vector == fresh.vector
    assert ws.metadata == fresh.metadata
    ws.vector[0] = -1.0
    ws.metadata["nested"]["count"] = 0
    assert math.isclose(mem.anchors()[0].vector[0], 1.0, abs_tol=1e-12)
    assert mem.anchors()[0].metadata == {"tags": ["chair"], "nested": {"count": 1}}


def test_scene_isolation_and_stats_accuracy() -> None:
    mem = AnchorMemory(
        AnchorPolicy(
            ring_capacity=10,
            min_hits=2,
            min_persist_ms=1_000,
            base_half_life_ms=10_000.0,
            max_half_life_ms=10_000.0,
            stability_growth=0.0,
            forget_threshold=0.25,
        )
    )
    empty = mem.stats()
    assert empty.observations_seen == 0
    assert empty.compression_ratio == 1.0
    assert empty.mean_strength == 0.0
    assert empty.buffer_capacity == 10

    _promote_basic(mem, scene_id="scene-a", start_ms=0, step_ms=1_000, hits=2)
    _promote_basic(mem, scene_id="scene-b", start_ms=0, step_ms=1_000, hits=2)
    assert len(mem.anchors()) == 2
    assert len(mem.anchors(scene_id="scene-a")) == 1
    assert len(mem.anchors(scene_id="scene-b")) == 1
    assert mem.anchors(scene_id="missing") == []

    # Reinforce scene-a only at t=11_000 (scene-b decayed to 0.5).
    mem.observe(_state(scene_id="scene-a", t=11_000))
    a_strength = mem.anchors(scene_id="scene-a", now_ms=11_000)[0].strength
    b_strength = mem.anchors(scene_id="scene-b", now_ms=11_000)[0].strength
    assert math.isclose(a_strength, 0.85, abs_tol=1e-9)
    assert math.isclose(b_strength, 0.5, abs_tol=1e-9)

    stats = mem.stats(now_ms=11_000)
    assert stats.observations_seen == 5
    assert stats.active_anchors == 2
    assert stats.buffer_size == 0
    assert stats.total_promoted == 2
    assert stats.total_reinforced == 1
    assert stats.total_hits_compacted == 3
    assert math.isclose(stats.compression_ratio, 2.5, abs_tol=1e-12)
    assert math.isclose(stats.mean_strength, (0.85 + 0.5) / 2.0, abs_tol=1e-9)

    # After all anchors decay and are pruned, compression_ratio equals observations_seen.
    mem.compact(now_ms=100_000)
    after = mem.stats(now_ms=100_000)
    assert after.active_anchors == 0
    assert after.buffer_size == 0
    assert after.total_forgotten == 2
    assert after.mean_strength == 0.0
    assert math.isclose(after.compression_ratio, 5.0, abs_tol=1e-12)


# ----------------------------------------------------------------------
# LocalLociClient integration
# ----------------------------------------------------------------------


def test_local_client_default_anchor_policy_is_unconfigured() -> None:
    client = LocalLociClient(vector_size=4, decay_lambda=0.0)
    assert client.anchor_memory is None
    with pytest.raises(ValueError, match="anchor_policy"):
        client.consolidate_anchors()
    with pytest.raises(ValueError, match="anchor_policy"):
        client.anchor_novelty(_state(t=0))

    pid = client.insert(_state(t=1000))
    assert len(client.get_trajectory(pid)) == 1
    assert len(client.query([1.0, 0.0, 0.0, 0.0], limit=5)) == 1


def test_local_client_insert_and_out_of_order_batch_with_consolidation() -> None:
    anchor_policy = AnchorPolicy(min_hits=3, min_persist_ms=2_000)
    consol_policy = ConsolidationPolicy(raw_window_epochs=1, summary_epoch_ratio=2)
    client = LocalLociClient(
        epoch_size_ms=5_000,
        vector_size=4,
        decay_lambda=0.0,
        consolidation_policy=consol_policy,
        anchor_policy=anchor_policy,
    )
    assert isinstance(client.anchor_memory, AnchorMemory)

    # Fixed future epoch (no wall clock) so ConsolidationPolicy keeps initial
    # points raw until we explicitly advance timestamps past raw_window_epochs.
    base_ms = 4_000_000_000_000

    # Single insert() populates anchor memory and preserves causal trajectory.
    p1 = client.insert(_state(t=base_ms, metadata={"seq": 0}))
    assert client.anchor_memory.stats().buffer_size == 1

    # Out-of-order insert_batch() must feed AnchorMemory in ascending timestamp order.
    batch = [
        _state(t=base_ms + 3_000, metadata={"seq": 3}),
        _state(t=base_ms + 1_000, metadata={"seq": 1}),
        _state(t=base_ms + 2_000, metadata={"seq": 2}),
    ]
    ids = client.insert_batch(batch)
    assert len(ids) == 3

    anchors = client.anchor_memory.anchors()
    assert len(anchors) == 1
    assert anchors[0].hit_count == 4
    assert anchors[0].first_seen_ms == base_ms
    assert anchors[0].last_seen_ms == base_ms + 3_000
    assert anchors[0].metadata == {"seq": 3}

    # Read-only anchor_novelty() and explicit consolidate_anchors() work cleanly.
    nov_same = client.anchor_novelty(_state(t=base_ms + 4_000))
    assert math.isclose(nov_same.score, 0.0, abs_tol=1e-9)
    nov_new = client.anchor_novelty(_state(t=base_ms + 4_000, vec=[0.0, 1.0, 0.0, 0.0]))
    assert math.isclose(nov_new.score, 1.0, abs_tol=1e-9)

    report = client.consolidate_anchors(now_ms=base_ms + 4_000)
    assert report.active_anchors == 1

    # Existing LocalLociClient query(), get_trajectory(), and ConsolidationPolicy remain intact.
    traj = client.get_trajectory(p1)
    assert [s.timestamp_ms for s in traj] == [
        base_ms,
        base_ms + 1_000,
        base_ms + 2_000,
        base_ms + 3_000,
    ]

    # Push clock into later epochs so ConsolidationPolicy folds the raw epoch into
    # loci_summary while query() and AnchorMemory both stay healthy.
    client.insert(_state(x=0.8, y=0.8, z=0.8, t=base_ms + 20_000, vec=[0.0, 1.0, 0.0, 0.0]))
    assert client.get_trajectory(p1) == []
    hits = client.query([1.0, 0.0, 0.0, 0.0], limit=5)
    assert len(hits) >= 1
    assert client.anchor_memory.stats().active_anchors == 1


# ----------------------------------------------------------------------
# Opt-in 1-ring neighbor cell matching (match_neighbor_cells)
# ----------------------------------------------------------------------


def test_match_neighbor_cells_boundary_reinforcement_and_strict_default() -> None:
    # spatial_order=4 has side=15, so k/15 maps squarely to grid index k.
    c3 = 3.0 / 15.0
    c4 = 4.0 / 15.0  # Chebyshev distance 1 (also test diagonal (4, 4, 4))

    strict = AnchorMemory(AnchorPolicy(spatial_order=4, min_hits=2, min_persist_ms=1_000))
    assert strict.policy.match_neighbor_cells is False
    _promote_basic(strict, x=c3, y=c3, z=c3, start_ms=0, step_ms=1_000, hits=2)
    # Boundary-flipped observations in diagonal neighbor cell form a second anchor.
    r1 = strict.observe(_state(x=c4, y=c4, z=c4, t=2_000))
    r2 = strict.observe(_state(x=c4, y=c4, z=c4, t=3_000))
    assert r1.action == "buffered" and r1.novelty.is_novel is True
    assert r2.action == "promoted" and r2.novelty.is_persistent_novel is True
    assert strict.stats().active_anchors == 2

    neighbor = AnchorMemory(
        AnchorPolicy(
            spatial_order=4,
            min_hits=2,
            min_persist_ms=1_000,
            match_neighbor_cells=True,
        )
    )
    _promote_basic(neighbor, x=c3, y=c3, z=c3, start_ms=0, step_ms=1_000, hits=2)
    flip = neighbor.observe(_state(x=c4, y=c4, z=c4, t=2_000))
    assert flip.action == "reinforced"
    assert math.isclose(flip.novelty.score, 0.0, abs_tol=1e-9)
    assert flip.novelty.is_novel is False
    assert flip.novelty.is_persistent_novel is False
    assert neighbor.stats().active_anchors == 1
    assert neighbor.anchors()[0].hit_count == 3


def test_match_neighbor_cells_promotion_and_exact_cell_tie_break() -> None:
    c3 = 3.0 / 15.0
    c4 = 4.0 / 15.0

    # Pending observations split across adjacent cells promote as one cluster.
    mem = AnchorMemory(
        AnchorPolicy(
            spatial_order=4,
            min_hits=3,
            min_persist_ms=2_000,
            match_neighbor_cells=True,
        )
    )
    assert mem.observe(_state(x=c3, y=c3, z=c3, t=0)).action == "buffered"
    assert mem.observe(_state(x=c4, y=c3, z=c3, t=1_000)).action == "buffered"
    promoted = mem.observe(_state(x=c4, y=c4, z=c3, t=2_000))
    assert promoted.action == "promoted"
    assert promoted.buffer_size == 0
    assert promoted.active_anchors == 1
    assert mem.anchors()[0].hit_count == 3

    # On identical similarity, exact cell beats neighbor cell even if neighbor is stronger.
    tie_mem = AnchorMemory(
        AnchorPolicy(
            spatial_order=4,
            min_hits=2,
            min_persist_ms=1_000,
            base_half_life_ms=10_000.0,
            max_half_life_ms=10_000.0,
            stability_growth=0.0,
            forget_threshold=0.01,
            match_neighbor_cells=True,
            merge_similarity=0.99,
        )
    )
    # Symmetric probe vector is equally similar (cos = 1/sqrt(2)) to two
    # orthogonal anchors in exact cell c3 (older/weaker) and neighbor c4
    # (newer/stronger); exact cell c3 must win the tie.
    probe = [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0, 0.0]
    _promote_basic(
        tie_mem, x=c3, y=c3, z=c3, vec=[1.0, 0.0, 0.0, 0.0], start_ms=0, step_ms=1_000, hits=2
    )
    # Stronger, more recent orthogonal anchor in neighbor cell c4 (same cos with probe).
    _promote_basic(
        tie_mem, x=c4, y=c3, z=c3, vec=[0.0, 1.0, 0.0, 0.0], start_ms=5_000, step_ms=1_000, hits=5
    )
    assert tie_mem.stats().active_anchors == 2

    # Probe is orthogonal-bisector (cos = 1/sqrt(2) to both); exact cell c3 must win.
    exact_id = [a.anchor_id for a in tie_mem.anchors() if round(a.x * 15) == 3][0]
    nov = tie_mem.novelty(_state(x=c3, y=c3, z=c3, t=10_000, vec=probe))
    assert nov.matched_anchor_id == exact_id


def test_match_neighbor_cells_blocks_distance_two_and_transitive_chaining() -> None:
    c2 = 2.0 / 15.0
    c3 = 3.0 / 15.0
    c4 = 4.0 / 15.0
    c5 = 5.0 / 15.0

    mem = AnchorMemory(
        AnchorPolicy(
            spatial_order=4,
            min_hits=2,
            min_persist_ms=1_000,
            match_neighbor_cells=True,
            auto_consolidate=False,
        )
    )
    # Distance-2 anchors (c3 vs c5) do not match or merge.
    _promote_basic(mem, x=c3, y=c3, z=c3, start_ms=0, step_ms=1_000, hits=2)
    _promote_basic(mem, x=c5, y=c3, z=c3, start_ms=2_000, step_ms=1_000, hits=2)
    report = mem.consolidate(now_ms=4_000)
    assert report.promoted == 2
    assert report.merged == 0
    assert report.active_anchors == 2

    # Transitive chain attempt: two entries at c2 + one at c3 keep cluster centroid
    # rounded at c2, so an entry at c4 (distance 2 from c2) cannot chain through c3.
    chain = AnchorMemory(
        AnchorPolicy(
            spatial_order=4,
            min_hits=2,
            min_persist_ms=1_000,
            match_neighbor_cells=True,
            auto_consolidate=False,
        )
    )
    chain.observe(_state(x=c2, y=c3, z=c3, t=0))
    chain.observe(_state(x=c2, y=c3, z=c3, t=500))
    chain.observe(_state(x=c3, y=c3, z=c3, t=1_000))
    chain.observe(_state(x=c4, y=c3, z=c3, t=1_500))
    chain_report = chain.consolidate(now_ms=2_000)
    assert chain_report.promoted == 1
    assert chain_report.buffer_size == 1
    assert chain.anchors(now_ms=2_000)[0].hit_count == 3


def test_match_neighbor_cells_compact_merge_and_cap_after_reindex() -> None:
    c3 = 3.0 / 15.0
    c4 = 4.0 / 15.0
    a_vec = [1.0, 0.0, 0.0, 0.0]
    b_vec = [0.5, math.sqrt(3.0) / 2.0, 0.0, 0.0]
    drift_a = [math.cos(math.radians(20.0)), math.sin(math.radians(20.0)), 0.0, 0.0]
    drift_b = [math.cos(math.radians(40.0)), math.sin(math.radians(40.0)), 0.0, 0.0]

    for enabled in (False, True):
        mem = AnchorMemory(
            AnchorPolicy(
                spatial_order=4,
                min_hits=2,
                min_persist_ms=1_000,
                merge_similarity=0.90,
                ring_window_ms=60_000,
                match_neighbor_cells=enabled,
            )
        )
        _promote_basic(mem, x=c3, y=c3, z=c3, vec=a_vec, start_ms=0, step_ms=1_000, hits=2)
        _promote_basic(mem, x=c4, y=c3, z=c3, vec=b_vec, start_ms=2_000, step_ms=1_000, hits=2)
        for k in range(15):
            assert mem.observe(_state(x=c3, y=c3, z=c3, t=4_000 + k * 200, vec=drift_a)).action == (
                "reinforced"
            )
            assert mem.observe(_state(x=c4, y=c3, z=c3, t=4_100 + k * 200, vec=drift_b)).action == (
                "reinforced"
            )

        before = mem.anchors()
        assert len(before) == 2
        assert before[0].cell_id != before[1].cell_id
        total_hits = sum(a.hit_count for a in before)

        report = mem.compact(now_ms=10_000)
        if enabled:
            assert report.merged == 1
            assert report.active_anchors == 1
            assert mem.anchors(now_ms=10_000)[0].hit_count == total_hits
            assert mem.stats(now_ms=10_000).total_hits_compacted == total_hits - 1
        else:
            assert report.merged == 0
            assert report.active_anchors == 2

    # Reinforcing an anchor in c4 with observations at c3 shifts its centroid cell
    # into c3 via _reindex_anchor_cell; compact() enforces max_anchors_per_cell=1.
    capped = AnchorMemory(
        AnchorPolicy(
            spatial_order=4,
            min_hits=2,
            min_persist_ms=1_000,
            base_half_life_ms=10_000.0,
            max_half_life_ms=10_000.0,
            stability_growth=0.0,
            forget_threshold=0.01,
            max_anchors_per_cell=1,
            match_neighbor_cells=True,
        )
    )
    _promote_basic(
        capped, x=c3, y=c3, z=c3, vec=[1.0, 0.0, 0.0, 0.0], start_ms=0, step_ms=1_000, hits=2
    )
    _promote_basic(
        capped, x=c4, y=c3, z=c3, vec=[0.0, 1.0, 0.0, 0.0], start_ms=2_000, step_ms=1_000, hits=2
    )
    # Shift second anchor's centroid into c3 without merging (orthogonal vectors).
    for k in range(6):
        res = capped.observe(_state(x=c3, y=c3, z=c3, t=4_000 + k * 200, vec=[0.0, 1.0, 0.0, 0.0]))
        assert res.action == "reinforced"
    before_cap = capped.anchors()
    assert len(before_cap) == 2
    assert before_cap[0].cell_id == before_cap[1].cell_id

    cap_report = capped.compact(now_ms=6_000)
    assert cap_report.merged == 0
    assert cap_report.forgotten == 1
    assert cap_report.active_anchors == 1
    assert capped.anchors(now_ms=6_000)[0].vector[1] == pytest.approx(1.0, abs=1e-12)


def test_match_neighbor_cells_scene_isolation_and_read_only_novelty() -> None:
    c3 = 3.0 / 15.0
    c4 = 4.0 / 15.0
    mem = AnchorMemory(
        AnchorPolicy(
            spatial_order=4,
            min_hits=2,
            min_persist_ms=1_000,
            match_neighbor_cells=True,
        )
    )
    _promote_basic(mem, scene_id="scene-a", x=c3, y=c3, z=c3, start_ms=0, step_ms=1_000, hits=2)
    # Different scene in adjacent cell must never match or reinforce scene-a.
    other = mem.observe(_state(scene_id="scene-b", x=c4, y=c3, z=c3, t=2_000))
    assert other.action == "buffered"
    assert other.novelty.score == 1.0
    assert other.novelty.matched_anchor_id is None

    before_stats = mem.stats()
    before_anchors = mem.anchors()
    # Read-only novelty() across neighbor cell matches scene-a without mutation.
    nov_a = mem.novelty(_state(scene_id="scene-a", x=c4, y=c4, z=c3, t=50_000), now_ms=50_000)
    assert math.isclose(nov_a.score, 0.0, abs_tol=1e-9)
    assert nov_a.matched_anchor_id == before_anchors[0].anchor_id
    # Read-only novelty() sees scene-b's pending neighbor hit (+1 -> confirmation).
    nov_b = mem.novelty(_state(scene_id="scene-b", x=c4, y=c4, z=c3, t=4_000))
    assert nov_b.is_persistent_novel is True
    assert nov_b.candidate_hits == 2
    assert nov_b.candidate_dwell_ms == 2_000

    assert mem.stats() == before_stats
    assert mem.stats().now_ms == 2_000
    assert mem.anchors() == before_anchors
