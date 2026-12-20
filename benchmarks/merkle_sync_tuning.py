#!/usr/bin/env python3
"""Hyperparameter tuning sweep for Hilbert-Range Merkle Sync.

Evaluates all 20 combinations of:
    branching_factor  in [2, 4, 8, 16]
    leaf_bucket_size  in [4, 8, 16, 32, 64]

on a deterministic 10,000-state 4D WorldState fleet workload (128-d embeddings
across 20 temporal epochs) with 5 objects moved to distinct spatial/temporal
locations. Verifies exact post-sync 32-byte root-hash convergence for every
combination, runs identical-state and bidirectional 5+5 sanity checks, prints a
markdown results table, and recommends default parameters.

Run:  uv run python benchmarks/merkle_sync_tuning.py
"""

from __future__ import annotations

import copy
import random
import statistics
import time
from dataclasses import dataclass

from loci.schema import WorldState
from loci.sync import (
    DEFAULT_BRANCHING_FACTOR,
    DEFAULT_EPOCH_SIZE_MS,
    DEFAULT_LEAF_BUCKET_SIZE,
    DEFAULT_RESOLUTION_ORDER,
    HilbertMerkleTree,
    apply_delta,
    sync_bidirectional,
    sync_diff,
)

SEED = 42
NUM_STATES = 10_000
NUM_EPOCHS = 20
VECTOR_DIM = 128
BASE_TIMESTAMP_MS = 1_700_000_000_000
EPOCH_SIZE_MS = DEFAULT_EPOCH_SIZE_MS
RESOLUTION_ORDER = DEFAULT_RESOLUTION_ORDER

BRANCHING_FACTORS = (2, 4, 8, 16)
LEAF_BUCKET_SIZES = (4, 8, 16, 32, 64)

BUILD_REPEATS = 3
SYNC_REPEATS = 5

# 5 objects chosen from 5 distinct epochs and moved to 5 distinct corners/times.
MOVED_INDICES = (400, 2400, 4400, 6400, 8400)
MOVED_COORDS = (
    (0.05, 0.92, 0.12),
    (0.88, 0.11, 0.79),
    (0.14, 0.17, 0.93),
    (0.91, 0.85, 0.21),
    (0.52, 0.08, 0.87),
)


@dataclass(frozen=True)
class SweepResult:
    branching_factor: int
    leaf_bucket_size: int
    build_ms: float
    height: int
    rounds: int
    control_bytes: int
    payload_bytes: int
    total_bytes: int
    full_sync_bytes: int
    bandwidth_reduction_pct: float
    elapsed_ms: float
    nodes_compared: int
    buckets_transferred: int


def _generate_fleet_states(
    n: int = NUM_STATES,
    *,
    num_epochs: int = NUM_EPOCHS,
    vector_dim: int = VECTOR_DIM,
    seed: int = SEED,
) -> list[WorldState]:
    """Generate a deterministic fleet dataset spread across multiple epochs."""
    rng = random.Random(seed)
    per_epoch = n // num_epochs
    states: list[WorldState] = []
    for i in range(n):
        ep_idx = min(i // per_epoch, num_epochs - 1)
        offset_ms = rng.randrange(0, EPOCH_SIZE_MS - 100)
        ts = BASE_TIMESTAMP_MS + ep_idx * EPOCH_SIZE_MS + offset_ms
        vec = [round(rng.gauss(0.0, 1.0), 6) for _ in range(vector_dim)]
        states.append(
            WorldState(
                x=rng.random(),
                y=rng.random(),
                z=rng.random(),
                timestamp_ms=ts,
                vector=vec,
                scene_id=f"warehouse_zone_{ep_idx % 4}",
                scale_level="patch",
                confidence=round(0.75 + 0.25 * rng.random(), 4),
                metadata={"robot": "fleet", "seq": i},
                id=f"obj-{i:06d}",
            )
        )
    return states


def _apply_moves(
    base_states: list[WorldState],
    indices: tuple[int, ...],
    coords: tuple[tuple[float, float, float], ...],
    *,
    time_delta_ms: int,
    robot_tag: str,
) -> list[WorldState]:
    """Return a shallow copy of states with selected objects moved forward in time."""
    updated = list(base_states)
    for idx, (nx, ny, nz) in zip(indices, coords, strict=True):
        orig = copy.deepcopy(base_states[idx])
        orig.x = nx
        orig.y = ny
        orig.z = nz
        orig.timestamp_ms = base_states[idx].timestamp_ms + time_delta_ms
        orig.metadata["robot"] = robot_tag
        updated[idx] = orig
    return updated


def _run_combo(
    robot_a_states: list[WorldState],
    robot_b_states: list[WorldState],
    *,
    branching_factor: int,
    leaf_bucket_size: int,
) -> SweepResult:
    build_times: list[float] = []
    tree_a: HilbertMerkleTree | None = None
    tree_b: HilbertMerkleTree | None = None
    for _ in range(BUILD_REPEATS):
        t0 = time.perf_counter()
        tree_a = HilbertMerkleTree.from_states(
            robot_a_states,
            branching_factor=branching_factor,
            leaf_bucket_size=leaf_bucket_size,
            resolution_order=RESOLUTION_ORDER,
            epoch_size_ms=EPOCH_SIZE_MS,
        )
        build_times.append((time.perf_counter() - t0) * 1000.0)
    assert tree_a is not None
    tree_b = HilbertMerkleTree.from_states(
        robot_b_states,
        branching_factor=branching_factor,
        leaf_bucket_size=leaf_bucket_size,
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )

    sync_times: list[float] = []
    delta = None
    for _ in range(SYNC_REPEATS):
        delta = sync_diff(
            tree_a,
            tree_b,
            direction="local_to_remote",
            include_removals=True,
        )
        sync_times.append(delta.stats.elapsed_ms)
    assert delta is not None

    # Verify exact post-sync convergence to identical 32-byte root hashes.
    synced_b_states = apply_delta(
        robot_b_states,
        delta,
        conflict_key="id",
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )
    tree_b_after = HilbertMerkleTree.from_states(
        synced_b_states,
        branching_factor=branching_factor,
        leaf_bucket_size=leaf_bucket_size,
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )
    assert len(tree_a.root_hash) == 32
    assert len(tree_b_after.root_hash) == 32
    assert tree_a.root_hash == tree_b_after.root_hash, (
        f"Root mismatch for bf={branching_factor}, bucket={leaf_bucket_size}: "
        f"{tree_a.root_hex()} != {tree_b_after.root_hex()}"
    )
    assert tree_b_after.size == tree_a.size, (
        f"State count mismatch for bf={branching_factor}, bucket={leaf_bucket_size}"
    )

    s = delta.stats
    return SweepResult(
        branching_factor=branching_factor,
        leaf_bucket_size=leaf_bucket_size,
        build_ms=statistics.mean(build_times),
        height=tree_a.height,
        rounds=s.rounds,
        control_bytes=s.control_bytes,
        payload_bytes=s.payload_bytes,
        total_bytes=s.total_bytes,
        full_sync_bytes=s.full_sync_bytes,
        bandwidth_reduction_pct=s.bandwidth_reduction_pct,
        elapsed_ms=statistics.mean(sync_times),
        nodes_compared=s.nodes_compared,
        buckets_transferred=s.buckets_transferred,
    )


def _format_markdown_table(results: list[SweepResult]) -> str:
    header = (
        "| bf | bucket | build_ms | height | rounds | control_B | payload_B "
        "| total_B | full_sync_B | reduction_% | sync_ms | nodes_cmp | buckets_tx |"
    )
    sep = (
        "|---:|-------:|---------:|-------:|-------:|----------:|----------:"
        "|--------:|------------:|------------:|--------:|----------:|-----------:|"
    )
    rows = [
        f"| {r.branching_factor:2d} | {r.leaf_bucket_size:6d} | {r.build_ms:8.2f} "
        f"| {r.height:6d} | {r.rounds:6d} | {r.control_bytes:9,d} | {r.payload_bytes:9,d} "
        f"| {r.total_bytes:7,d} | {r.full_sync_bytes:11,d} | {r.bandwidth_reduction_pct:10.4f}% "
        f"| {r.elapsed_ms:7.3f} | {r.nodes_compared:9d} | {r.buckets_transferred:10d} |"
        for r in results
    ]
    return "\n".join([header, sep, *rows])


def _run_sanity_checks(base_states: list[WorldState]) -> None:
    print("\n## Sanity Checks (library defaults)")
    print(
        f"Defaults: branching_factor={DEFAULT_BRANCHING_FACTOR}, "
        f"leaf_bucket_size={DEFAULT_LEAF_BUCKET_SIZE}, "
        f"resolution_order={RESOLUTION_ORDER}, epoch_size_ms={EPOCH_SIZE_MS}"
    )

    # 1. Identical-state check
    tree_a = HilbertMerkleTree.from_states(
        base_states,
        branching_factor=DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size=DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )
    tree_b = HilbertMerkleTree.from_states(
        base_states,
        branching_factor=DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size=DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )
    ident_delta = sync_diff(tree_a, tree_b)
    assert ident_delta.stats.root_matched is True
    assert ident_delta.stats.payload_bytes == 0
    assert ident_delta.stats.rounds == 1
    assert len(tree_a.root_hash) == 32
    assert tree_a.root_hash == tree_b.root_hash
    print(
        f"- Identical sync: root_matched={ident_delta.stats.root_matched}, "
        f"rounds={ident_delta.stats.rounds}, "
        f"control_bytes={ident_delta.stats.control_bytes}, "
        f"payload_bytes={ident_delta.stats.payload_bytes}, "
        f"elapsed_ms={ident_delta.stats.elapsed_ms:.3f}"
    )

    # 2. Bidirectional 5+5 sync (including 1 overlapping conflict ID)
    a_indices = (400, 2400, 4400, 6400, 8400)
    b_indices = (400, 1400, 3400, 5400, 7400)  # obj-000400 conflicts with Robot A
    b_coords = (
        (0.77, 0.22, 0.33),
        (0.31, 0.64, 0.19),
        (0.66, 0.41, 0.72),
        (0.25, 0.89, 0.55),
        (0.83, 0.37, 0.44),
    )
    states_a = _apply_moves(
        base_states, a_indices, MOVED_COORDS, time_delta_ms=150, robot_tag="robot_a"
    )
    states_b = _apply_moves(
        base_states, b_indices, b_coords, time_delta_ms=300, robot_tag="robot_b"
    )
    t_a = HilbertMerkleTree.from_states(
        states_a,
        branching_factor=DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size=DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )
    t_b = HilbertMerkleTree.from_states(
        states_b,
        branching_factor=DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size=DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )
    d_a2b, d_b2a = sync_bidirectional(t_a, t_b)
    merged_a = apply_delta(
        states_a, d_b2a, resolution_order=RESOLUTION_ORDER, epoch_size_ms=EPOCH_SIZE_MS
    )
    merged_b = apply_delta(
        states_b, d_a2b, resolution_order=RESOLUTION_ORDER, epoch_size_ms=EPOCH_SIZE_MS
    )
    after_a = HilbertMerkleTree.from_states(
        merged_a,
        branching_factor=DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size=DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )
    after_b = HilbertMerkleTree.from_states(
        merged_b,
        branching_factor=DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size=DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order=RESOLUTION_ORDER,
        epoch_size_ms=EPOCH_SIZE_MS,
    )
    assert after_a.root_hash == after_b.root_hash
    assert after_a.size == after_b.size == NUM_STATES
    conflict_a = next(s for s in merged_a if s.id == "obj-000400")
    assert conflict_a.metadata["robot"] == "robot_b"
    print(
        f"- Bidirectional 5+5 sync: rounds={d_a2b.stats.rounds}, "
        f"control_bytes={d_a2b.stats.control_bytes:,}, "
        f"payload_A->B={d_a2b.stats.payload_bytes:,}B ({d_a2b.stats.states_transferred} states), "
        f"payload_B->A={d_b2a.stats.payload_bytes:,}B ({d_b2a.stats.states_transferred} states), "
        f"elapsed_ms={d_a2b.stats.elapsed_ms:.3f}, "
        f"converged_root={after_a.root_hex()[:16]}..."
    )


def main() -> None:
    print("# Hilbert-Range Merkle Sync Parameter Sweep")
    print(
        f"\nWorkload: {NUM_STATES:,} WorldStates, {VECTOR_DIM}-d float vectors, "
        f"{NUM_EPOCHS} epochs (epoch_size_ms={EPOCH_SIZE_MS}), "
        f"resolution_order={RESOLUTION_ORDER}, 5 moved objects across distinct "
        f"spatial/temporal locations (seed={SEED})."
    )
    print(
        f"Repeats: build_ms averaged over {BUILD_REPEATS} runs, "
        f"sync_ms averaged over {SYNC_REPEATS} runs.\n"
    )

    base_states = _generate_fleet_states()
    # Keep moved objects in 5 distinct epochs (small positive time delta) so we
    # exercise pruning across 5 separate temporal/spatial paths.
    robot_a_states = _apply_moves(
        base_states,
        MOVED_INDICES,
        MOVED_COORDS,
        time_delta_ms=90,
        robot_tag="robot_a",
    )

    results: list[SweepResult] = []
    for bf in BRANCHING_FACTORS:
        for bucket in LEAF_BUCKET_SIZES:
            results.append(
                _run_combo(
                    robot_a_states,
                    base_states,
                    branching_factor=bf,
                    leaf_bucket_size=bucket,
                )
            )

    print("## Sweep Results (all 20 combinations converged to identical 32-byte roots)\n")
    print(_format_markdown_table(results))

    min_bytes = min(results, key=lambda r: (r.total_bytes, r.rounds, r.elapsed_ms))
    min_rounds = min(results, key=lambda r: (r.rounds, r.total_bytes, r.elapsed_ms))
    min_latency = min(results, key=lambda r: (r.elapsed_ms, r.total_bytes, r.rounds))

    # Balanced score: normalize total_bytes, rounds, and elapsed_ms against best observed.
    def _balanced_score(r: SweepResult) -> float:
        return (
            0.55 * (r.total_bytes / min_bytes.total_bytes)
            + 0.30 * (r.rounds / min_rounds.rounds)
            + 0.15 * (r.elapsed_ms / min_latency.elapsed_ms)
        )

    best_balanced = min(results, key=_balanced_score)

    print("\n## Best Configurations & Recommendation")
    print(
        f"- Lowest total_bytes: bf={min_bytes.branching_factor}, "
        f"bucket={min_bytes.leaf_bucket_size} "
        f"({min_bytes.total_bytes:,} B, {min_bytes.rounds} rounds, "
        f"{min_bytes.elapsed_ms:.3f} ms, {min_bytes.bandwidth_reduction_pct:.4f}% reduction)"
    )
    print(
        f"- Lowest rounds:      bf={min_rounds.branching_factor}, "
        f"bucket={min_rounds.leaf_bucket_size} "
        f"({min_rounds.rounds} rounds, {min_rounds.total_bytes:,} B, "
        f"{min_rounds.elapsed_ms:.3f} ms)"
    )
    print(
        f"- Lowest sync_ms:     bf={min_latency.branching_factor}, "
        f"bucket={min_latency.leaf_bucket_size} "
        f"({min_latency.elapsed_ms:.3f} ms, {min_latency.total_bytes:,} B, "
        f"{min_latency.rounds} rounds)"
    )
    print(
        f"- Recommended:        branching_factor={best_balanced.branching_factor}, "
        f"leaf_bucket_size={best_balanced.leaf_bucket_size} "
        f"(total={best_balanced.total_bytes:,} B, control={best_balanced.control_bytes:,} B, "
        f"payload={best_balanced.payload_bytes:,} B, rounds={best_balanced.rounds}, "
        f"height={best_balanced.height}, sync_ms={best_balanced.elapsed_ms:.3f}, "
        f"build_ms={best_balanced.build_ms:.2f}, "
        f"reduction={best_balanced.bandwidth_reduction_pct:.4f}%)"
    )

    control_share = 100.0 * best_balanced.control_bytes / best_balanced.total_bytes
    print(
        f"\nProtocol note: at bf={best_balanced.branching_factor}, "
        f"bucket={best_balanced.leaf_bucket_size}, control overhead is "
        f"{control_share:.1f}% of total bytes transferred "
        f"({best_balanced.control_bytes:,} B control vs "
        f"{best_balanced.payload_bytes:,} B payload across "
        f"{best_balanced.buckets_transferred} dirty bucket transfers)."
    )

    _run_sanity_checks(base_states)


if __name__ == "__main__":
    main()
