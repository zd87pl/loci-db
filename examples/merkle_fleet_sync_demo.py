#!/usr/bin/env python3
"""Fleet Merkle sync demo — Robot A and Robot B synchronizing 10,000 4D WorldStates.

Demonstrates three scenarios using Loci's default Hilbert-Range Merkle Sync
parameters (no Docker, no external services required):

  (a) Identical-state check: verifies matching 32-byte roots, 0 payload bytes, 1 round.
  (b) Unidirectional sync: 5 objects move on Robot A -> synced to Robot B.
  (c) Bidirectional sync: Robot A and Robot B concurrently move/add 5 objects each
      (including an overlapping conflict on the same object ID with different
      timestamps) -> both converge to the exact same 32-byte Merkle root hash.

Run:  uv run python examples/merkle_fleet_sync_demo.py
"""

from __future__ import annotations

import copy
import random

from loci.schema import WorldState
from loci.sync import (
    DEFAULT_BRANCHING_FACTOR,
    DEFAULT_EPOCH_SIZE_MS,
    DEFAULT_LEAF_BUCKET_SIZE,
    DEFAULT_RESOLUTION_ORDER,
    HilbertMerkleTree,
    SyncStats,
    apply_delta,
    sync_bidirectional,
    sync_diff,
)

SEED = 42
NUM_STATES = 10_000
NUM_EPOCHS = 20
VECTOR_DIM = 128
BASE_TIMESTAMP_MS = 1_700_000_000_000


def _build_shared_fleet(n: int = NUM_STATES) -> list[WorldState]:
    """Create a deterministic 10,000-state 4D fleet world shared by both robots."""
    rng = random.Random(SEED)
    per_epoch = n // NUM_EPOCHS
    states: list[WorldState] = []
    for i in range(n):
        ep_idx = min(i // per_epoch, NUM_EPOCHS - 1)
        offset_ms = rng.randrange(0, DEFAULT_EPOCH_SIZE_MS - 1_000)
        states.append(
            WorldState(
                x=rng.random(),
                y=rng.random(),
                z=rng.random(),
                timestamp_ms=BASE_TIMESTAMP_MS + ep_idx * DEFAULT_EPOCH_SIZE_MS + offset_ms,
                vector=[round(rng.gauss(0.0, 1.0), 6) for _ in range(VECTOR_DIM)],
                scene_id=f"warehouse_zone_{ep_idx % 4}",
                scale_level="patch",
                confidence=round(0.75 + 0.25 * rng.random(), 4),
                metadata={"source": "shared_map", "seq": i},
                id=f"obj-{i:06d}",
            )
        )
    return states


def _build_tree(states: list[WorldState]) -> HilbertMerkleTree:
    return HilbertMerkleTree.from_states(
        states,
        branching_factor=DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size=DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order=DEFAULT_RESOLUTION_ORDER,
        epoch_size_ms=DEFAULT_EPOCH_SIZE_MS,
    )


def _move_object(
    states: list[WorldState],
    index: int,
    *,
    x: float,
    y: float,
    z: float,
    dt_ms: int,
    source: str,
) -> None:
    updated = copy.deepcopy(states[index])
    updated.x = x
    updated.y = y
    updated.z = z
    updated.timestamp_ms += dt_ms
    updated.metadata["source"] = source
    states[index] = updated


def _new_object(
    obj_id: str,
    *,
    x: float,
    y: float,
    z: float,
    timestamp_ms: int,
    source: str,
    seed: int,
) -> WorldState:
    rng = random.Random(seed)
    return WorldState(
        x=x,
        y=y,
        z=z,
        timestamp_ms=timestamp_ms,
        vector=[round(rng.gauss(0.0, 1.0), 6) for _ in range(VECTOR_DIM)],
        scene_id="warehouse_zone_new",
        scale_level="patch",
        confidence=0.98,
        metadata={"source": source, "new": True},
        id=obj_id,
    )


def _print_stats(label: str, stats: SyncStats) -> None:
    print(f"  {label}:")
    print(f"    Rounds:              {stats.rounds}")
    print(f"    Control bytes:       {stats.control_bytes:,} B")
    print(f"    Payload bytes:       {stats.payload_bytes:,} B")
    print(f"    Total bytes:         {stats.total_bytes:,} B")
    print(f"    Full-sync baseline:  {stats.full_sync_bytes:,} B")
    print(f"    Bandwidth reduction: {stats.bandwidth_reduction_pct:.4f}%")
    print(f"    States transferred:  {stats.states_transferred}")
    print(f"    Nodes compared:      {stats.nodes_compared}")
    print(f"    Buckets transferred: {stats.buckets_transferred}")
    print(f"    Sync latency:        {stats.elapsed_ms:.3f} ms")


def scenario_identical(shared_states: list[WorldState]) -> None:
    print("\n(a) Identical-state check")
    tree_a = _build_tree(shared_states)
    tree_b = _build_tree(shared_states)
    delta = sync_diff(tree_a, tree_b)

    assert len(tree_a.root_hash) == 32
    assert tree_a.root_hash == tree_b.root_hash
    assert delta.stats.root_matched is True
    assert delta.stats.payload_bytes == 0
    assert delta.stats.rounds == 1
    assert delta.states == []

    print(f"  Root hash (A == B):  {tree_a.root_hex()}")
    print(f"  Root matched:        {delta.stats.root_matched}")
    print(f"  Rounds:              {delta.stats.rounds}")
    print(f"  Control bytes:       {delta.stats.control_bytes:,} B")
    print(f"  Payload bytes:       {delta.stats.payload_bytes:,} B")


def scenario_unidirectional(shared_states: list[WorldState]) -> None:
    print("\n(b) Unidirectional sync (5 objects moved on Robot A -> Robot B)")
    robot_a = list(shared_states)
    robot_b = list(shared_states)

    moves = (
        (400, 0.05, 0.92, 0.12),
        (2400, 0.88, 0.11, 0.79),
        (4400, 0.14, 0.17, 0.93),
        (6400, 0.91, 0.85, 0.21),
        (8400, 0.52, 0.08, 0.87),
    )
    for idx, x, y, z in moves:
        _move_object(robot_a, idx, x=x, y=y, z=z, dt_ms=250, source="robot_a")

    tree_a = _build_tree(robot_a)
    tree_b_before = _build_tree(robot_b)
    assert tree_a.root_hash != tree_b_before.root_hash

    delta = sync_diff(tree_a, tree_b_before, direction="local_to_remote", include_removals=True)
    robot_b_after = apply_delta(robot_b, delta, conflict_key="id")
    tree_b_after = _build_tree(robot_b_after)

    assert len(tree_a.root_hash) == 32
    assert len(tree_b_after.root_hash) == 32
    assert tree_a.root_hash == tree_b_after.root_hash
    assert tree_b_after.size == tree_a.size == NUM_STATES

    print(f"  Root A:              {tree_a.root_hex()[:24]}...")
    print(f"  Root B (before):     {tree_b_before.root_hex()[:24]}...")
    _print_stats("Delta A -> B", delta.stats)
    print(f"  Root B (after):      {tree_b_after.root_hex()[:24]}... (EXACT MATCH)")


def scenario_bidirectional(shared_states: list[WorldState]) -> None:
    print("\n(c) Bidirectional sync (Robot A: 3 moved + 2 added | Robot B: 3 moved + 2 added)")
    print("    Includes overlapping conflict on 'obj-000400' (Robot B timestamp is newer).")
    robot_a = list(shared_states)
    robot_b = list(shared_states)

    # Robot A: moves obj-000400 (+150ms), obj-002400, obj-004400 + adds 2 new observations
    _move_object(robot_a, 400, x=0.10, y=0.90, z=0.15, dt_ms=150, source="robot_a")
    _move_object(robot_a, 2400, x=0.85, y=0.15, z=0.75, dt_ms=200, source="robot_a")
    _move_object(robot_a, 4400, x=0.20, y=0.22, z=0.88, dt_ms=250, source="robot_a")
    robot_a.append(
        _new_object(
            "robot-a-new-001",
            x=0.33,
            y=0.44,
            z=0.55,
            timestamp_ms=BASE_TIMESTAMP_MS + 21 * DEFAULT_EPOCH_SIZE_MS + 100,
            source="robot_a",
            seed=1001,
        )
    )
    robot_a.append(
        _new_object(
            "robot-a-new-002",
            x=0.62,
            y=0.28,
            z=0.91,
            timestamp_ms=BASE_TIMESTAMP_MS + 21 * DEFAULT_EPOCH_SIZE_MS + 400,
            source="robot_a",
            seed=1002,
        )
    )

    # Robot B: conflicts on obj-000400 (+500ms, newer!), moves obj-001400, obj-003400 + adds 2 new
    _move_object(robot_b, 400, x=0.77, y=0.22, z=0.33, dt_ms=500, source="robot_b")
    _move_object(robot_b, 1400, x=0.31, y=0.64, z=0.19, dt_ms=300, source="robot_b")
    _move_object(robot_b, 3400, x=0.66, y=0.41, z=0.72, dt_ms=350, source="robot_b")
    robot_b.append(
        _new_object(
            "robot-b-new-001",
            x=0.48,
            y=0.73,
            z=0.26,
            timestamp_ms=BASE_TIMESTAMP_MS + 22 * DEFAULT_EPOCH_SIZE_MS + 200,
            source="robot_b",
            seed=2001,
        )
    )
    robot_b.append(
        _new_object(
            "robot-b-new-002",
            x=0.19,
            y=0.58,
            z=0.84,
            timestamp_ms=BASE_TIMESTAMP_MS + 22 * DEFAULT_EPOCH_SIZE_MS + 600,
            source="robot_b",
            seed=2002,
        )
    )

    tree_a_before = _build_tree(robot_a)
    tree_b_before = _build_tree(robot_b)
    assert tree_a_before.root_hash != tree_b_before.root_hash

    delta_a_to_b, delta_b_to_a = sync_bidirectional(tree_a_before, tree_b_before)
    robot_a_after = apply_delta(robot_a, delta_b_to_a, conflict_key="id")
    robot_b_after = apply_delta(robot_b, delta_a_to_b, conflict_key="id")

    tree_a_after = _build_tree(robot_a_after)
    tree_b_after = _build_tree(robot_b_after)

    assert len(tree_a_after.root_hash) == 32
    assert tree_a_after.root_hash == tree_b_after.root_hash
    assert tree_a_after.size == tree_b_after.size == NUM_STATES + 4

    winner_a = next(s for s in robot_a_after if s.id == "obj-000400")
    winner_b = next(s for s in robot_b_after if s.id == "obj-000400")
    assert winner_a.metadata["source"] == winner_b.metadata["source"] == "robot_b"
    assert winner_a.timestamp_ms == winner_b.timestamp_ms

    _print_stats("Delta A -> B", delta_a_to_b.stats)
    _print_stats("Delta B -> A", delta_b_to_a.stats)
    print(
        f"  Conflict winner:     obj-000400 -> {winner_a.metadata['source']} "
        f"(t={winner_a.timestamp_ms})"
    )
    print(f"  Final state count:   A={tree_a_after.size:,}, B={tree_b_after.size:,} (EXACT MATCH)")
    print(f"  Final root hash:     {tree_a_after.root_hex()} (EXACT MATCH)")


def main() -> None:
    print("Hilbert-Range Merkle Fleet Sync Demo")
    print("=" * 60)
    print(
        f"Config: branching_factor={DEFAULT_BRANCHING_FACTOR}, "
        f"leaf_bucket_size={DEFAULT_LEAF_BUCKET_SIZE}, "
        f"resolution_order={DEFAULT_RESOLUTION_ORDER}, "
        f"epoch_size_ms={DEFAULT_EPOCH_SIZE_MS}"
    )
    print(f"Dataset: {NUM_STATES:,} WorldStates, {VECTOR_DIM}-d embeddings, {NUM_EPOCHS} epochs")

    shared_states = _build_shared_fleet()
    scenario_identical(shared_states)
    scenario_unidirectional(shared_states)
    scenario_bidirectional(shared_states)


if __name__ == "__main__":
    main()
