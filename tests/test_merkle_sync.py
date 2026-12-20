"""Unit and integration tests for Hilbert-Range Merkle Sync."""

from __future__ import annotations

import copy
import hashlib
import random
import uuid

import pytest

import loci
import loci.sync as loci_sync
from loci.local_client import LocalLociClient
from loci.schema import WorldState
from loci.sync import (
    CONTENT_DOMAIN,
    DEFAULT_BRANCHING_FACTOR,
    DEFAULT_EPOCH_SIZE_MS,
    DEFAULT_LEAF_BUCKET_SIZE,
    DEFAULT_RESOLUTION_ORDER,
    EMPTY_DOMAIN,
    EMPTY_ROOT_HASH,
    LEAF_DOMAIN,
    NODE_DOMAIN,
    HilbertMerkleTree,
    SyncDelta,
    SyncStats,
    apply_delta,
    canonical_state_bytes,
    hilbert_key_for_state,
    serialize_state,
    state_content_hash,
    sync_bidirectional,
    sync_diff,
)
from loci.sync.merkle import _batch_hilbert_keys, _InternalNode, _LeafNode

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state(
    idx: int,
    rng: random.Random | None = None,
    *,
    dim: int = 8,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    timestamp_ms: int | None = None,
    scene_id: str | None = None,
    scale_level: str = "patch",
    confidence: float = 0.9,
    metadata: dict | None = None,
    state_id: str | None = None,
    vector: list[float] | None = None,
    prev_state_id: str | None = None,
    next_state_id: str | None = None,
) -> WorldState:
    r = rng if rng is not None else random.Random(idx + 1000)
    return WorldState(
        x=r.random() if x is None else x,
        y=r.random() if y is None else y,
        z=r.random() if z is None else z,
        timestamp_ms=(1_700_000_000_000 + idx * 100) if timestamp_ms is None else timestamp_ms,
        vector=[r.gauss(0.0, 1.0) for _ in range(dim)] if vector is None else vector,
        scene_id=f"scene-{idx % 4}" if scene_id is None else scene_id,
        scale_level=scale_level,
        confidence=confidence,
        metadata={"idx": idx} if metadata is None else metadata,
        prev_state_id=prev_state_id,
        next_state_id=next_state_id,
        id=f"state-{idx:06d}" if state_id is None else state_id,
    )


def _generate_states(n: int, *, seed: int = 42, dim: int = 8, base_ts: int = 1_700_000_000_000):
    rng = random.Random(seed)
    return [
        _make_state(
            i,
            rng,
            dim=dim,
            timestamp_ms=base_ts + i * 20,
        )
        for i in range(n)
    ]


def _move_state(
    state: WorldState,
    rng: random.Random,
    *,
    ts_delta: int = 10_000,
) -> WorldState:
    moved = copy.deepcopy(state)
    moved.x = (state.x + 0.37 + rng.uniform(0.05, 0.15)) % 1.0
    moved.y = (state.y + 0.41 + rng.uniform(0.05, 0.15)) % 1.0
    moved.z = (state.z + 0.29 + rng.uniform(0.05, 0.15)) % 1.0
    moved.timestamp_ms = state.timestamp_ms + ts_delta
    moved.metadata = {**state.metadata, "moved": True}
    return moved


def _state_ids(states: list[WorldState]) -> set[str]:
    return {s.id for s in states}


# ---------------------------------------------------------------------------
# 1. Public exports, constants & identical stores
# ---------------------------------------------------------------------------


class TestExportsAndIdenticalStores:
    def test_public_exports(self) -> None:
        for name in (
            "HilbertMerkleTree",
            "SyncDelta",
            "SyncStats",
            "apply_delta",
            "sync_bidirectional",
            "sync_diff",
        ):
            assert hasattr(loci, name)
            assert name in loci.__all__
            assert hasattr(loci_sync, name)
            assert name in loci_sync.__all__

        assert len({LEAF_DOMAIN, NODE_DOMAIN, EMPTY_DOMAIN, CONTENT_DOMAIN}) == 4
        assert hashlib.sha256(EMPTY_DOMAIN).digest() == EMPTY_ROOT_HASH
        assert len(EMPTY_ROOT_HASH) == 32
        assert DEFAULT_BRANCHING_FACTOR >= 2
        assert DEFAULT_LEAF_BUCKET_SIZE >= 1
        assert DEFAULT_RESOLUTION_ORDER >= 1
        assert DEFAULT_EPOCH_SIZE_MS > 0

    @pytest.mark.parametrize("direction", ["local_to_remote", "remote_to_local"])
    def test_identical_stores_fast_path(self, direction: str) -> None:
        states = _generate_states(200, seed=7)
        tree_a = HilbertMerkleTree.from_states(states)
        tree_b = HilbertMerkleTree.from_states(list(reversed(states)))

        assert tree_a.root_hash == tree_b.root_hash
        assert len(tree_a.root_hash) == 32
        assert tree_a.root_hex() == tree_b.root_hex()
        assert tree_a.size == 200

        delta = sync_diff(tree_a, tree_b, direction=direction, include_removals=True)
        assert isinstance(delta, SyncDelta)
        assert isinstance(delta.stats, SyncStats)
        assert delta.direction == direction
        assert delta.source_root == tree_a.root_hash
        assert delta.target_root == tree_b.root_hash
        assert tuple(delta.states) == ()
        assert delta.removed_ids == []
        assert delta.stats.root_matched is True
        assert delta.stats.rounds == 1
        assert delta.stats.control_bytes == 64
        assert delta.stats.payload_bytes == 0
        assert delta.stats.total_bytes == 64
        assert delta.stats.states_transferred == 0
        assert delta.stats.nodes_compared == 1
        assert delta.stats.buckets_transferred == 0
        assert delta.stats.full_sync_bytes > 0
        assert 0.0 < delta.stats.bandwidth_reduction_pct < 100.0


# ---------------------------------------------------------------------------
# 2. Insertion-order independence, determinism & domain separation
# ---------------------------------------------------------------------------


class TestDeterminismAndDomainSeparation:
    def test_shuffled_permutations_identical_root_and_order(self) -> None:
        base = _generate_states(300, seed=123)
        ref = HilbertMerkleTree.from_states(base)
        ref_digests = [leaf.digest for leaf in ref.leaves()]

        for perm_seed in (1, 2, 3, 4, 5):
            shuffled = list(base)
            random.Random(perm_seed).shuffle(shuffled)
            tree = HilbertMerkleTree.from_states(shuffled)
            assert tree.root_hash == ref.root_hash
            assert len(tree.root_hash) == 32
            assert [leaf.digest for leaf in tree.leaves()] == ref_digests
            assert [s.id for s in tree.states()] == [s.id for s in ref.states()]

    def test_domain_separation_and_hash_lengths(self) -> None:
        empty_tree = HilbertMerkleTree.from_states([])
        one_state = _make_state(0, x=0.25, y=0.5, z=0.75)
        single_tree = HilbertMerkleTree.from_states([one_state])
        multi_tree = HilbertMerkleTree.from_states(
            _generate_states(100, seed=9), leaf_bucket_size=4
        )

        assert len(empty_tree.root_hash) == 32
        assert len(single_tree.root_hash) == 32
        assert len(multi_tree.root_hash) == 32
        assert empty_tree.root_hash != single_tree.root_hash
        assert single_tree.root_hash != multi_tree.root_hash
        assert len(state_content_hash(one_state)) == 32

        # Every leaf and internal node digest must be 32 bytes.
        for leaf in multi_tree.leaves():
            assert len(leaf.digest) == 32
            assert len(leaf.content_hash) == 32

        stack = [multi_tree._root]
        saw_internal = False
        saw_leaf = False
        while stack:
            node = stack.pop()
            assert node is not None
            assert len(node.digest) == 32
            if isinstance(node, _InternalNode):
                saw_internal = True
                stack.extend(node.children.values())
            elif isinstance(node, _LeafNode):
                saw_leaf = True
        assert saw_internal and saw_leaf

        # Single-state root differs from EMPTY_ROOT_HASH and content hash due to domain tags.
        assert single_tree.root_hash != state_content_hash(one_state)
        assert single_tree.root_hash != EMPTY_ROOT_HASH

    def test_content_hash_ignores_id_and_causal_links_and_meta_key_order(self) -> None:
        s1 = _make_state(
            1,
            state_id="id-a",
            prev_state_id="prev-1",
            next_state_id="next-1",
            metadata={"b": 2, "a": 1},
        )
        s2 = _make_state(
            1,
            state_id="id-b",
            prev_state_id="prev-9",
            next_state_id=None,
            metadata={"a": 1, "b": 2},
        )
        assert canonical_state_bytes(s1) == canonical_state_bytes(s2)
        assert state_content_hash(s1) == state_content_hash(s2)
        # Wire serialization includes IDs and causal links.
        assert serialize_state(s1) != serialize_state(s2)
        # Tree leaf digests include state_id so differing IDs yield differing roots.
        assert (
            HilbertMerkleTree.from_states([s1]).root_hash
            != HilbertMerkleTree.from_states([s2]).root_hash
        )

    @pytest.mark.parametrize("resolution_order", [4, 8, 12, 16])
    def test_batch_and_single_hilbert_key_parity(self, resolution_order: int) -> None:
        states = _generate_states(64, seed=55)
        batch_keys = _batch_hilbert_keys(
            states,
            resolution_order=resolution_order,
            epoch_size_ms=DEFAULT_EPOCH_SIZE_MS,
        )
        single_keys = [
            hilbert_key_for_state(
                s,
                resolution_order=resolution_order,
                epoch_size_ms=DEFAULT_EPOCH_SIZE_MS,
            )
            for s in states
        ]
        assert batch_keys == single_keys

    def test_epoch_stability_and_large_timestamp_fallback(self) -> None:
        early = _make_state(1, timestamp_ms=1_700_000_001_000)
        hk_before = hilbert_key_for_state(early)
        tree_before = HilbertMerkleTree.from_states([early])

        far_future = _make_state(2, timestamp_ms=1_900_000_000_000)
        tree_after = HilbertMerkleTree.from_states([early, far_future])
        early_leaf = next(leaf for leaf in tree_after.leaves() if leaf.state_id == early.id)
        assert early_leaf.hilbert_key == hk_before
        assert early_leaf.digest == tree_before.leaves()[0].digest

        huge_ts_state = _make_state(3, timestamp_ms=(1 << 64) + 12345)
        hk_single = hilbert_key_for_state(huge_ts_state)
        hk_batch = _batch_hilbert_keys(
            [huge_ts_state],
            resolution_order=DEFAULT_RESOLUTION_ORDER,
            epoch_size_ms=DEFAULT_EPOCH_SIZE_MS,
        )
        assert hk_batch == [hk_single]


# ---------------------------------------------------------------------------
# 3. Partial overlap & bandwidth reduction
# ---------------------------------------------------------------------------


class TestPartialOverlap:
    def test_10k_states_5_moved_high_bandwidth_reduction(self) -> None:
        base_states = _generate_states(10_000, seed=101, dim=16)
        rng = random.Random(202)
        moved_indices = sorted(rng.sample(range(len(base_states)), 5))
        updated_states = list(base_states)
        for idx in moved_indices:
            updated_states[idx] = _move_state(base_states[idx], rng)

        source_tree = HilbertMerkleTree.from_states(updated_states)
        target_tree = HilbertMerkleTree.from_states(base_states)

        delta = sync_diff(source_tree, target_tree, include_removals=True)
        assert delta.stats.root_matched is False
        assert delta.stats.states_transferred == 5
        assert {s.id for s in delta.states} == {base_states[i].id for i in moved_indices}
        assert delta.removed_ids == []
        assert delta.stats.total_bytes == delta.stats.control_bytes + delta.stats.payload_bytes
        assert delta.stats.bandwidth_reduction_pct > 99.0
        assert delta.stats.rounds <= source_tree.height + 3

        merged = apply_delta(base_states, delta)
        merged_tree = HilbertMerkleTree.from_states(merged)
        assert merged_tree.root_hash == source_tree.root_hash
        assert merged_tree.size == 10_000

    @pytest.mark.parametrize("direction", ["local_to_remote", "remote_to_local"])
    def test_empty_to_populated_and_populated_to_empty(self, direction: str) -> None:
        populated_states = _generate_states(50, seed=17)
        empty_tree = HilbertMerkleTree.from_states([])
        pop_tree = HilbertMerkleTree.from_states(populated_states)

        if direction == "local_to_remote":
            # Populated -> empty (adds all)
            delta_add = sync_diff(pop_tree, empty_tree, direction=direction, include_removals=True)
            assert delta_add.stats.states_transferred == 50
            assert delta_add.removed_ids == []
            assert (
                HilbertMerkleTree.from_states(apply_delta([], delta_add)).root_hash
                == pop_tree.root_hash
            )

            # Empty -> populated (removes all when include_removals=True)
            delta_del = sync_diff(empty_tree, pop_tree, direction=direction, include_removals=True)
            assert delta_del.stats.states_transferred == 0
            assert set(delta_del.removed_ids) == _state_ids(populated_states)
            assert (
                HilbertMerkleTree.from_states(apply_delta(populated_states, delta_del)).root_hash
                == EMPTY_ROOT_HASH
            )
        else:
            # Empty local, populated remote -> remote_to_local adds all
            delta_add = sync_diff(empty_tree, pop_tree, direction=direction, include_removals=True)
            assert delta_add.stats.states_transferred == 50
            assert delta_add.removed_ids == []
            assert (
                HilbertMerkleTree.from_states(apply_delta([], delta_add)).root_hash
                == pop_tree.root_hash
            )

            # Populated local, empty remote -> remote_to_local removes all
            delta_del = sync_diff(pop_tree, empty_tree, direction=direction, include_removals=True)
            assert delta_del.stats.states_transferred == 0
            assert set(delta_del.removed_ids) == _state_ids(populated_states)
            assert (
                HilbertMerkleTree.from_states(apply_delta(populated_states, delta_del)).root_hash
                == EMPTY_ROOT_HASH
            )

    def test_completely_disjoint_key_ranges(self) -> None:
        states_a = [
            _make_state(i, x=0.05 + i * 0.005, y=0.05, z=0.05, timestamp_ms=1_000_000 + i * 10)
            for i in range(40)
        ]
        states_b = [
            _make_state(
                100 + i,
                x=0.95 - i * 0.005,
                y=0.95,
                z=0.95,
                timestamp_ms=9_000_000 + i * 10,
            )
            for i in range(40)
        ]
        tree_a = HilbertMerkleTree.from_states(states_a)
        tree_b = HilbertMerkleTree.from_states(states_b)

        delta_a2b = sync_diff(tree_a, tree_b, include_removals=True)
        assert delta_a2b.stats.states_transferred == 40
        assert set(delta_a2b.removed_ids) == _state_ids(states_b)
        converged = apply_delta(states_b, delta_a2b)
        assert HilbertMerkleTree.from_states(converged).root_hash == tree_a.root_hash

        # Without removals, both disjoint ranges union cleanly.
        delta_merge = sync_diff(tree_a, tree_b, include_removals=False)
        assert delta_merge.removed_ids == []
        union = apply_delta(states_b, delta_merge)
        assert len(union) == 80
        assert _state_ids(union) == _state_ids(states_a) | _state_ids(states_b)

    def test_include_removals_preserves_moved_objects(self) -> None:
        base = _generate_states(80, seed=33)
        rng = random.Random(44)
        source_states = list(base)

        removed = source_states.pop(10)
        removed2 = source_states.pop(20)
        moved_orig = source_states[5]
        moved_new = _move_state(moved_orig, rng)
        source_states[5] = moved_new
        added = _make_state(999, rng)
        source_states.append(added)

        src_tree = HilbertMerkleTree.from_states(source_states)
        dst_tree = HilbertMerkleTree.from_states(base)

        delta = sync_diff(src_tree, dst_tree, include_removals=True)
        assert {s.id for s in delta.states} == {moved_new.id, added.id}
        assert set(delta.removed_ids) == {removed.id, removed2.id}
        assert moved_new.id not in delta.removed_ids

        no_rem = sync_diff(src_tree, dst_tree, include_removals=False)
        assert no_rem.removed_ids == []

        merged = apply_delta(base, delta)
        assert HilbertMerkleTree.from_states(merged).root_hash == src_tree.root_hash
        assert moved_new.id in _state_ids(merged)
        assert removed.id not in _state_ids(merged)
        assert removed2.id not in _state_ids(merged)

    def test_remote_to_local_direction(self) -> None:
        shared = _generate_states(40, seed=71)
        only_local = _make_state(501)
        only_remote = _make_state(502)

        local_tree = HilbertMerkleTree.from_states([*shared, only_local])
        remote_tree = HilbertMerkleTree.from_states([*shared, only_remote])

        delta = sync_diff(
            local_tree,
            remote_tree,
            direction="remote_to_local",
            include_removals=True,
        )
        assert delta.direction == "remote_to_local"
        assert delta.source_root == remote_tree.root_hash
        assert delta.target_root == local_tree.root_hash
        assert [s.id for s in delta.states] == [only_remote.id]
        assert delta.removed_ids == [only_local.id]

        updated_local = apply_delta([*shared, only_local], delta)
        assert HilbertMerkleTree.from_states(updated_local).root_hash == remote_tree.root_hash


# ---------------------------------------------------------------------------
# 4. Bidirectional sync convergence
# ---------------------------------------------------------------------------


class TestBidirectionalSync:
    def test_disjoint_additions_and_moves_converge(self) -> None:
        shared = _generate_states(200, seed=80)
        rng_a = random.Random(81)
        rng_b = random.Random(82)

        robot_a = list(shared)
        robot_b = list(shared)

        # Robot A adds 5 states and moves indices 0, 1, 2
        for i in range(5):
            robot_a.append(_make_state(1000 + i, rng_a))
        for idx in (0, 1, 2):
            robot_a[idx] = _move_state(robot_a[idx], rng_a, ts_delta=5_000)

        # Robot B adds 4 states and moves indices 50, 51
        for i in range(4):
            robot_b.append(_make_state(2000 + i, rng_b))
        for idx in (50, 51):
            robot_b[idx] = _move_state(robot_b[idx], rng_b, ts_delta=7_000)

        tree_a = HilbertMerkleTree.from_states(robot_a)
        tree_b = HilbertMerkleTree.from_states(robot_b)
        d_a2b, d_b2a = sync_bidirectional(tree_a, tree_b)

        assert d_a2b.direction == "local_to_remote"
        assert d_b2a.direction == "remote_to_local"
        # A-only leaves: 5 added + 3 moved + 2 stale versions of B's moved objects (50, 51)
        # B-only leaves: 4 added + 2 moved + 3 stale versions of A's moved objects (0, 1, 2)
        assert d_a2b.stats.states_transferred == 10
        assert d_b2a.stats.states_transferred == 9

        merged_a = apply_delta(robot_a, d_b2a)
        merged_b = apply_delta(robot_b, d_a2b)

        final_tree_a = HilbertMerkleTree.from_states(merged_a)
        final_tree_b = HilbertMerkleTree.from_states(merged_b)
        assert final_tree_a.root_hash == final_tree_b.root_hash
        assert final_tree_a.size == 209
        assert _state_ids(merged_a) == _state_ids(merged_b)

    def test_overlapping_conflicting_edits_newer_timestamp_wins(self) -> None:
        shared = _generate_states(50, seed=90)
        robot_a = list(shared)
        robot_b = list(shared)

        # Object 5: A is newer -> A wins
        edit_a_newer = copy.deepcopy(shared[5])
        edit_a_newer.x = 0.88
        edit_a_newer.timestamp_ms += 9_000
        edit_a_newer.metadata = {"writer": "A"}
        edit_b_older = copy.deepcopy(shared[5])
        edit_b_older.x = 0.11
        edit_b_older.timestamp_ms += 2_000
        edit_b_older.metadata = {"writer": "B"}
        robot_a[5] = edit_a_newer
        robot_b[5] = edit_b_older

        # Object 12: B is newer -> B wins
        edit_a_old = copy.deepcopy(shared[12])
        edit_a_old.y = 0.12
        edit_a_old.timestamp_ms += 1_000
        edit_a_old.metadata = {"writer": "A"}
        edit_b_new = copy.deepcopy(shared[12])
        edit_b_new.y = 0.91
        edit_b_new.timestamp_ms += 15_000
        edit_b_new.metadata = {"writer": "B"}
        robot_a[12] = edit_a_old
        robot_b[12] = edit_b_new

        d_a2b, d_b2a = sync_bidirectional(
            HilbertMerkleTree.from_states(robot_a),
            HilbertMerkleTree.from_states(robot_b),
        )
        merged_a = apply_delta(robot_a, d_b2a)
        merged_b = apply_delta(robot_b, d_a2b)

        root_a = HilbertMerkleTree.from_states(merged_a).root_hash
        root_b = HilbertMerkleTree.from_states(merged_b).root_hash
        assert root_a == root_b

        by_id_a = {s.id: s for s in merged_a}
        assert by_id_a[shared[5].id].metadata == {"writer": "A"}
        assert by_id_a[shared[12].id].metadata == {"writer": "B"}

    def test_apply_order_independence(self) -> None:
        base = _generate_states(30, seed=95)
        d1_state_a = _make_state(700, timestamp_ms=1_700_000_500_000)
        d1_conflict = copy.deepcopy(base[3])
        d1_conflict.timestamp_ms += 5_000
        d1_conflict.metadata = {"source": "d1"}

        d2_state_b = _make_state(701, timestamp_ms=1_700_000_600_000)
        d2_conflict = copy.deepcopy(base[3])
        d2_conflict.timestamp_ms += 8_000
        d2_conflict.metadata = {"source": "d2"}

        d1 = SyncDelta(
            states=[d1_state_a, d1_conflict],
            removed_ids=[],
            source_root=EMPTY_ROOT_HASH,
            target_root=EMPTY_ROOT_HASH,
            direction="local_to_remote",
            stats=SyncStats(1, 0, 0, 0, 2, 0, 0.0, 0.0, 1, 0, False),
        )
        d2 = SyncDelta(
            states=[d2_state_b, d2_conflict],
            removed_ids=[],
            source_root=EMPTY_ROOT_HASH,
            target_root=EMPTY_ROOT_HASH,
            direction="local_to_remote",
            stats=SyncStats(1, 0, 0, 0, 2, 0, 0.0, 0.0, 1, 0, False),
        )

        order_12 = apply_delta(apply_delta(base, d1), d2)
        order_21 = apply_delta(apply_delta(base, d2), d1)
        assert (
            HilbertMerkleTree.from_states(order_12).root_hash
            == HilbertMerkleTree.from_states(order_21).root_hash
        )
        assert [s.id for s in order_12] == [s.id for s in order_21]
        assert {s.id: s for s in order_12}[base[3].id].metadata == {"source": "d2"}


# ---------------------------------------------------------------------------
# 5. Conflict resolution determinism & idempotency
# ---------------------------------------------------------------------------


class TestConflictResolutionAndIdempotency:
    def _wrap_delta(
        self, states: list[WorldState], removed_ids: list[str] | None = None
    ) -> SyncDelta:
        return SyncDelta(
            states=states,
            removed_ids=[] if removed_ids is None else removed_ids,
            source_root=EMPTY_ROOT_HASH,
            target_root=EMPTY_ROOT_HASH,
            direction="local_to_remote",
            stats=SyncStats(1, 0, 0, 0, len(states), 0, 0.0, 0.0, 1, 0, False),
        )

    def test_same_timestamp_tie_breaks_by_hilbert_key_both_orders(self) -> None:
        ts = 1_700_000_002_000
        s_a = _make_state(
            1, state_id="same-id", x=0.1, y=0.1, z=0.1, timestamp_ms=ts, vector=[1.0, 0.0]
        )
        s_b = _make_state(
            1, state_id="same-id", x=0.9, y=0.9, z=0.9, timestamp_ms=ts, vector=[1.0, 0.0]
        )
        hk_a = hilbert_key_for_state(s_a)
        hk_b = hilbert_key_for_state(s_b)
        assert hk_a != hk_b
        expected_winner = s_a if hk_a > hk_b else s_b

        res_ab = apply_delta([s_a], self._wrap_delta([s_b]))
        res_ba = apply_delta([s_b], self._wrap_delta([s_a]))
        assert len(res_ab) == len(res_ba) == 1
        assert (res_ab[0].x, res_ab[0].y, res_ab[0].z) == (
            expected_winner.x,
            expected_winner.y,
            expected_winner.z,
        )
        assert (
            HilbertMerkleTree.from_states(res_ab).root_hash
            == HilbertMerkleTree.from_states(res_ba).root_hash
        )

    def test_same_timestamp_and_hilbert_key_tie_breaks_by_content_hash_both_orders(self) -> None:
        ts = 1_700_000_002_000
        s_a = _make_state(
            1,
            state_id="same-id",
            x=0.5,
            y=0.5,
            z=0.5,
            timestamp_ms=ts,
            vector=[1.0, 0.0],
            metadata={"v": "alpha"},
        )
        s_b = _make_state(
            1,
            state_id="same-id",
            x=0.5,
            y=0.5,
            z=0.5,
            timestamp_ms=ts,
            vector=[0.0, 1.0],
            metadata={"v": "beta"},
        )
        assert hilbert_key_for_state(s_a) == hilbert_key_for_state(s_b)
        ch_a = state_content_hash(s_a)
        ch_b = state_content_hash(s_b)
        assert ch_a != ch_b
        expected_winner = s_a if ch_a > ch_b else s_b

        res_ab = apply_delta([s_a], self._wrap_delta([s_b]))
        res_ba = apply_delta([s_b], self._wrap_delta([s_a]))
        assert len(res_ab) == len(res_ba) == 1
        assert res_ab[0].metadata == expected_winner.metadata
        assert res_ba[0].metadata == expected_winner.metadata
        assert (
            HilbertMerkleTree.from_states(res_ab).root_hash
            == HilbertMerkleTree.from_states(res_ba).root_hash
        )

    def test_conflict_key_location_and_custom_key_fn(self) -> None:
        # conflict_key="location" keys on (hilbert_key, scene_id); use same 4D cell
        # (with resolution_order=4, epoch=5000ms -> ~333ms per t-cell) and distinct timestamps.
        s_old = _make_state(
            1,
            state_id="id-old",
            x=0.25,
            y=0.25,
            z=0.25,
            timestamp_ms=1000,
            scene_id="room-1",
            metadata={"track": "t1"},
        )
        s_new = _make_state(
            2,
            state_id="id-new",
            x=0.25,
            y=0.25,
            z=0.25,
            timestamp_ms=1050,
            scene_id="room-1",
            metadata={"track": "t1"},
        )
        s_other_scene = _make_state(
            3,
            state_id="id-other",
            x=0.25,
            y=0.25,
            z=0.25,
            timestamp_ms=1000,
            scene_id="room-2",
            metadata={"track": "t2"},
        )
        assert hilbert_key_for_state(s_old, resolution_order=4) == hilbert_key_for_state(
            s_new, resolution_order=4
        )

        # conflict_key="id" keeps all three distinct IDs.
        by_id = apply_delta(
            [s_old, s_other_scene],
            self._wrap_delta([s_new]),
            conflict_key="id",
            resolution_order=4,
        )
        assert _state_ids(by_id) == {"id-old", "id-new", "id-other"}

        # conflict_key="location" collapses room-1 same-hilbert-key states, keeps newer.
        by_loc = apply_delta(
            [s_old, s_other_scene],
            self._wrap_delta([s_new]),
            conflict_key="location",
            resolution_order=4,
        )
        assert _state_ids(by_loc) == {"id-new", "id-other"}

        # Custom key_fn collapses by track metadata.
        s_moved_same_track = _make_state(
            4,
            state_id="id-track-latest",
            x=0.8,
            y=0.8,
            z=0.8,
            timestamp_ms=3000,
            scene_id="room-9",
            metadata={"track": "t1"},
        )
        by_custom = apply_delta(
            [s_old, s_other_scene],
            self._wrap_delta([s_moved_same_track]),
            key_fn=lambda s: s.metadata["track"],
        )
        assert _state_ids(by_custom) == {"id-track-latest", "id-other"}

    def test_idempotency_and_no_input_mutation(self) -> None:
        base = _generate_states(40, seed=111)
        base_snapshot = copy.deepcopy(base)
        incoming = [_make_state(900), _make_state(901)]
        delta = self._wrap_delta(incoming)

        once = apply_delta(base, delta)
        twice = apply_delta(once, delta)

        assert base == base_snapshot
        assert len(once) == len(twice) == 42
        assert (
            HilbertMerkleTree.from_states(once).root_hash
            == HilbertMerkleTree.from_states(twice).root_hash
        )

    def test_removed_ids_never_override_incoming_same_id(self) -> None:
        orig = _make_state(10, state_id="keep-me", timestamp_ms=1000)
        updated = _make_state(10, state_id="keep-me", x=0.77, timestamp_ms=2000)
        delta = self._wrap_delta([updated], removed_ids=["keep-me"])
        merged = apply_delta([orig], delta)
        assert len(merged) == 1
        assert merged[0].id == "keep-me"
        assert merged[0].x == 0.77

    def test_duplicate_incoming_conflict_key_keeps_single_winner(self) -> None:
        s1 = _make_state(1, state_id="dup", timestamp_ms=1000, x=0.1)
        s2 = _make_state(1, state_id="dup", timestamp_ms=3000, x=0.9)
        s3 = _make_state(1, state_id="dup", timestamp_ms=2000, x=0.5)
        merged = apply_delta([], self._wrap_delta([s1, s2, s3]))
        assert len(merged) == 1
        assert merged[0].timestamp_ms == 3000
        assert merged[0].x == 0.9

    def test_empty_id_falls_back_to_location_conflict_key(self) -> None:
        # Both timestamps fall into the same quantized 4D Hilbert cell at resolution_order=4.
        s1 = _make_state(1, state_id="", x=0.3, y=0.3, z=0.3, timestamp_ms=1000, scene_id="s")
        s2 = _make_state(1, state_id="", x=0.3, y=0.3, z=0.3, timestamp_ms=1050, scene_id="s")
        assert hilbert_key_for_state(s1, resolution_order=4) == hilbert_key_for_state(
            s2, resolution_order=4
        )
        merged = apply_delta([s1], self._wrap_delta([s2]), conflict_key="id", resolution_order=4)
        assert len(merged) == 1
        assert merged[0].timestamp_ms == 1050


# ---------------------------------------------------------------------------
# 6. LocalLociClient integration
# ---------------------------------------------------------------------------


class TestLocalLociClientIntegration:
    def _new_client(self, *, dim: int = 8, epoch_size_ms: int = 5000) -> LocalLociClient:
        return LocalLociClient(vector_size=dim, epoch_size_ms=epoch_size_ms, decay_lambda=0.0)

    def test_client_merkle_sync_diff_and_query_with_hilbert_payloads(self) -> None:
        src = self._new_client()
        dst = self._new_client()

        states = _generate_states(30, seed=303, dim=8)
        inserted_ids = src.insert_batch(states)
        assert len(inserted_ids) == 30

        src_tree = src.merkle_tree()
        assert src_tree.root_hash == HilbertMerkleTree.from_client(src).root_hash
        assert src_tree.size == 30

        # sync_diff accepts both LocalLociClient and pre-built HilbertMerkleTree.
        delta_from_client = dst.sync_diff(src, direction="remote_to_local")
        delta_from_tree = dst.sync_diff(src_tree, direction="remote_to_local")
        assert delta_from_client.stats.states_transferred == 30
        assert delta_from_tree.stats.states_transferred == 30
        assert delta_from_client.source_root == src_tree.root_hash

        # Apply to brand-new empty client (data collection created on demand).
        changed = dst.apply_delta(delta_from_client)
        assert changed == 30
        assert dst.merkle_tree().root_hash == src_tree.root_hash

        # Exact state IDs preserved.
        dst_ids = {s.id for s in dst.merkle_tree().states()}
        assert dst_ids == set(inserted_ids)

        # Idempotent re-apply returns 0.
        assert dst.apply_delta(delta_from_client) == 0

        # Every synced point has hilbert_r* payloads populated.
        hits = dst._scroll_all(collection=dst._data_collection)
        assert len(hits) == 30
        for hit in hits:
            for r in dst._hilbert.resolutions:
                assert f"hilbert_r{r}" in hit["payload"]

        # Subsequent query() finds the synced state accurately.
        probe = states[5]
        results = dst.query(
            vector=probe.vector,
            spatial_bounds={
                "x_min": max(0.0, probe.x - 0.05),
                "x_max": min(1.0, probe.x + 0.05),
                "y_min": max(0.0, probe.y - 0.05),
                "y_max": min(1.0, probe.y + 0.05),
                "z_min": max(0.0, probe.z - 0.05),
                "z_max": min(1.0, probe.z + 0.05),
            },
            time_window_ms=(probe.timestamp_ms - 10, probe.timestamp_ms + 10),
            limit=5,
        )
        assert results
        assert inserted_ids[5] in {r.id for r in results}

    def test_client_moved_object_replaces_stale_entry_and_removals(self) -> None:
        src = self._new_client()
        dst = self._new_client()
        states = _generate_states(20, seed=404, dim=8)
        ids = src.insert_batch(states)

        # Initial sync so dst has identical IDs.
        initial = src.sync_diff(dst)
        assert dst.apply_delta(initial) == 20
        assert dst.merkle_tree().root_hash == src.merkle_tree().root_hash

        # Move states[3] on src (upsert with same ID) and delete states[7] on src.
        moved = copy.deepcopy(states[3])
        moved.id = ids[3]
        moved.x = (moved.x + 0.5) % 1.0
        moved.timestamp_ms += 10_000
        moved.metadata = {"moved": True}

        ep = moved.timestamp_ms // src._epoch_size_ms
        t_norm = src._normalise_time(moved.timestamp_ms, ep)
        hilbert_ids = src._hilbert.encode(moved.x, moved.y, moved.z, t_norm)
        from loci.local_client import _state_to_payload

        src._store.upsert(
            src._data_collection,
            [
                {
                    "id": ids[3],
                    "vector": moved.vector,
                    "payload": _state_to_payload(moved, hilbert_ids),
                }
            ],
        )
        src._store.delete_points(src._data_collection, [ids[7]])

        delta = src.sync_diff(dst, include_removals=True)
        assert [s.id for s in delta.states] == [ids[3]]
        assert delta.removed_ids == [ids[7]]

        changed = dst.apply_delta(delta)
        assert changed == 2  # 1 delete + 1 upsert
        assert dst.merkle_tree().root_hash == src.merkle_tree().root_hash
        assert dst.merkle_tree().size == 19
        dst_by_id = {s.id: s for s in dst.merkle_tree().states()}
        assert ids[7] not in dst_by_id
        assert dst_by_id[ids[3]].metadata == {"moved": True}
        assert dst_by_id[ids[3]].x == moved.x

    def test_client_sync_diff_with_tree_adopts_tree_config(self) -> None:
        client_a = self._new_client()
        client_b = self._new_client()
        client_a.insert_batch(_generate_states(25, seed=505, dim=8))
        custom_tree_b = client_b.merkle_tree(
            branching_factor=4, leaf_bucket_size=4, resolution_order=8
        )
        delta = client_a.sync_diff(custom_tree_b)
        assert delta.stats.states_transferred == 25

    def test_client_apply_delta_assigns_deterministic_id_when_empty(self) -> None:
        c1 = self._new_client()
        c2 = self._new_client()
        s = _make_state(0, state_id="", dim=8)
        delta = SyncDelta(
            states=[s],
            removed_ids=[],
            source_root=EMPTY_ROOT_HASH,
            target_root=EMPTY_ROOT_HASH,
            direction="local_to_remote",
            stats=SyncStats(1, 0, 0, 0, 1, 0, 0.0, 0.0, 1, 0, False),
        )
        assert c1.apply_delta(delta) == 1
        assert c2.apply_delta(delta) == 1
        id1 = c1.merkle_tree().states()[0].id
        id2 = c2.merkle_tree().states()[0].id
        assert id1 == id2
        uuid.UUID(id1)  # valid UUID string

    def test_existing_local_client_methods_non_breaking(self) -> None:
        client = self._new_client(dim=4)
        s0 = _make_state(0, dim=4, scene_id="traj", timestamp_ms=1000, vector=[1.0, 0.0, 0.0, 0.0])
        s1 = _make_state(1, dim=4, scene_id="traj", timestamp_ms=2000, vector=[0.9, 0.1, 0.0, 0.0])
        s2 = _make_state(2, dim=4, scene_id="traj", timestamp_ms=3000, vector=[0.8, 0.2, 0.0, 0.0])
        id0 = client.insert(s0)
        ids = client.insert_batch([s1, s2])
        assert len(ids) == 2

        hits = client.query([1.0, 0.0, 0.0, 0.0], limit=2)
        assert len(hits) == 2
        assert client.last_query_stats is not None

        scored = client.query_scored([1.0, 0.0, 0.0, 0.0], limit=2)
        assert len(scored) == 2

        traj = client.get_trajectory(ids[0], steps_back=1, steps_forward=1)
        assert [s.id for s in traj] == [id0, ids[0], ids[1]]

        ctx = client.get_causal_context(ids[0], window_ms=1500)
        assert {s.id for s in ctx} == {id0, ids[0], ids[1]}

    def test_client_apply_delta_rejects_wrong_vector_dimension(self) -> None:
        client = self._new_client(dim=8)
        bad = _make_state(0, dim=4)
        delta = SyncDelta(
            states=[bad],
            removed_ids=[],
            source_root=EMPTY_ROOT_HASH,
            target_root=EMPTY_ROOT_HASH,
            direction="local_to_remote",
            stats=SyncStats(1, 0, 0, 0, 1, 0, 0.0, 0.0, 1, 0, False),
        )
        with pytest.raises(ValueError, match="dimension"):
            client.apply_delta(delta)


# ---------------------------------------------------------------------------
# 7. Edge cases & validation
# ---------------------------------------------------------------------------


class TestEdgeCasesAndValidation:
    def test_empty_trees(self) -> None:
        t1 = HilbertMerkleTree.from_states([])
        t2 = HilbertMerkleTree.from_states([])
        assert t1.root_hash == EMPTY_ROOT_HASH
        assert len(t1.root_hash) == 32
        assert t1.size == 0
        assert t1.height == 0

        delta = sync_diff(t1, t2)
        assert delta.stats.root_matched is True
        assert delta.stats.rounds == 1
        assert delta.stats.payload_bytes == 0
        assert delta.stats.bandwidth_reduction_pct == 0.0
        assert delta.states == []
        assert delta.removed_ids == []

    def test_single_state_build_diff_apply(self) -> None:
        s = _make_state(42)
        t_one = HilbertMerkleTree.from_states([s])
        t_empty = HilbertMerkleTree.from_states([])
        assert t_one.size == 1
        assert t_one.height == 0
        assert len(t_one.root_hash) == 32
        assert t_one.root_hash != EMPTY_ROOT_HASH

        delta_same = sync_diff(t_one, HilbertMerkleTree.from_states([s]))
        assert delta_same.stats.root_matched is True

        delta_push = sync_diff(t_one, t_empty)
        assert [st.id for st in delta_push.states] == [s.id]
        assert (
            HilbertMerkleTree.from_states(apply_delta([], delta_push)).root_hash == t_one.root_hash
        )

    def test_duplicate_hilbert_keys_different_timestamps_sorted_deterministically(self) -> None:
        # Same spatial coordinates & same epoch/time quantization bucket -> same hilbert_key.
        s1 = _make_state(1, x=0.5, y=0.5, z=0.5, timestamp_ms=10_000, state_id="z-id")
        s2 = _make_state(2, x=0.5, y=0.5, z=0.5, timestamp_ms=10_000, state_id="a-id")
        s3 = _make_state(3, x=0.5, y=0.5, z=0.5, timestamp_ms=10_001, state_id="m-id")

        t1 = HilbertMerkleTree.from_states([s1, s2, s3], resolution_order=4, leaf_bucket_size=1)
        t2 = HilbertMerkleTree.from_states([s3, s1, s2], resolution_order=4, leaf_bucket_size=1)

        assert t1.size == 3
        assert t1.root_hash == t2.root_hash
        leaves = t1.leaves()
        assert [leaf.sort_key for leaf in leaves] == sorted(leaf.sort_key for leaf in leaves)
        assert [leaf.state_id for leaf in leaves] == ["a-id", "z-id", "m-id"]

    def test_duplicate_identical_leaves_multiset_diff(self) -> None:
        s = _make_state(7, state_id="dup-leaf")
        t_one = HilbertMerkleTree.from_states([s])
        t_two = HilbertMerkleTree.from_states([s, s])
        assert t_one.root_hash != t_two.root_hash

        delta = sync_diff(t_two, t_one)
        assert delta.stats.states_transferred == 1
        assert delta.states[0].id == "dup-leaf"

    @pytest.mark.parametrize("branching_factor", [2, 3, 4, 8, 16])
    @pytest.mark.parametrize("leaf_bucket_size", [1, 4, 8, 16, 32, 64])
    def test_branching_factor_and_leaf_bucket_size_matrix(
        self,
        branching_factor: int,
        leaf_bucket_size: int,
    ) -> None:
        base = _generate_states(120, seed=606)
        rng = random.Random(607)
        modified = list(base)
        for idx in (0, 35, 99):
            modified[idx] = _move_state(modified[idx], rng)
        modified.append(_make_state(9999, rng))

        src_tree = HilbertMerkleTree.from_states(
            modified,
            branching_factor=branching_factor,
            leaf_bucket_size=leaf_bucket_size,
        )
        dst_tree = HilbertMerkleTree.from_states(
            base,
            branching_factor=branching_factor,
            leaf_bucket_size=leaf_bucket_size,
        )
        delta = sync_diff(src_tree, dst_tree, include_removals=True)
        assert delta.stats.states_transferred == 4
        assert delta.removed_ids == []

        merged = apply_delta(base, delta)
        assert (
            HilbertMerkleTree.from_states(
                merged,
                branching_factor=branching_factor,
                leaf_bucket_size=leaf_bucket_size,
            ).root_hash
            == src_tree.root_hash
        )

    @pytest.mark.parametrize("resolution_order", [4, 8, 16, 18])
    @pytest.mark.parametrize("epoch_size_ms", [1000, 20_000])
    def test_non_default_resolution_order_and_epoch_size(
        self,
        resolution_order: int,
        epoch_size_ms: int,
    ) -> None:
        n = 12 if resolution_order > 16 else 40
        base = _generate_states(n, seed=707)
        rng = random.Random(708)
        updated = list(base)
        updated[0] = _move_state(updated[0], rng)

        src = HilbertMerkleTree.from_states(
            updated,
            resolution_order=resolution_order,
            epoch_size_ms=epoch_size_ms,
        )
        dst = HilbertMerkleTree.from_states(
            base,
            resolution_order=resolution_order,
            epoch_size_ms=epoch_size_ms,
        )
        delta = sync_diff(src, dst)
        assert delta.stats.states_transferred == 1
        merged = apply_delta(
            base,
            delta,
            resolution_order=resolution_order,
            epoch_size_ms=epoch_size_ms,
        )
        assert (
            HilbertMerkleTree.from_states(
                merged,
                resolution_order=resolution_order,
                epoch_size_ms=epoch_size_ms,
            ).root_hash
            == src.root_hash
        )

    @pytest.mark.parametrize(
        "mismatch_kwargs",
        [
            {"branching_factor": 4},
            {"leaf_bucket_size": 8},
            {"resolution_order": 8},
            {"epoch_size_ms": 10_000},
        ],
    )
    def test_incompatible_tree_config_raises(self, mismatch_kwargs: dict[str, int]) -> None:
        states = _generate_states(10, seed=808)
        t_a = HilbertMerkleTree.from_states(states)
        t_b = HilbertMerkleTree.from_states(states, **mismatch_kwargs)
        with pytest.raises(ValueError, match="Incompatible"):
            sync_diff(t_a, t_b)
        with pytest.raises(ValueError, match="Incompatible"):
            sync_bidirectional(t_a, t_b)

    def test_invalid_parameters_raise_value_error(self) -> None:
        states = _generate_states(5, seed=909)
        for bad_bf in (1, 0, -4):
            with pytest.raises(ValueError, match="branching_factor"):
                HilbertMerkleTree.from_states(states, branching_factor=bad_bf)
        for bad_lbs in (0, -2):
            with pytest.raises(ValueError, match="leaf_bucket_size"):
                HilbertMerkleTree.from_states(states, leaf_bucket_size=bad_lbs)
        for bad_ro in (0, -1):
            with pytest.raises(ValueError, match="resolution_order"):
                HilbertMerkleTree.from_states(states, resolution_order=bad_ro)
            with pytest.raises(ValueError, match="resolution_order"):
                hilbert_key_for_state(states[0], resolution_order=bad_ro)
        for bad_ep in (0, -100):
            with pytest.raises(ValueError, match="epoch_size_ms"):
                HilbertMerkleTree.from_states(states, epoch_size_ms=bad_ep)

        tree = HilbertMerkleTree.from_states(states)
        with pytest.raises(ValueError, match="direction"):
            sync_diff(tree, tree, direction="sideways")  # type: ignore[arg-type]

        delta = SyncDelta(
            states=states,
            removed_ids=[],
            source_root=tree.root_hash,
            target_root=tree.root_hash,
            direction="local_to_remote",
            stats=SyncStats(1, 0, 0, 0, len(states), 0, 0.0, 0.0, 1, 0, False),
        )
        with pytest.raises(ValueError, match="conflict_key"):
            apply_delta(states, delta, conflict_key="invalid")  # type: ignore[arg-type]
