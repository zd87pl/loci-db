"""Hilbert-Range Merkle Sync for Loci spatiotemporal memories.

Builds a canonical, insertion-order-independent sparse radix Merkle tree over
epoch-stable 4D Hilbert keys ``(epoch_id << (4 * resolution_order)) | h4d``.
Two peers compare root hashes first and descend only into differing radix
sub-ranges, skipping matching subtrees in O(1) and transferring only the exact
missing or modified :class:`~loci.schema.WorldState` records.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import uuid
from collections import deque
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from loci.schema import WorldState
from loci.spatial import hilbert as _hilbert_mod
from loci.temporal.sharding import epoch_id

if TYPE_CHECKING:
    from loci.local_client import LocalLociClient

# ---------------------------------------------------------------------------
# Public defaults & domain-separation tags
# ---------------------------------------------------------------------------

# Tuned via 10k-state / 5-moved sweep (benchmarks/merkle_sync_tuning.py):
# 6 rounds, height 5, 22,112 B total vs 11,468,900 B full (99.81% reduction).
DEFAULT_BRANCHING_FACTOR = 8
DEFAULT_LEAF_BUCKET_SIZE = 16
DEFAULT_RESOLUTION_ORDER = 12
DEFAULT_EPOCH_SIZE_MS = 5000

LEAF_DOMAIN = b"\x00"
NODE_DOMAIN = b"\x01"
EMPTY_DOMAIN = b"\x02"
CONTENT_DOMAIN = b"\x03"

EMPTY_ROOT_HASH: bytes = hashlib.sha256(EMPTY_DOMAIN).digest()

_BUCKET_TAG = b"\x00"
_INTERNAL_TAG = b"\x01"

# Per-child entry size exchanged when comparing an internal node's directory:
# 8-byte slot/prefix tag + 32-byte SHA-256 digest.
_CHILD_DESCRIPTOR_BYTES = 40
_DIGEST_BYTES = 32

_INT64_MAX = (1 << 63) - 1

SyncDirection = Literal["local_to_remote", "remote_to_local"]
ConflictKeyMode = Literal["id", "location"]


# ---------------------------------------------------------------------------
# Low-level packing & hashing helpers
# ---------------------------------------------------------------------------


def _pack_uint(value: int) -> bytes:
    """Length-prefixed big-endian encoding of a non-negative integer."""
    if value < 0:
        raise ValueError(f"Expected non-negative integer, got {value}")
    nbytes = max(1, (value.bit_length() + 7) // 8)
    return struct.pack("<I", nbytes) + value.to_bytes(nbytes, "big")


def _pack_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _pack_opt_str(value: str | None) -> bytes:
    if value is None:
        return b"\x00"
    return b"\x01" + _pack_str(value)


def _pack_vector(vector: list[float]) -> bytes:
    if not vector:
        return struct.pack("<I", 0)
    arr = np.asarray(vector, dtype="<f8")
    return struct.pack("<I", len(vector)) + arr.tobytes()


def canonical_state_bytes(state: WorldState) -> bytes:
    """Deterministic binary encoding of a state's semantic fields.

    Encodes ``(x, y, z, timestamp_ms, vector, scene_id, scale_level,
    confidence, metadata)`` using little-endian IEEE 754 float64 values and
    canonical sorted-key JSON for metadata. Excludes store-assigned ``id`` and
    causal links (``prev_state_id``, ``next_state_id``).
    """
    meta_bytes = json.dumps(
        state.metadata,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=True,
    ).encode("utf-8")
    return b"".join(
        (
            struct.pack("<ddd", state.x, state.y, state.z),
            _pack_uint(state.timestamp_ms),
            _pack_vector(state.vector),
            _pack_str(state.scene_id),
            _pack_str(state.scale_level),
            struct.pack("<d", state.confidence),
            struct.pack("<I", len(meta_bytes)),
            meta_bytes,
        )
    )


def state_content_hash(state: WorldState) -> bytes:
    """Return the 32-byte SHA-256 content hash of a state's semantic fields."""
    return hashlib.sha256(CONTENT_DOMAIN + canonical_state_bytes(state)).digest()


def serialize_state(state: WorldState) -> bytes:
    """Exact wire serialization including ``id`` and causal link fields."""
    return b"".join(
        (
            _pack_str(state.id),
            _pack_opt_str(state.prev_state_id),
            _pack_opt_str(state.next_state_id),
            canonical_state_bytes(state),
        )
    )


def _hash_leaf(
    hilbert_key: int,
    timestamp_ms: int,
    state_id: str,
    content_hash: bytes,
) -> bytes:
    h = hashlib.sha256()
    h.update(LEAF_DOMAIN)
    h.update(_pack_uint(hilbert_key))
    h.update(_pack_uint(timestamp_ms))
    h.update(_pack_str(state_id))
    h.update(content_hash)
    return h.digest()


def _hash_leaf_bucket(leaves: tuple[MerkleLeaf, ...]) -> bytes:
    if len(leaves) == 1:
        return leaves[0].digest
    h = hashlib.sha256()
    h.update(NODE_DOMAIN)
    h.update(_BUCKET_TAG)
    h.update(struct.pack("<I", len(leaves)))
    for leaf in leaves:
        h.update(leaf.digest)
    return h.digest()


def _hash_internal_node(
    base: int,
    depth: int,
    children: tuple[tuple[int, _TreeNode], ...],
) -> bytes:
    h = hashlib.sha256()
    h.update(NODE_DOMAIN)
    h.update(_INTERNAL_TAG)
    h.update(_pack_uint(base))
    h.update(_pack_uint(depth))
    h.update(struct.pack("<I", len(children)))
    for slot, child in children:
        h.update(_pack_uint(slot))
        h.update(child.digest)
    return h.digest()


# ---------------------------------------------------------------------------
# Epoch-stable 4D Hilbert encoding
# ---------------------------------------------------------------------------


def _validate_tree_params(
    branching_factor: int,
    leaf_bucket_size: int,
    resolution_order: int,
    epoch_size_ms: int,
) -> None:
    if branching_factor < 2:
        raise ValueError(f"branching_factor must be >= 2, got {branching_factor}")
    if leaf_bucket_size < 1:
        raise ValueError(f"leaf_bucket_size must be >= 1, got {leaf_bucket_size}")
    if resolution_order < 1:
        raise ValueError(f"resolution_order must be >= 1, got {resolution_order}")
    if epoch_size_ms <= 0:
        raise ValueError(f"epoch_size_ms must be > 0, got {epoch_size_ms}")


def hilbert_key_for_state(
    state: WorldState,
    *,
    resolution_order: int = DEFAULT_RESOLUTION_ORDER,
    epoch_size_ms: int = DEFAULT_EPOCH_SIZE_MS,
) -> int:
    """Compute the epoch-stable 4D Hilbert key for a single :class:`WorldState`.

    Packs ``(epoch_id << (4 * resolution_order)) | h4d`` so future timestamps
    never shift existing leaf keys.
    """
    if resolution_order < 1:
        raise ValueError(f"resolution_order must be >= 1, got {resolution_order}")
    ep = epoch_id(state.timestamp_ms, epoch_size_ms)
    t_norm = min(1.0, max(0.0, (state.timestamp_ms - ep * epoch_size_ms) / epoch_size_ms))
    h4d = _hilbert_mod.encode(
        state.x,
        state.y,
        state.z,
        t_norm,
        resolution_order=resolution_order,
    )
    return (ep << (4 * resolution_order)) | h4d


def _batch_hilbert_keys(
    states: list[WorldState],
    *,
    resolution_order: int,
    epoch_size_ms: int,
) -> list[int]:
    """Compute epoch-stable 4D Hilbert keys for a batch of states.

    Uses the vectorized numpy implementation in
    :func:`loci.spatial.hilbert._hilbert_distances_4d` when
    ``resolution_order <= 16`` and the Rust extension is not loaded, falling
    back to :func:`hilbert_key_for_state` otherwise.
    """
    if not states:
        return []
    use_numpy = (
        resolution_order <= _hilbert_mod._RUST_MAX_ORDER_4D and not _hilbert_mod._RUST_AVAILABLE
    )
    if not use_numpy:
        return [
            hilbert_key_for_state(
                s,
                resolution_order=resolution_order,
                epoch_size_ms=epoch_size_ms,
            )
            for s in states
        ]

    # Guard against huge integer timestamps overflowing int64 in numpy.
    if epoch_size_ms > _INT64_MAX or any(s.timestamp_ms > _INT64_MAX for s in states):
        return [
            hilbert_key_for_state(
                s,
                resolution_order=resolution_order,
                epoch_size_ms=epoch_size_ms,
            )
            for s in states
        ]

    xs = np.fromiter((s.x for s in states), dtype=np.float64, count=len(states))
    ys = np.fromiter((s.y for s in states), dtype=np.float64, count=len(states))
    zs = np.fromiter((s.z for s in states), dtype=np.float64, count=len(states))
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(np.isfinite(zs))):
        for s in states:
            for name, val in (("x", s.x), ("y", s.y), ("z", s.z)):
                if not math.isfinite(val):
                    raise ValueError(f"coordinate '{name}' must be finite (got {val})")

    ts = np.fromiter(
        (max(0, s.timestamp_ms) for s in states),
        dtype=np.int64,
        count=len(states),
    )
    eps = ts // epoch_size_ms
    t_norm = np.clip((ts - eps * epoch_size_ms) / float(epoch_size_ms), 0.0, 1.0)

    side = (1 << resolution_order) - 1
    side_f = float(side)
    # np.rint matches Python's round() (round-half-to-even).
    qx = np.clip(np.rint(xs * side_f), 0.0, side_f).astype(np.uint64)
    qy = np.clip(np.rint(ys * side_f), 0.0, side_f).astype(np.uint64)
    qz = np.clip(np.rint(zs * side_f), 0.0, side_f).astype(np.uint64)
    qt = np.clip(np.rint(t_norm * side_f), 0.0, side_f).astype(np.uint64)
    cells = np.stack([qx, qy, qz, qt])
    h4ds = _hilbert_mod._hilbert_distances_4d(cells, resolution_order).tolist()
    shift = 4 * resolution_order
    eps_list = eps.tolist()
    return [(int(ep) << shift) | int(h) for ep, h in zip(eps_list, h4ds, strict=True)]


# ---------------------------------------------------------------------------
# Tree nodes & Merkle data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MerkleLeaf:
    """Immutable leaf entry inside a :class:`HilbertMerkleTree`."""

    hilbert_key: int
    timestamp_ms: int
    state_id: str
    content_hash: bytes
    digest: bytes
    state: WorldState

    @property
    def sort_key(self) -> tuple[int, int, str, bytes]:
        return (self.hilbert_key, self.timestamp_ms, self.state_id, self.content_hash)


@dataclass(frozen=True, slots=True)
class _LeafNode:
    digest: bytes
    leaves: tuple[MerkleLeaf, ...]
    min_key: int
    max_key: int
    height: int = 0


@dataclass(frozen=True, slots=True)
class _InternalNode:
    digest: bytes
    base: int
    depth: int
    span: int
    children: dict[int, _TreeNode]
    height: int
    size: int


_TreeNode = _LeafNode | _InternalNode


def _collect_leaves(node: _TreeNode, out: list[MerkleLeaf]) -> None:
    if isinstance(node, _LeafNode):
        out.extend(node.leaves)
        return
    for slot in sorted(node.children):
        _collect_leaves(node.children[slot], out)


def _enclosing_block(
    min_key: int,
    max_key: int,
    branching_factor: int,
    pow2_shift: int | None,
) -> tuple[int, int, int]:
    """Return ``(base, depth, span)`` of the smallest base-k block holding both keys.

    Requires ``min_key < max_key``. Guarantees ``min_key`` and ``max_key`` map
    to distinct child slots in ``0 .. branching_factor - 1``.
    """
    if pow2_shift is not None:
        xor_bits = (min_key ^ max_key).bit_length()
        depth = (xor_bits + pow2_shift - 1) // pow2_shift
        shift = depth * pow2_shift
        span = 1 << shift
        base = (min_key >> shift) << shift
        return base, depth, span

    depth = 1
    span = branching_factor
    while min_key // span != max_key // span:
        depth += 1
        span *= branching_factor
    base = (min_key // span) * span
    return base, depth, span


def _build_node(
    leaves: list[MerkleLeaf],
    branching_factor: int,
    leaf_bucket_size: int,
    pow2_shift: int | None,
) -> _TreeNode:
    """Recursively build a canonical compressed base-k radix Merkle subtree."""
    min_key = leaves[0].hilbert_key
    max_key = leaves[-1].hilbert_key
    if len(leaves) <= leaf_bucket_size or min_key == max_key:
        bucket = tuple(leaves)
        return _LeafNode(
            digest=_hash_leaf_bucket(bucket),
            leaves=bucket,
            min_key=min_key,
            max_key=max_key,
            height=0,
        )

    base, depth, span = _enclosing_block(min_key, max_key, branching_factor, pow2_shift)
    child_span = span // branching_factor

    children: dict[int, _TreeNode] = {}
    i = 0
    n = len(leaves)
    while i < n:
        slot = (leaves[i].hilbert_key - base) // child_span
        j = i + 1
        while j < n and (leaves[j].hilbert_key - base) // child_span == slot:
            j += 1
        children[slot] = _build_node(
            leaves[i:j],
            branching_factor,
            leaf_bucket_size,
            pow2_shift,
        )
        i = j

    ordered = tuple((slot, children[slot]) for slot in sorted(children))
    max_child_height = max(child.height for _, child in ordered)
    return _InternalNode(
        digest=_hash_internal_node(base, depth, ordered),
        base=base,
        depth=depth,
        span=span,
        children=children,
        height=max_child_height + 1,
        size=n,
    )


class HilbertMerkleTree:
    """Canonical sparse radix Merkle tree over epoch-stable 4D Hilbert keys.

    Subtree boundaries follow fixed base-``branching_factor`` blocks rather
    than positional splits, so inserting, deleting, or moving a single state
    mutates only its own O(log_k N) root-to-leaf path without shifting sibling
    bucket boundaries.
    """

    def __init__(
        self,
        root: _TreeNode | None,
        leaves: list[MerkleLeaf],
        *,
        branching_factor: int = DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size: int = DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order: int = DEFAULT_RESOLUTION_ORDER,
        epoch_size_ms: int = DEFAULT_EPOCH_SIZE_MS,
    ) -> None:
        _validate_tree_params(branching_factor, leaf_bucket_size, resolution_order, epoch_size_ms)
        self._root = root
        self._leaves = tuple(leaves)
        self._branching_factor = branching_factor
        self._leaf_bucket_size = leaf_bucket_size
        self._resolution_order = resolution_order
        self._epoch_size_ms = epoch_size_ms
        self._root_hash = EMPTY_ROOT_HASH if root is None else root.digest
        self._full_sync_bytes: int | None = None

    def _get_full_sync_bytes(self) -> int:
        if self._full_sync_bytes is None:
            self._full_sync_bytes = sum(len(serialize_state(leaf.state)) for leaf in self._leaves)
        return self._full_sync_bytes

    @classmethod
    def from_states(
        cls,
        states: Iterable[WorldState],
        *,
        branching_factor: int = DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size: int = DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order: int = DEFAULT_RESOLUTION_ORDER,
        epoch_size_ms: int = DEFAULT_EPOCH_SIZE_MS,
    ) -> HilbertMerkleTree:
        """Build a :class:`HilbertMerkleTree` from an iterable of states."""
        _validate_tree_params(branching_factor, leaf_bucket_size, resolution_order, epoch_size_ms)
        state_list = list(states)
        if not state_list:
            return cls(
                None,
                [],
                branching_factor=branching_factor,
                leaf_bucket_size=leaf_bucket_size,
                resolution_order=resolution_order,
                epoch_size_ms=epoch_size_ms,
            )

        hkeys = _batch_hilbert_keys(
            state_list,
            resolution_order=resolution_order,
            epoch_size_ms=epoch_size_ms,
        )
        leaves = [
            MerkleLeaf(
                hilbert_key=hk,
                timestamp_ms=state.timestamp_ms,
                state_id=state.id,
                content_hash=(ch := state_content_hash(state)),
                digest=_hash_leaf(hk, state.timestamp_ms, state.id, ch),
                state=state,
            )
            for state, hk in zip(state_list, hkeys, strict=True)
        ]
        leaves.sort(key=lambda leaf: leaf.sort_key)
        pow2_shift = (
            branching_factor.bit_length() - 1
            if (branching_factor & (branching_factor - 1)) == 0
            else None
        )
        root = _build_node(leaves, branching_factor, leaf_bucket_size, pow2_shift)
        return cls(
            root,
            leaves,
            branching_factor=branching_factor,
            leaf_bucket_size=leaf_bucket_size,
            resolution_order=resolution_order,
            epoch_size_ms=epoch_size_ms,
        )

    @classmethod
    def from_client(
        cls,
        client: LocalLociClient,
        *,
        branching_factor: int = DEFAULT_BRANCHING_FACTOR,
        leaf_bucket_size: int = DEFAULT_LEAF_BUCKET_SIZE,
        resolution_order: int = DEFAULT_RESOLUTION_ORDER,
    ) -> HilbertMerkleTree:
        """Build a :class:`HilbertMerkleTree` from a :class:`LocalLociClient`."""
        from loci.local_client import _payload_to_state

        hits = client._scroll_all(collection=client._data_collection)
        states = [_payload_to_state(h["payload"], h["id"], h["vector"]) for h in hits]
        return cls.from_states(
            states,
            branching_factor=branching_factor,
            leaf_bucket_size=leaf_bucket_size,
            resolution_order=resolution_order,
            epoch_size_ms=client._epoch_size_ms,
        )

    @property
    def root_hash(self) -> bytes:
        return self._root_hash

    @property
    def size(self) -> int:
        return len(self._leaves)

    @property
    def height(self) -> int:
        return 0 if self._root is None else self._root.height

    @property
    def branching_factor(self) -> int:
        return self._branching_factor

    @property
    def leaf_bucket_size(self) -> int:
        return self._leaf_bucket_size

    @property
    def resolution_order(self) -> int:
        return self._resolution_order

    @property
    def epoch_size_ms(self) -> int:
        return self._epoch_size_ms

    def root_hex(self) -> str:
        return self._root_hash.hex()

    def leaves(self) -> list[MerkleLeaf]:
        """Return a sorted copy of all :class:`MerkleLeaf` entries."""
        return list(self._leaves)

    def states(self) -> list[WorldState]:
        """Return a sorted copy of all :class:`WorldState` objects."""
        return [leaf.state for leaf in self._leaves]

    def _config_tuple(self) -> tuple[int, int, int, int]:
        return (
            self._branching_factor,
            self._leaf_bucket_size,
            self._resolution_order,
            self._epoch_size_ms,
        )


# ---------------------------------------------------------------------------
# Sync telemetry & diff protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyncStats:
    """Telemetry captured during a Merkle sync diff exchange."""

    rounds: int
    control_bytes: int
    payload_bytes: int
    total_bytes: int
    states_transferred: int
    full_sync_bytes: int
    bandwidth_reduction_pct: float
    elapsed_ms: float
    nodes_compared: int
    buckets_transferred: int
    root_matched: bool


@dataclass(frozen=True)
class SyncDelta:
    """Delta payload produced by :func:`sync_diff` or :func:`sync_bidirectional`."""

    states: list[WorldState]
    removed_ids: list[str]
    source_root: bytes
    target_root: bytes
    direction: SyncDirection
    stats: SyncStats


def _validate_compatible_trees(tree_a: HilbertMerkleTree, tree_b: HilbertMerkleTree) -> None:
    if tree_a._config_tuple() != tree_b._config_tuple():
        raise ValueError(
            "Incompatible Merkle tree configurations: "
            f"{tree_a._config_tuple()} vs {tree_b._config_tuple()} "
            "(branching_factor, leaf_bucket_size, resolution_order, epoch_size_ms)"
        )


def _node_span_contains(parent: _InternalNode, key_lo: int, key_hi: int) -> bool:
    return parent.base <= key_lo and key_hi < parent.base + parent.span


def _node_ranges_disjoint(a: _TreeNode, b: _TreeNode) -> bool:
    a_lo = a.min_key if isinstance(a, _LeafNode) else a.base
    a_hi = a.max_key if isinstance(a, _LeafNode) else (a.base + a.span - 1)
    b_lo = b.min_key if isinstance(b, _LeafNode) else b.base
    b_hi = b.max_key if isinstance(b, _LeafNode) else (b.base + b.span - 1)
    return a_hi < b_lo or b_hi < a_lo


def _diff_leaf_lists(
    a_leaves: list[MerkleLeaf],
    b_leaves: list[MerkleLeaf],
) -> tuple[list[MerkleLeaf], list[MerkleLeaf]]:
    """Return ``(only_in_a, only_in_b)`` preserving duplicates by leaf digest."""
    a_by_digest: dict[bytes, list[MerkleLeaf]] = {}
    for leaf in a_leaves:
        a_by_digest.setdefault(leaf.digest, []).append(leaf)
    b_by_digest: dict[bytes, list[MerkleLeaf]] = {}
    for leaf in b_leaves:
        b_by_digest.setdefault(leaf.digest, []).append(leaf)

    only_a: list[MerkleLeaf] = []
    only_b: list[MerkleLeaf] = []
    for digest, group_a in a_by_digest.items():
        group_b = b_by_digest.get(digest)
        if group_b is None:
            only_a.extend(group_a)
        elif len(group_a) > len(group_b):
            only_a.extend(group_a[len(group_b) :])
    for digest, group_b in b_by_digest.items():
        existing_a = a_by_digest.get(digest)
        if existing_a is None:
            only_b.extend(group_b)
        elif len(group_b) > len(existing_a):
            only_b.extend(group_b[len(existing_a) :])

    only_a.sort(key=lambda leaf: leaf.sort_key)
    only_b.sort(key=lambda leaf: leaf.sort_key)
    return only_a, only_b


def _compute_diff_pair(
    local_tree: HilbertMerkleTree,
    remote_tree: HilbertMerkleTree,
    *,
    want_local_to_remote: bool,
    want_remote_to_local: bool,
    include_removals_l2r: bool,
    include_removals_r2l: bool,
) -> tuple[SyncDelta | None, SyncDelta | None]:
    """Single shared BFS diff traversal producing either or both deltas."""
    _validate_compatible_trees(local_tree, remote_tree)
    full_l2r = local_tree._get_full_sync_bytes() if want_local_to_remote else 0
    full_r2l = remote_tree._get_full_sync_bytes() if want_remote_to_local else 0

    t0 = time.perf_counter()
    bf = local_tree.branching_factor

    # Round 1: exchange the two 32-byte root hashes.
    rounds = 1
    control_bytes = 2 * _DIGEST_BYTES
    nodes_compared = 1
    buckets_transferred = 0

    if local_tree.root_hash == remote_tree.root_hash:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        l2r_delta = (
            SyncDelta(
                states=[],
                removed_ids=[],
                source_root=local_tree.root_hash,
                target_root=remote_tree.root_hash,
                direction="local_to_remote",
                stats=SyncStats(
                    rounds=1,
                    control_bytes=control_bytes,
                    payload_bytes=0,
                    total_bytes=control_bytes,
                    states_transferred=0,
                    full_sync_bytes=full_l2r,
                    bandwidth_reduction_pct=(
                        (1.0 - control_bytes / full_l2r) * 100.0 if full_l2r > 0 else 0.0
                    ),
                    elapsed_ms=elapsed_ms,
                    nodes_compared=1,
                    buckets_transferred=0,
                    root_matched=True,
                ),
            )
            if want_local_to_remote
            else None
        )
        r2l_delta = (
            SyncDelta(
                states=[],
                removed_ids=[],
                source_root=remote_tree.root_hash,
                target_root=local_tree.root_hash,
                direction="remote_to_local",
                stats=SyncStats(
                    rounds=1,
                    control_bytes=control_bytes,
                    payload_bytes=0,
                    total_bytes=control_bytes,
                    states_transferred=0,
                    full_sync_bytes=full_r2l,
                    bandwidth_reduction_pct=(
                        (1.0 - control_bytes / full_r2l) * 100.0 if full_r2l > 0 else 0.0
                    ),
                    elapsed_ms=elapsed_ms,
                    nodes_compared=1,
                    buckets_transferred=0,
                    root_matched=True,
                ),
            )
            if want_remote_to_local
            else None
        )
        return l2r_delta, r2l_delta

    local_only_leaves: list[MerkleLeaf] = []
    remote_only_leaves: list[MerkleLeaf] = []

    def _add_subtree_leaves(node: _TreeNode, *, side: Literal["local", "remote"]) -> None:
        nonlocal buckets_transferred
        buf: list[MerkleLeaf] = []
        _collect_leaves(node, buf)
        if not buf:
            return
        if side == "local":
            local_only_leaves.extend(buf)
            if want_local_to_remote:
                buckets_transferred += 1
        else:
            remote_only_leaves.extend(buf)
            if want_remote_to_local:
                buckets_transferred += 1

    def _reconcile_buckets(node_a: _TreeNode, node_b: _TreeNode) -> None:
        nonlocal control_bytes, buckets_transferred
        leaves_a: list[MerkleLeaf] = []
        leaves_b: list[MerkleLeaf] = []
        _collect_leaves(node_a, leaves_a)
        _collect_leaves(node_b, leaves_b)
        control_bytes += _DIGEST_BYTES * (len(leaves_a) + len(leaves_b))
        only_a, only_b = _diff_leaf_lists(leaves_a, leaves_b)
        if only_a:
            local_only_leaves.extend(only_a)
        if only_b:
            remote_only_leaves.extend(only_b)
        if (want_local_to_remote and only_a) or (want_remote_to_local and only_b):
            buckets_transferred += 1

    if local_tree._root is None and remote_tree._root is not None:
        _add_subtree_leaves(remote_tree._root, side="remote")
    elif remote_tree._root is None and local_tree._root is not None:
        _add_subtree_leaves(local_tree._root, side="local")
    elif local_tree._root is not None and remote_tree._root is not None:
        queue: deque[tuple[_TreeNode, _TreeNode]] = deque([(local_tree._root, remote_tree._root)])
        while queue:
            rounds += 1
            level_count = len(queue)
            for _ in range(level_count):
                a, b = queue.popleft()
                nodes_compared += 1
                if a.digest == b.digest:
                    continue
                if _node_ranges_disjoint(a, b):
                    _add_subtree_leaves(a, side="local")
                    _add_subtree_leaves(b, side="remote")
                    continue

                if isinstance(a, _InternalNode) and isinstance(b, _InternalNode):
                    if a.depth == b.depth and a.base == b.base:
                        control_bytes += _CHILD_DESCRIPTOR_BYTES * (
                            len(a.children) + len(b.children)
                        )
                        all_slots = sorted(a.children.keys() | b.children.keys())
                        for slot in all_slots:
                            ca = a.children.get(slot)
                            cb = b.children.get(slot)
                            if ca is not None and cb is None:
                                _add_subtree_leaves(ca, side="local")
                            elif ca is None and cb is not None:
                                _add_subtree_leaves(cb, side="remote")
                            elif ca is not None and cb is not None:
                                if ca.digest != cb.digest:
                                    queue.append((ca, cb))
                                else:
                                    nodes_compared += 1
                    elif a.depth > b.depth:
                        # Canonical base-k blocks guarantee b lies strictly inside one slot of a.
                        child_span = a.span // bf
                        target_slot = (b.base - a.base) // child_span
                        control_bytes += _CHILD_DESCRIPTOR_BYTES * len(a.children) + _DIGEST_BYTES
                        for slot in sorted(a.children):
                            if slot == target_slot:
                                continue
                            _add_subtree_leaves(a.children[slot], side="local")
                        ca = a.children.get(target_slot)
                        if ca is None:
                            _add_subtree_leaves(b, side="remote")
                        elif ca.digest != b.digest:
                            queue.append((ca, b))
                        else:
                            nodes_compared += 1
                    else:
                        child_span = b.span // bf
                        target_slot = (a.base - b.base) // child_span
                        control_bytes += _CHILD_DESCRIPTOR_BYTES * len(b.children) + _DIGEST_BYTES
                        for slot in sorted(b.children):
                            if slot == target_slot:
                                continue
                            _add_subtree_leaves(b.children[slot], side="remote")
                        cb = b.children.get(target_slot)
                        if cb is None:
                            _add_subtree_leaves(a, side="local")
                        elif cb.digest != a.digest:
                            queue.append((a, cb))
                        else:
                            nodes_compared += 1
                elif isinstance(a, _InternalNode) and isinstance(b, _LeafNode):
                    if _node_span_contains(a, b.min_key, b.max_key):
                        child_span = a.span // bf
                        s_lo = (b.min_key - a.base) // child_span
                        s_hi = (b.max_key - a.base) // child_span
                        if s_lo == s_hi:
                            control_bytes += (
                                _CHILD_DESCRIPTOR_BYTES * len(a.children) + _DIGEST_BYTES
                            )
                            for slot in sorted(a.children):
                                if slot == s_lo:
                                    continue
                                _add_subtree_leaves(a.children[slot], side="local")
                            ca = a.children.get(s_lo)
                            if ca is None:
                                _add_subtree_leaves(b, side="remote")
                            elif ca.digest != b.digest:
                                queue.append((ca, b))
                            else:
                                nodes_compared += 1
                        else:
                            _reconcile_buckets(a, b)
                    else:
                        _reconcile_buckets(a, b)
                elif isinstance(a, _LeafNode) and isinstance(b, _InternalNode):
                    if _node_span_contains(b, a.min_key, a.max_key):
                        child_span = b.span // bf
                        s_lo = (a.min_key - b.base) // child_span
                        s_hi = (a.max_key - b.base) // child_span
                        if s_lo == s_hi:
                            control_bytes += (
                                _CHILD_DESCRIPTOR_BYTES * len(b.children) + _DIGEST_BYTES
                            )
                            for slot in sorted(b.children):
                                if slot == s_lo:
                                    continue
                                _add_subtree_leaves(b.children[slot], side="remote")
                            cb = b.children.get(s_lo)
                            if cb is None:
                                _add_subtree_leaves(a, side="local")
                            elif cb.digest != a.digest:
                                queue.append((a, cb))
                            else:
                                nodes_compared += 1
                        else:
                            _reconcile_buckets(a, b)
                    else:
                        _reconcile_buckets(a, b)
                else:
                    _reconcile_buckets(a, b)

    local_only_leaves.sort(key=lambda leaf: leaf.sort_key)
    remote_only_leaves.sort(key=lambda leaf: leaf.sort_key)

    def _build_delta(
        direction: SyncDirection,
        source_tree: HilbertMerkleTree,
        target_tree: HilbertMerkleTree,
        send_leaves: list[MerkleLeaf],
        other_leaves: list[MerkleLeaf],
        include_removals: bool,
        full_sync_bytes: int,
    ) -> SyncDelta:
        states = [leaf.state for leaf in send_leaves]
        payload_bytes = sum(len(serialize_state(s)) for s in states)
        removed_ids: list[str] = []
        if include_removals and other_leaves:
            source_ids = {leaf.state_id for leaf in source_tree._leaves if leaf.state_id}
            transferred_ids = {s.id for s in states if s.id}
            removed_ids = sorted(
                {
                    leaf.state_id
                    for leaf in other_leaves
                    if leaf.state_id
                    and leaf.state_id not in source_ids
                    and leaf.state_id not in transferred_ids
                }
            )
            payload_bytes += sum(len(rid.encode("utf-8")) for rid in removed_ids)
        total_bytes = control_bytes + payload_bytes
        reduction = (1.0 - total_bytes / full_sync_bytes) * 100.0 if full_sync_bytes > 0 else 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SyncDelta(
            states=states,
            removed_ids=removed_ids,
            source_root=source_tree.root_hash,
            target_root=target_tree.root_hash,
            direction=direction,
            stats=SyncStats(
                rounds=rounds,
                control_bytes=control_bytes,
                payload_bytes=payload_bytes,
                total_bytes=total_bytes,
                states_transferred=len(states),
                full_sync_bytes=full_sync_bytes,
                bandwidth_reduction_pct=reduction,
                elapsed_ms=elapsed_ms,
                nodes_compared=nodes_compared,
                buckets_transferred=buckets_transferred,
                root_matched=False,
            ),
        )

    l2r_delta = (
        _build_delta(
            "local_to_remote",
            local_tree,
            remote_tree,
            local_only_leaves,
            remote_only_leaves,
            include_removals_l2r,
            full_l2r,
        )
        if want_local_to_remote
        else None
    )
    r2l_delta = (
        _build_delta(
            "remote_to_local",
            remote_tree,
            local_tree,
            remote_only_leaves,
            local_only_leaves,
            include_removals_r2l,
            full_r2l,
        )
        if want_remote_to_local
        else None
    )
    return l2r_delta, r2l_delta


def sync_diff(
    local_tree: HilbertMerkleTree,
    remote_tree: HilbertMerkleTree,
    *,
    direction: SyncDirection = "local_to_remote",
    include_removals: bool = False,
) -> SyncDelta:
    """Compute a unidirectional :class:`SyncDelta` between two Merkle trees.

    Args:
        local_tree: Local peer's :class:`HilbertMerkleTree`.
        remote_tree: Remote peer's :class:`HilbertMerkleTree`.
        direction: ``"local_to_remote"`` (default) or ``"remote_to_local"``.
        include_removals: When True, include IDs present only on the target side
            (excluding any ID already present in source / ``delta.states`` so
            moved objects are never deleted).
    """
    if direction not in ("local_to_remote", "remote_to_local"):
        raise ValueError(
            f"direction must be 'local_to_remote' or 'remote_to_local', got {direction!r}"
        )
    if direction == "local_to_remote":
        l2r, _ = _compute_diff_pair(
            local_tree,
            remote_tree,
            want_local_to_remote=True,
            want_remote_to_local=False,
            include_removals_l2r=include_removals,
            include_removals_r2l=False,
        )
        assert l2r is not None
        return l2r

    _, r2l = _compute_diff_pair(
        local_tree,
        remote_tree,
        want_local_to_remote=False,
        want_remote_to_local=True,
        include_removals_l2r=False,
        include_removals_r2l=include_removals,
    )
    assert r2l is not None
    return r2l


def sync_bidirectional(
    tree_a: HilbertMerkleTree,
    tree_b: HilbertMerkleTree,
) -> tuple[SyncDelta, SyncDelta]:
    """Compute both ``(delta_a_to_b, delta_b_to_a)`` in a single traversal.

    Applying ``delta_b_to_a`` to peer A and ``delta_a_to_b`` to peer B converges
    both peers to the exact same state set and Merkle root hash.
    """
    a_to_b, b_to_a = _compute_diff_pair(
        tree_a,
        tree_b,
        want_local_to_remote=True,
        want_remote_to_local=True,
        include_removals_l2r=False,
        include_removals_r2l=False,
    )
    assert a_to_b is not None and b_to_a is not None
    return a_to_b, b_to_a


# ---------------------------------------------------------------------------
# Conflict-safe, idempotent delta application
# ---------------------------------------------------------------------------


def _deterministic_state_id(state: WorldState, hk: int, content_hash: bytes) -> str:
    seed = f"{content_hash.hex()}:{state.timestamp_ms}:{hk}"
    return str(uuid.uuid5(uuid.NAMESPACE_OID, seed))


def _state_conflict_key(
    state: WorldState,
    hk: int,
    conflict_key: ConflictKeyMode,
    key_fn: Callable[[WorldState], Hashable] | None,
) -> Hashable:
    if key_fn is not None:
        return key_fn(state)
    if conflict_key == "location":
        return ("hilbert", hk, state.scene_id)
    if conflict_key == "id":
        return ("id", state.id) if state.id else ("hilbert", hk, state.scene_id)
    raise ValueError(f"conflict_key must be 'id' or 'location', got {conflict_key!r}")


def _winner_rank(state: WorldState, hk: int, content_hash: bytes) -> tuple[int, int, bytes]:
    return (state.timestamp_ms, hk, content_hash)


def _merge_states(
    existing: list[WorldState],
    incoming: list[WorldState],
    removed_ids: Iterable[str],
    *,
    conflict_key: ConflictKeyMode,
    resolution_order: int,
    epoch_size_ms: int,
    key_fn: Callable[[WorldState], Hashable] | None,
) -> tuple[list[WorldState], list[WorldState], set[str]]:
    """Merge existing and incoming states using a strict total winner order.

    Returns ``(merged_sorted, states_to_upsert, ids_to_delete)``.
    """
    existing_hks = _batch_hilbert_keys(
        existing,
        resolution_order=resolution_order,
        epoch_size_ms=epoch_size_ms,
    )
    incoming_hks = _batch_hilbert_keys(
        incoming,
        resolution_order=resolution_order,
        epoch_size_ms=epoch_size_ms,
    )

    incoming_ids = {s.id for s in incoming if s.id}
    removed_set = {rid for rid in removed_ids if rid and rid not in incoming_ids}

    # Map conflict_key -> (state, hk, content_hash, rank, from_incoming)
    entries: dict[Hashable, tuple[WorldState, int, bytes, tuple[int, int, bytes], bool]] = {}
    ids_to_delete: set[str] = set()

    for state, hk in zip(existing, existing_hks, strict=True):
        if state.id and state.id in removed_set:
            ids_to_delete.add(state.id)
            continue
        ck = _state_conflict_key(state, hk, conflict_key, key_fn)
        ch = state_content_hash(state)
        rank = _winner_rank(state, hk, ch)
        prev = entries.get(ck)
        if prev is None:
            entries[ck] = (state, hk, ch, rank, False)
        elif rank > prev[3]:
            if prev[0].id and prev[0].id != state.id:
                ids_to_delete.add(prev[0].id)
            entries[ck] = (state, hk, ch, rank, False)
        elif prev[0].id and state.id and state.id != prev[0].id:
            ids_to_delete.add(state.id)

    upserts: list[WorldState] = []
    for state, hk in zip(incoming, incoming_hks, strict=True):
        ck = _state_conflict_key(state, hk, conflict_key, key_fn)
        ch = state_content_hash(state)
        rank = _winner_rank(state, hk, ch)
        prev = entries.get(ck)
        if prev is None:
            entries[ck] = (state, hk, ch, rank, True)
            upserts.append(state)
        elif rank > prev[3]:
            if prev[0].id and prev[0].id != state.id:
                ids_to_delete.add(prev[0].id)
            entries[ck] = (state, hk, ch, rank, True)
            upserts.append(state)
        # Equal rank: keep existing (idempotent no-op).

    # Never delete an ID that belongs to a surviving winner.
    surviving_ids = {entry[0].id for entry in entries.values() if entry[0].id}
    ids_to_delete -= surviving_ids

    # Deduplicate upserts if multiple incoming entries hit the same conflict key.
    dedup_upserts: list[WorldState] = [entry[0] for entry in entries.values() if entry[4]]

    merged_entries = sorted(
        entries.values(),
        key=lambda e: (e[1], e[0].timestamp_ms, e[0].id, e[2]),
    )
    merged_states = [entry[0] for entry in merged_entries]
    return merged_states, dedup_upserts, ids_to_delete


@overload
def apply_delta(
    target: LocalLociClient,
    delta: SyncDelta,
    *,
    conflict_key: ConflictKeyMode = "id",
    resolution_order: int = DEFAULT_RESOLUTION_ORDER,
    epoch_size_ms: int = DEFAULT_EPOCH_SIZE_MS,
    key_fn: Callable[[WorldState], Hashable] | None = None,
) -> int: ...


@overload
def apply_delta(
    target: Iterable[WorldState],
    delta: SyncDelta,
    *,
    conflict_key: ConflictKeyMode = "id",
    resolution_order: int = DEFAULT_RESOLUTION_ORDER,
    epoch_size_ms: int = DEFAULT_EPOCH_SIZE_MS,
    key_fn: Callable[[WorldState], Hashable] | None = None,
) -> list[WorldState]: ...


def apply_delta(
    target: LocalLociClient | Iterable[WorldState],
    delta: SyncDelta,
    *,
    conflict_key: ConflictKeyMode = "id",
    resolution_order: int = DEFAULT_RESOLUTION_ORDER,
    epoch_size_ms: int = DEFAULT_EPOCH_SIZE_MS,
    key_fn: Callable[[WorldState], Hashable] | None = None,
) -> int | list[WorldState]:
    """Apply a :class:`SyncDelta` idempotently with deterministic conflict resolution.

    When *target* is a :class:`~loci.local_client.LocalLociClient`, mutates the
    client's store in place (preserving exact state IDs, recomputing Hilbert
    payloads, and removing deleted/superseded IDs) and returns the number of
    states changed.

    When *target* is an iterable of :class:`~loci.schema.WorldState`, does not
    mutate the input and returns a new canonically sorted ``list[WorldState]``.
    """
    from loci.local_client import LocalLociClient, _payload_to_state, _state_to_payload

    if isinstance(target, LocalLociClient):
        for state in delta.states:
            target._validate_vector(state.vector)

        existing_hits = target._scroll_all(collection=target._data_collection)
        existing_states = [
            _payload_to_state(h["payload"], h["id"], h["vector"]) for h in existing_hits
        ]
        eff_epoch_ms = target._epoch_size_ms
        _, to_upsert, ids_to_delete = _merge_states(
            existing_states,
            list(delta.states),
            delta.removed_ids,
            conflict_key=conflict_key,
            resolution_order=resolution_order,
            epoch_size_ms=eff_epoch_ms,
            key_fn=key_fn,
        )

        if not to_upsert and not ids_to_delete:
            return 0

        changed = 0
        if ids_to_delete:
            changed += target._store.delete_points(
                target._data_collection,
                sorted(ids_to_delete),
            )

        if to_upsert:
            target._ensure_data_collection()
            points: list[dict[str, Any]] = []
            for state in to_upsert:
                ep = epoch_id(state.timestamp_ms, eff_epoch_ms)
                t_norm = target._normalise_time(state.timestamp_ms, ep)
                hilbert_ids = target._hilbert.encode(state.x, state.y, state.z, t_norm)
                if state.id:
                    point_id = state.id
                else:
                    hk = hilbert_key_for_state(
                        state,
                        resolution_order=resolution_order,
                        epoch_size_ms=eff_epoch_ms,
                    )
                    point_id = _deterministic_state_id(state, hk, state_content_hash(state))
                points.append(
                    {
                        "id": point_id,
                        "vector": state.vector,
                        "payload": _state_to_payload(state, hilbert_ids),
                    }
                )
            target._store.upsert(target._data_collection, points)
            changed += len(points)
            max_ts = max(s.timestamp_ms for s in to_upsert)
            min_ts = min(s.timestamp_ms for s in to_upsert)
            target._newest_timestamp_ms = max(target._newest_timestamp_ms, max_ts)
            if min_ts < target._min_inserted_since_check:
                target._min_inserted_since_check = min_ts

        return changed

    existing_list = list(target)
    merged, _, _ = _merge_states(
        existing_list,
        list(delta.states),
        delta.removed_ids,
        conflict_key=conflict_key,
        resolution_order=resolution_order,
        epoch_size_ms=epoch_size_ms,
        key_fn=key_fn,
    )
    return merged


__all__ = [
    "CONTENT_DOMAIN",
    "DEFAULT_BRANCHING_FACTOR",
    "DEFAULT_EPOCH_SIZE_MS",
    "DEFAULT_LEAF_BUCKET_SIZE",
    "DEFAULT_RESOLUTION_ORDER",
    "EMPTY_DOMAIN",
    "EMPTY_ROOT_HASH",
    "LEAF_DOMAIN",
    "NODE_DOMAIN",
    "HilbertMerkleTree",
    "MerkleLeaf",
    "SyncDelta",
    "SyncStats",
    "apply_delta",
    "canonical_state_bytes",
    "hilbert_key_for_state",
    "serialize_state",
    "state_content_hash",
    "sync_bidirectional",
    "sync_diff",
]
