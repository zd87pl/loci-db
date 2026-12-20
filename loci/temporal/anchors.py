"""Online two-tier spatial anchor memory with Ebbinghaus decay.

Complements the offline epoch-level modules in :mod:`loci.temporal`:

- :mod:`loci.temporal.consolidation` folds old raw epochs into per-scene
  k-means summaries in ``loci_summary``.
- :mod:`loci.temporal.decay` supplies score-level exponential decay
  (:func:`lambda_from_half_life`, :func:`decay_score`), reused directly here.
- :mod:`loci.temporal.retention` purges expired raw points by cutoff.

This module adds an online, deterministic, zero-wall-clock memory layer:

1. **Tier 1 — Working ring buffer**: bounded by ``ring_capacity`` and
   ``ring_window_ms`` for observations that do not yet match a live anchor.
2. **Tier 2 — Long-term spatial anchors**: keyed strictly by
   ``(scene_id, cell_id)`` (3D Hilbert cell).  A candidate pattern is promoted
   only when its cluster satisfies both ``min_hits`` and ``min_persist_ms``.
   Repeated observations matching a live anchor reinforce and compact directly
   in O(1) memory, bypassing the ring buffer.
3. **Ebbinghaus / exponential decay & forgetting**: anchor strength decays via
   :func:`~loci.temporal.decay.decay_score` with spaced-repetition stability
   growth capped at ``max_half_life_ms`` (``stability_growth=0.0`` reduces
   exactly to constant-rate exponential decay).
"""

from __future__ import annotations

import copy
import functools
import math
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from hilbertcurve.hilbertcurve import HilbertCurve

from loci.schema import WorldState
from loci.temporal.decay import decay_score, lambda_from_half_life

try:
    import loci_core as _rust

    _RUST_AVAILABLE = True
except ImportError:
    _RUST_AVAILABLE = False

# Rust packs 3D Hilbert distances into a u64, supporting orders 1..=21.
_RUST_MAX_ORDER_3D = 21
_ZERO_NORM_EPS = 1e-12

_CURVES_3D: dict[int, HilbertCurve] = {}
_CURVES_LOCK = threading.Lock()


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


def _grid_coords(x: float, y: float, z: float, order: int) -> tuple[int, int, int]:
    """Quantise normalised finite (x, y, z) to integer Hilbert grid coordinates."""
    for name, value in (("x", x), ("y", y), ("z", z)):
        if not math.isfinite(value):
            raise ValueError(f"coordinate '{name}' must be finite (got {value})")
    side = (1 << order) - 1
    return (
        max(0, min(side, int(round(x * side)))),
        max(0, min(side, int(round(y * side)))),
        max(0, min(side, int(round(z * side)))),
    )


@functools.lru_cache(maxsize=65536)
def _encode_grid_cell(ix: int, iy: int, iz: int, order: int) -> int:
    """Encode integer grid coordinates ``(ix, iy, iz)`` into a 3D Hilbert ID."""
    with _CURVES_LOCK:
        curve = _CURVES_3D.get(order)
        if curve is None:
            curve = HilbertCurve(p=order, n=3)
            _CURVES_3D[order] = curve
    return int(curve.distance_from_point([ix, iy, iz]))


@functools.lru_cache(maxsize=8192)
def _neighbor_cell_ids_for_grid(ix: int, iy: int, iz: int, order: int) -> tuple[int, ...]:
    """Return deduplicated 3D Hilbert IDs for the 1-ring around ``(ix, iy, iz)``."""
    side = (1 << order) - 1
    center_id = _encode_grid_cell(ix, iy, iz, order)
    seen = {center_id}
    ids = [center_id]
    for dx in (-1, 0, 1):
        nx = ix + dx
        if nx < 0 or nx > side:
            continue
        for dy in (-1, 0, 1):
            ny = iy + dy
            if ny < 0 or ny > side:
                continue
            for dz in (-1, 0, 1):
                nz = iz + dz
                if nz < 0 or nz > side or (dx == 0 and dy == 0 and dz == 0):
                    continue
                cid = _encode_grid_cell(nx, ny, nz, order)
                if cid not in seen:
                    seen.add(cid)
                    ids.append(cid)
    return tuple(ids)


def _in_neighbor_ring(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    """Return ``True`` when two integer grid cells are within Chebyshev distance 1."""
    return abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1 and abs(a[2] - b[2]) <= 1


def _encode_spatial_cell(x: float, y: float, z: float, order: int) -> int:
    """Encode a normalised (x, y, z) coordinate into a 3D Hilbert cell ID.

    Uses ``loci_core.encode_hilbert_3d`` when installed and ``order <= 21``,
    falling back to a cached :class:`HilbertCurve` with Python banker's
    rounding (bit-for-bit identical to Rust ``round_ties_even``).
    """
    for name, value in (("x", x), ("y", y), ("z", z)):
        if not math.isfinite(value):
            raise ValueError(f"coordinate '{name}' must be finite (got {value})")
    if _RUST_AVAILABLE and order <= _RUST_MAX_ORDER_3D:
        return int(_rust.encode_hilbert_3d(x, y, z, order))
    ix, iy, iz = _grid_coords(x, y, z, order)
    return _encode_grid_cell(ix, iy, iz, order)


def _copy_and_validate_vector(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert *vector* to a fresh contiguous float64 1D array and validate it."""
    arr = np.array(vector, dtype=np.float64, copy=True)
    if arr.ndim != 1:
        raise ValueError(f"vector must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("vector must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vector values must be finite")
    return arr


def _unit_vector(vec: np.ndarray) -> np.ndarray | None:
    """Return unit-length float64 copy of *vec*, or ``None`` if near zero norm."""
    norm = float(np.linalg.norm(vec))
    if norm <= _ZERO_NORM_EPS:
        return None
    unit: np.ndarray = vec / norm
    return unit


def _cosine_unit(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Cosine similarity between pre-normalised vectors (0.0 for zero norm)."""
    if a is None or b is None:
        return 0.0
    sim = float(np.dot(a, b))
    if sim > 1.0:
        return 1.0
    if sim < -1.0:
        return -1.0
    return sim


@dataclass(frozen=True)
class AnchorPolicy:
    """Configuration for :class:`AnchorMemory`.

    Attributes:
        ring_capacity: Maximum number of pending observations held in the
            working ring buffer.
        ring_window_ms: Maximum age in milliseconds for buffered observations
            relative to logical ``now_ms``. ``0`` disables age expiry.
        min_hits: Minimum cluster observations required for promotion.
        min_persist_ms: Minimum cluster dwell time (``max_ts - min_ts``) in
            milliseconds required for promotion. ``0`` enables hits-only mode.
        spatial_order: 3D Hilbert resolution order in ``[1, 21]``.
        merge_similarity: Minimum cosine similarity in ``(0, 1]`` to match an
            anchor or merge entries within the same ``(scene_id, cell_id)``.
        novelty_threshold: Novelty score threshold in ``[0, 1]`` for
            ``is_novel`` and ``is_persistent_novel``.
        base_half_life_ms: Base anchor decay half-life in milliseconds.
        stability_growth: Ebbinghaus stability multiplier applied to
            ``log1p(hit_count - 1)``. ``0.0`` gives constant-rate exponential
            decay.
        max_half_life_ms: Upper bound on effective half-life in milliseconds.
        reinforce_boost: Strength added on direct anchor reinforcement before
            clamping to ``1.0``.
        forget_threshold: Strength strictly below which an anchor is considered
            forgotten and eligible for pruning.
        max_anchors: Optional global cap on active anchors (lowest strength
            pruned first).
        max_anchors_per_cell: Optional per-cell cap on active anchors (lowest
            strength pruned first).
        weight_novelty_by_strength: When ``True``, scales matched similarity by
            the anchor's decayed strength when computing novelty score.
        auto_consolidate: When ``True``, :meth:`AnchorMemory.observe` evicts
            expired ring entries, prunes forgotten anchors, and promotes
            qualifying clusters inline.
        match_neighbor_cells: When ``True``, matches live anchors, candidate
            buffer clusters, and duplicate-anchor merging across the 1-ring of
            adjacent 3D Hilbert grid cells (up to 27 cells), preferring exact
            ``cell_id`` matches on similarity ties.
    """

    ring_capacity: int = 256
    ring_window_ms: int = 30_000
    min_hits: int = 3
    min_persist_ms: int = 2_000
    spatial_order: int = 4
    merge_similarity: float = 0.85
    novelty_threshold: float = 0.35
    base_half_life_ms: float = 3_600_000.0
    stability_growth: float = 0.5
    max_half_life_ms: float = 86_400_000.0
    reinforce_boost: float = 0.35
    forget_threshold: float = 0.1
    max_anchors: int | None = None
    max_anchors_per_cell: int | None = None
    weight_novelty_by_strength: bool = False
    auto_consolidate: bool = True
    match_neighbor_cells: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.ring_capacity, bool) or self.ring_capacity < 1:
            raise ValueError(f"ring_capacity must be >= 1, got {self.ring_capacity}")
        if isinstance(self.ring_window_ms, bool) or self.ring_window_ms < 0:
            raise ValueError(f"ring_window_ms must be >= 0, got {self.ring_window_ms}")
        if isinstance(self.min_hits, bool) or self.min_hits < 1:
            raise ValueError(f"min_hits must be >= 1, got {self.min_hits}")
        if isinstance(self.min_persist_ms, bool) or self.min_persist_ms < 0:
            raise ValueError(f"min_persist_ms must be >= 0, got {self.min_persist_ms}")
        if isinstance(self.spatial_order, bool) or not (
            1 <= self.spatial_order <= _RUST_MAX_ORDER_3D
        ):
            raise ValueError(
                f"spatial_order must be in [1, {_RUST_MAX_ORDER_3D}], got {self.spatial_order}"
            )
        if not math.isfinite(self.merge_similarity) or not (0.0 < self.merge_similarity <= 1.0):
            raise ValueError(
                f"merge_similarity must be finite and in (0, 1], got {self.merge_similarity}"
            )
        if not math.isfinite(self.novelty_threshold) or not (0.0 <= self.novelty_threshold <= 1.0):
            raise ValueError(
                f"novelty_threshold must be finite and in [0, 1], got {self.novelty_threshold}"
            )
        if not math.isfinite(self.base_half_life_ms) or self.base_half_life_ms <= 0.0:
            raise ValueError(
                f"base_half_life_ms must be finite and > 0, got {self.base_half_life_ms}"
            )
        if not math.isfinite(self.stability_growth) or self.stability_growth < 0.0:
            raise ValueError(
                f"stability_growth must be finite and >= 0, got {self.stability_growth}"
            )
        if (
            not math.isfinite(self.max_half_life_ms)
            or self.max_half_life_ms < self.base_half_life_ms
        ):
            raise ValueError(
                f"max_half_life_ms must be finite and >= base_half_life_ms "
                f"({self.base_half_life_ms}), got {self.max_half_life_ms}"
            )
        if not math.isfinite(self.reinforce_boost) or not (0.0 <= self.reinforce_boost <= 1.0):
            raise ValueError(
                f"reinforce_boost must be finite and in [0, 1], got {self.reinforce_boost}"
            )
        if not math.isfinite(self.forget_threshold) or not (0.0 <= self.forget_threshold < 1.0):
            raise ValueError(
                f"forget_threshold must be finite and in [0, 1), got {self.forget_threshold}"
            )
        if self.max_anchors is not None and (
            isinstance(self.max_anchors, bool) or self.max_anchors < 1
        ):
            raise ValueError(f"max_anchors must be >= 1 or None, got {self.max_anchors}")
        if self.max_anchors_per_cell is not None and (
            isinstance(self.max_anchors_per_cell, bool) or self.max_anchors_per_cell < 1
        ):
            raise ValueError(
                f"max_anchors_per_cell must be >= 1 or None, got {self.max_anchors_per_cell}"
            )
        if not isinstance(self.match_neighbor_cells, bool):
            raise ValueError(
                f"match_neighbor_cells must be a bool, got {self.match_neighbor_cells!r}"
            )


@dataclass
class SpatialAnchor:
    """Detached snapshot of a consolidated long-term spatial anchor."""

    anchor_id: str
    scene_id: str
    cell_id: int
    x: float
    y: float
    z: float
    vector: list[float]
    first_seen_ms: int
    last_seen_ms: int
    hit_count: int
    strength: float
    effective_half_life_ms: float
    confidence: float = 1.0
    scale_level: str = "patch"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_world_state(self) -> WorldState:
        """Return a detached :class:`WorldState` representing this anchor."""
        return WorldState(
            x=self.x,
            y=self.y,
            z=self.z,
            timestamp_ms=self.last_seen_ms,
            vector=list(self.vector),
            scene_id=self.scene_id,
            scale_level=self.scale_level,
            confidence=self.confidence,
            metadata=copy.deepcopy(self.metadata),
            id=self.anchor_id,
        )


@dataclass(frozen=True)
class NoveltyResult:
    """Novelty evaluation against live long-term anchors and buffer candidates."""

    score: float
    persistent_score: float
    is_novel: bool
    is_persistent_novel: bool
    best_similarity: float
    matched_anchor_id: str | None
    matched_anchor_strength: float
    cell_id: int
    candidate_hits: int
    candidate_dwell_ms: int


@dataclass(frozen=True)
class ObservationResult:
    """Outcome of a single :meth:`AnchorMemory.observe` call."""

    action: Literal["buffered", "promoted", "reinforced", "evicted"]
    anchor_id: str | None
    cell_id: int
    novelty: NoveltyResult
    buffer_size: int
    active_anchors: int
    evicted: int
    forgotten: int


@dataclass(frozen=True)
class ConsolidationReport:
    """Summary returned by :meth:`AnchorMemory.consolidate` and ``compact``."""

    now_ms: int
    promoted: int
    merged: int
    forgotten: int
    evicted: int
    active_anchors: int
    buffer_size: int


@dataclass(frozen=True)
class AnchorStats:
    """Telemetry snapshot returned by :meth:`AnchorMemory.stats`."""

    now_ms: int
    observations_seen: int
    buffer_size: int
    buffer_capacity: int
    active_anchors: int
    total_hits_compacted: int
    total_promoted: int
    total_reinforced: int
    total_merged: int
    total_forgotten: int
    total_evicted: int
    compression_ratio: float
    mean_strength: float


@dataclass
class _BufferEntry:
    seq: int
    scene_id: str
    cell_id: int
    x: float
    y: float
    z: float
    timestamp_ms: int
    vector: np.ndarray
    unit_vector: np.ndarray | None
    confidence: float
    scale_level: str
    metadata: dict[str, Any]


@dataclass
class _CandidateCluster:
    entries: list[_BufferEntry]
    vec_sum: np.ndarray
    unit_vector: np.ndarray | None
    x_sum: float
    y_sum: float
    z_sum: float
    min_ts: int
    max_ts: int

    def add(self, entry: _BufferEntry) -> None:
        self.entries.append(entry)
        n = len(self.entries)
        self.vec_sum = self.vec_sum + entry.vector
        self.unit_vector = _unit_vector(self.vec_sum / n)
        self.x_sum += entry.x
        self.y_sum += entry.y
        self.z_sum += entry.z
        if entry.timestamp_ms < self.min_ts:
            self.min_ts = entry.timestamp_ms
        if entry.timestamp_ms > self.max_ts:
            self.max_ts = entry.timestamp_ms

    def centroid_coords(self, order: int) -> tuple[int, int, int]:
        n = len(self.entries)
        return _grid_coords(self.x_sum / n, self.y_sum / n, self.z_sum / n, order)


@dataclass
class _AnchorRecord:
    anchor_id: str
    scene_id: str
    cell_id: int
    x: float
    y: float
    z: float
    vector: np.ndarray
    unit_vector: np.ndarray | None
    first_seen_ms: int
    last_seen_ms: int
    strength_ms: int
    hit_count: int
    strength: float
    confidence: float
    scale_level: str
    metadata: dict[str, Any]


def _cluster_entries(
    entries: Sequence[_BufferEntry],
    merge_similarity: float,
    *,
    spatial_order: int | None = None,
) -> list[_CandidateCluster]:
    """Deterministically group entries in ascending ``(timestamp_ms, seq)`` order.

    When *spatial_order* is given, entries may only join a cluster whose
    centroid grid cell lies within Chebyshev distance 1, avoiding unbounded
    transitive chaining across distant cells.
    """
    ordered = sorted(entries, key=lambda e: (e.timestamp_ms, e.seq))
    clusters: list[_CandidateCluster] = []
    cluster_grid: list[tuple[int, int, int]] = []
    cluster_cell: list[int] = []
    for entry in ordered:
        entry_grid = (
            _grid_coords(entry.x, entry.y, entry.z, spatial_order)
            if spatial_order is not None
            else None
        )
        best_idx = -1
        best_sim = -math.inf
        best_is_not_exact = 2
        for idx, cluster in enumerate(clusters):
            if entry_grid is not None and not _in_neighbor_ring(entry_grid, cluster_grid[idx]):
                continue
            sim = _cosine_unit(entry.unit_vector, cluster.unit_vector)
            if sim < merge_similarity:
                continue
            is_not_exact = (
                0 if spatial_order is not None and entry.cell_id == cluster_cell[idx] else 1
            )
            if sim > best_sim or (sim == best_sim and is_not_exact < best_is_not_exact):
                best_sim = sim
                best_is_not_exact = is_not_exact
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].add(entry)
            if spatial_order is not None:
                gx, gy, gz = clusters[best_idx].centroid_coords(spatial_order)
                cluster_grid[best_idx] = (gx, gy, gz)
                cluster_cell[best_idx] = _encode_grid_cell(gx, gy, gz, spatial_order)
        else:
            clusters.append(
                _CandidateCluster(
                    entries=[entry],
                    vec_sum=entry.vector.copy(),
                    unit_vector=entry.unit_vector,
                    x_sum=entry.x,
                    y_sum=entry.y,
                    z_sum=entry.z,
                    min_ts=entry.timestamp_ms,
                    max_ts=entry.timestamp_ms,
                )
            )
            if entry_grid is not None:
                cluster_grid.append(entry_grid)
                cluster_cell.append(entry.cell_id)
    return clusters


class AnchorMemory:
    """Thread-safe, deterministic two-tier spatial anchor memory.

    No wall-clock calls are made anywhere in this class.  An internal monotonic
    logical clock advances from ``state.timestamp_ms`` and explicit ``now_ms``
    arguments passed to mutating methods.  Read-only methods (:meth:`novelty`,
    :meth:`anchors`, :meth:`stats`) never mutate internal state or counters.
    """

    def __init__(self, policy: AnchorPolicy | None = None) -> None:
        self._policy = policy if policy is not None else AnchorPolicy()
        self._lock = threading.RLock()
        self._buffer: deque[_BufferEntry] = deque(maxlen=self._policy.ring_capacity)
        self._anchors: dict[str, _AnchorRecord] = {}
        self._cell_anchors: dict[tuple[str, int], list[str]] = {}
        self._clock_ms = 0
        self._vector_dim: int | None = None
        self._next_seq = 0
        self._next_anchor_seq = 1
        self._observations_seen = 0
        self._total_hits_compacted = 0
        self._total_promoted = 0
        self._total_reinforced = 0
        self._total_merged = 0
        self._total_forgotten = 0
        self._total_evicted = 0

    @property
    def policy(self) -> AnchorPolicy:
        """Return the immutable policy governing this memory instance."""
        return self._policy

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def observe(
        self,
        state: WorldState,
        *,
        now_ms: int | None = None,
    ) -> ObservationResult:
        """Ingest one observation into the two-tier spatial anchor memory."""
        with self._lock:
            vec, cell_id = self._validate_state(state, now_ms=now_ms, commit_dim=True)
            unit = _unit_vector(vec)
            ts = state.timestamp_ms
            if now_ms is not None:
                self._clock_ms = max(self._clock_ms, ts, now_ms)
            else:
                self._clock_ms = max(self._clock_ms, ts)
            ref_now = self._clock_ms

            self._observations_seen += 1
            evicted = 0
            forgotten = 0
            if self._policy.auto_consolidate:
                evicted += self._evict_expired(ref_now)
                forgotten += self._prune_forgotten_anchors(ref_now)

            key = (state.scene_id, cell_id)
            candidate_cell_ids = self._candidate_cell_ids(state.x, state.y, state.z, cell_id)
            match_rec, match_sim, match_strength = self._find_best_live_anchor(
                key,
                unit,
                ref_now,
                require_merge=True,
                candidate_cell_ids=candidate_cell_ids,
            )
            if match_rec is not None:
                novelty = self._build_novelty(
                    cell_id=cell_id,
                    best_sim=match_sim,
                    best_anchor_id=match_rec.anchor_id,
                    best_strength=match_strength,
                    candidate_hits=0,
                    candidate_dwell_ms=0,
                    matched_live=True,
                )
                self._reinforce_anchor(match_rec, state, vec, ref_now)
                self._total_reinforced += 1
                self._total_hits_compacted += 1
                return ObservationResult(
                    action="reinforced",
                    anchor_id=match_rec.anchor_id,
                    cell_id=cell_id,
                    novelty=novelty,
                    buffer_size=len(self._buffer),
                    active_anchors=len(self._anchors)
                    if self._policy.auto_consolidate
                    else self._count_live_anchors(ref_now),
                    evicted=evicted,
                    forgotten=forgotten,
                )

            # Best non-merge live anchor for novelty scoring.
            best_rec, best_sim, best_strength = self._find_best_live_anchor(
                key,
                unit,
                ref_now,
                require_merge=False,
                candidate_cell_ids=candidate_cell_ids,
            )
            best_anchor_id = best_rec.anchor_id if best_rec is not None else None

            if self._is_stale(ts, ref_now):
                evicted += 1
                self._total_evicted += 1
                novelty = self._build_novelty(
                    cell_id=cell_id,
                    best_sim=best_sim,
                    best_anchor_id=best_anchor_id,
                    best_strength=best_strength,
                    candidate_hits=0,
                    candidate_dwell_ms=0,
                    matched_live=False,
                )
                return ObservationResult(
                    action="evicted",
                    anchor_id=None,
                    cell_id=cell_id,
                    novelty=novelty,
                    buffer_size=len(self._buffer),
                    active_anchors=len(self._anchors)
                    if self._policy.auto_consolidate
                    else self._count_live_anchors(ref_now),
                    evicted=evicted,
                    forgotten=forgotten,
                )

            entry = _BufferEntry(
                seq=self._next_seq,
                scene_id=state.scene_id,
                cell_id=cell_id,
                x=state.x,
                y=state.y,
                z=state.z,
                timestamp_ms=ts,
                vector=vec,
                unit_vector=unit,
                confidence=state.confidence,
                scale_level=state.scale_level,
                metadata=copy.deepcopy(state.metadata),
            )
            self._next_seq += 1

            candidate_cluster = self._find_candidate_cluster(
                key, entry, ref_now, candidate_cell_ids=candidate_cell_ids
            )
            candidate_hits = len(candidate_cluster.entries)
            candidate_dwell_ms = candidate_cluster.max_ts - candidate_cluster.min_ts

            # Score BEFORE promoting and clearing cluster entries.
            novelty = self._build_novelty(
                cell_id=cell_id,
                best_sim=best_sim,
                best_anchor_id=best_anchor_id,
                best_strength=best_strength,
                candidate_hits=candidate_hits,
                candidate_dwell_ms=candidate_dwell_ms,
                matched_live=False,
            )

            meets_persistence = (
                candidate_hits >= self._policy.min_hits
                and candidate_dwell_ms >= self._policy.min_persist_ms
            )
            if meets_persistence and self._policy.auto_consolidate:
                consumed = {e.seq for e in candidate_cluster.entries if e.seq != entry.seq}
                if consumed:
                    self._buffer = deque(
                        (e for e in self._buffer if e.seq not in consumed),
                        maxlen=self._policy.ring_capacity,
                    )
                anchor = self._promote_cluster(key, candidate_cluster)
                if self._policy.match_neighbor_cells:
                    merged_map = self._merge_scene_duplicates(
                        key[0], ref_now, seed_anchor_id=anchor.anchor_id
                    )
                    anchor_id = merged_map.get(anchor.anchor_id, anchor.anchor_id)
                    survivor_cell = self._anchors[anchor_id].cell_id
                    forgotten += self._enforce_caps(ref_now, cell_key=(key[0], survivor_cell))
                else:
                    merged_map = self._merge_duplicates_in_cell(key, ref_now)
                    anchor_id = merged_map.get(anchor.anchor_id, anchor.anchor_id)
                    forgotten += self._enforce_caps(ref_now, cell_key=key)
                return ObservationResult(
                    action="promoted",
                    anchor_id=anchor_id,
                    cell_id=cell_id,
                    novelty=novelty,
                    buffer_size=len(self._buffer),
                    active_anchors=len(self._anchors),
                    evicted=evicted,
                    forgotten=forgotten,
                )

            if len(self._buffer) == self._policy.ring_capacity:
                evicted += 1
                self._total_evicted += 1
            self._buffer.append(entry)
            return ObservationResult(
                action="buffered",
                anchor_id=None,
                cell_id=cell_id,
                novelty=novelty,
                buffer_size=len(self._buffer),
                active_anchors=len(self._anchors)
                if self._policy.auto_consolidate
                else self._count_live_anchors(ref_now),
                evicted=evicted,
                forgotten=forgotten,
            )

    def consolidate(self, *, now_ms: int | None = None) -> ConsolidationReport:
        """Run a full two-tier consolidation cycle.

        Order: evict expired ring entries -> decay/prune forgotten anchors ->
        deterministically cluster and promote eligible ring clusters -> merge
        drifted-together duplicate anchors -> enforce anchor caps.
        """
        with self._lock:
            ref_now = self._advance_clock(now_ms)
            evicted = self._evict_expired(ref_now)
            forgotten = self._prune_forgotten_anchors(ref_now)
            promoted = self._promote_all_eligible(ref_now)
            merged = self._merge_all_duplicates(ref_now)
            forgotten += self._enforce_caps(ref_now)
            return ConsolidationReport(
                now_ms=ref_now,
                promoted=promoted,
                merged=merged,
                forgotten=forgotten,
                evicted=evicted,
                active_anchors=len(self._anchors),
                buffer_size=len(self._buffer),
            )

    def compact(self, *, now_ms: int | None = None) -> ConsolidationReport:
        """Run anchor-tier maintenance only (no ring-buffer promotion)."""
        with self._lock:
            ref_now = self._advance_clock(now_ms)
            forgotten = self._prune_forgotten_anchors(ref_now)
            merged = self._merge_all_duplicates(ref_now)
            forgotten += self._enforce_caps(ref_now)
            return ConsolidationReport(
                now_ms=ref_now,
                promoted=0,
                merged=merged,
                forgotten=forgotten,
                evicted=0,
                active_anchors=len(self._anchors),
                buffer_size=len(self._buffer),
            )

    def novelty(
        self,
        state: WorldState,
        *,
        now_ms: int | None = None,
    ) -> NoveltyResult:
        """Evaluate novelty strictly read-only without mutating state or counters."""
        with self._lock:
            vec, cell_id = self._validate_state(state, now_ms=now_ms, commit_dim=False)
            unit = _unit_vector(vec)
            ts = state.timestamp_ms
            ref_now = max(self._clock_ms, ts) if now_ms is None else now_ms
            key = (state.scene_id, cell_id)
            candidate_cell_ids = self._candidate_cell_ids(state.x, state.y, state.z, cell_id)

            match_rec, match_sim, match_strength = self._find_best_live_anchor(
                key,
                unit,
                ref_now,
                require_merge=True,
                candidate_cell_ids=candidate_cell_ids,
            )
            if match_rec is not None:
                return self._build_novelty(
                    cell_id=cell_id,
                    best_sim=match_sim,
                    best_anchor_id=match_rec.anchor_id,
                    best_strength=match_strength,
                    candidate_hits=0,
                    candidate_dwell_ms=0,
                    matched_live=True,
                )

            best_rec, best_sim, best_strength = self._find_best_live_anchor(
                key,
                unit,
                ref_now,
                require_merge=False,
                candidate_cell_ids=candidate_cell_ids,
            )
            best_anchor_id = best_rec.anchor_id if best_rec is not None else None

            if self._is_stale(ts, ref_now):
                return self._build_novelty(
                    cell_id=cell_id,
                    best_sim=best_sim,
                    best_anchor_id=best_anchor_id,
                    best_strength=best_strength,
                    candidate_hits=0,
                    candidate_dwell_ms=0,
                    matched_live=False,
                )

            hypothetical = _BufferEntry(
                seq=self._next_seq,
                scene_id=state.scene_id,
                cell_id=cell_id,
                x=state.x,
                y=state.y,
                z=state.z,
                timestamp_ms=ts,
                vector=vec,
                unit_vector=unit,
                confidence=state.confidence,
                scale_level=state.scale_level,
                metadata=state.metadata,
            )
            cluster = self._find_candidate_cluster(
                key, hypothetical, ref_now, candidate_cell_ids=candidate_cell_ids
            )
            return self._build_novelty(
                cell_id=cell_id,
                best_sim=best_sim,
                best_anchor_id=best_anchor_id,
                best_strength=best_strength,
                candidate_hits=len(cluster.entries),
                candidate_dwell_ms=cluster.max_ts - cluster.min_ts,
                matched_live=False,
            )

    def anchors(
        self,
        *,
        now_ms: int | None = None,
        scene_id: str | None = None,
        include_forgotten: bool = False,
    ) -> list[SpatialAnchor]:
        """Return detached :class:`SpatialAnchor` snapshots without mutating state."""
        with self._lock:
            if now_ms is not None:
                _validate_non_negative_int(now_ms, "now_ms")
                ref_now = now_ms
            else:
                ref_now = self._clock_ms
            items: list[tuple[tuple[float, int, int, str], SpatialAnchor]] = []
            for rec in self._anchors.values():
                if scene_id is not None and rec.scene_id != scene_id:
                    continue
                strength = self._decayed_strength(rec, ref_now)
                if not include_forgotten and strength < self._policy.forget_threshold:
                    continue
                snap = SpatialAnchor(
                    anchor_id=rec.anchor_id,
                    scene_id=rec.scene_id,
                    cell_id=rec.cell_id,
                    x=rec.x,
                    y=rec.y,
                    z=rec.z,
                    vector=rec.vector.tolist(),
                    first_seen_ms=rec.first_seen_ms,
                    last_seen_ms=rec.last_seen_ms,
                    hit_count=rec.hit_count,
                    strength=strength,
                    effective_half_life_ms=self._effective_half_life_ms(rec.hit_count),
                    confidence=rec.confidence,
                    scale_level=rec.scale_level,
                    metadata=copy.deepcopy(rec.metadata),
                )
                sort_key = (-strength, -rec.hit_count, rec.first_seen_ms, rec.anchor_id)
                items.append((sort_key, snap))
            items.sort(key=lambda pair: pair[0])
            return [snap for _, snap in items]

    def stats(self, *, now_ms: int | None = None) -> AnchorStats:
        """Return read-only telemetry counters and compression metrics."""
        with self._lock:
            if now_ms is not None:
                _validate_non_negative_int(now_ms, "now_ms")
                ref_now = now_ms
            else:
                ref_now = self._clock_ms
            live_strengths = [
                strength
                for rec in self._anchors.values()
                if (strength := self._decayed_strength(rec, ref_now))
                >= self._policy.forget_threshold
            ]
            active_count = len(live_strengths)
            buffer_size = len(self._buffer)
            retained = active_count + buffer_size
            if retained == 0:
                compression_ratio = (
                    1.0 if self._observations_seen == 0 else float(self._observations_seen)
                )
            else:
                compression_ratio = self._observations_seen / retained
            mean_strength = sum(live_strengths) / active_count if active_count > 0 else 0.0
            return AnchorStats(
                now_ms=ref_now,
                observations_seen=self._observations_seen,
                buffer_size=buffer_size,
                buffer_capacity=self._policy.ring_capacity,
                active_anchors=active_count,
                total_hits_compacted=self._total_hits_compacted,
                total_promoted=self._total_promoted,
                total_reinforced=self._total_reinforced,
                total_merged=self._total_merged,
                total_forgotten=self._total_forgotten,
                total_evicted=self._total_evicted,
                compression_ratio=compression_ratio,
                mean_strength=mean_strength,
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_state(
        self,
        state: WorldState,
        *,
        now_ms: int | None,
        commit_dim: bool,
    ) -> tuple[np.ndarray, int]:
        if now_ms is not None:
            _validate_non_negative_int(now_ms, "now_ms")
        _validate_non_negative_int(state.timestamp_ms, "timestamp_ms")
        if not math.isfinite(state.confidence):
            raise ValueError(f"confidence must be finite (got {state.confidence})")
        vec = _copy_and_validate_vector(state.vector)
        if self._vector_dim is not None and vec.size != self._vector_dim:
            raise ValueError(f"vector has dimension {vec.size}, expected {self._vector_dim}")
        cell_id = _encode_spatial_cell(state.x, state.y, state.z, self._policy.spatial_order)
        if commit_dim and self._vector_dim is None:
            self._vector_dim = int(vec.size)
        return vec, cell_id

    def _advance_clock(self, now_ms: int | None) -> int:
        if now_ms is not None:
            _validate_non_negative_int(now_ms, "now_ms")
            self._clock_ms = max(self._clock_ms, now_ms)
        return self._clock_ms

    def _effective_half_life_ms(self, hit_count: int) -> float:
        bonus = self._policy.stability_growth * math.log1p(max(0, hit_count - 1))
        return min(self._policy.max_half_life_ms, self._policy.base_half_life_ms * (1.0 + bonus))

    def _effective_lambda(self, hit_count: int) -> float:
        return lambda_from_half_life(self._effective_half_life_ms(hit_count))

    def _decayed_strength(self, record: _AnchorRecord, ref_now: int) -> float:
        age_ms = max(0, ref_now - record.strength_ms)
        if age_ms == 0:
            return record.strength
        return decay_score(record.strength, float(age_ms), self._effective_lambda(record.hit_count))

    def _decay_record_in_place(self, record: _AnchorRecord, ref_now: int) -> float:
        age_ms = max(0, ref_now - record.strength_ms)
        if age_ms > 0:
            record.strength = decay_score(
                record.strength, float(age_ms), self._effective_lambda(record.hit_count)
            )
            record.strength_ms = ref_now
        return record.strength

    def _is_stale(self, timestamp_ms: int, ref_now: int) -> bool:
        return (
            self._policy.ring_window_ms > 0 and timestamp_ms < ref_now - self._policy.ring_window_ms
        )

    def _evict_expired(self, ref_now: int) -> int:
        if self._policy.ring_window_ms == 0 or not self._buffer:
            return 0
        cutoff = ref_now - self._policy.ring_window_ms
        kept = deque(
            (entry for entry in self._buffer if entry.timestamp_ms >= cutoff),
            maxlen=self._policy.ring_capacity,
        )
        evicted = len(self._buffer) - len(kept)
        if evicted:
            self._buffer = kept
            self._total_evicted += evicted
        return evicted

    def _prune_forgotten_anchors(self, ref_now: int) -> int:
        forgotten = 0
        for anchor_id in list(self._anchors):
            rec = self._anchors[anchor_id]
            strength = self._decay_record_in_place(rec, ref_now)
            if strength < self._policy.forget_threshold:
                self._remove_anchor(anchor_id)
                forgotten += 1
        if forgotten:
            self._total_forgotten += forgotten
        return forgotten

    def _remove_anchor(self, anchor_id: str) -> None:
        rec = self._anchors.pop(anchor_id)
        key = (rec.scene_id, rec.cell_id)
        ids = self._cell_anchors.get(key)
        if ids is not None:
            ids.remove(anchor_id)
            if not ids:
                del self._cell_anchors[key]

    def _count_live_anchors(self, ref_now: int) -> int:
        return sum(
            1
            for rec in self._anchors.values()
            if self._decayed_strength(rec, ref_now) >= self._policy.forget_threshold
        )

    def _candidate_cell_ids(
        self, x: float, y: float, z: float, exact_cell_id: int
    ) -> tuple[int, ...] | None:
        if not self._policy.match_neighbor_cells:
            return None
        ix, iy, iz = _grid_coords(x, y, z, self._policy.spatial_order)
        return _neighbor_cell_ids_for_grid(ix, iy, iz, self._policy.spatial_order)

    def _reindex_anchor_cell(self, record: _AnchorRecord) -> None:
        new_cell_id = _encode_spatial_cell(record.x, record.y, record.z, self._policy.spatial_order)
        if new_cell_id == record.cell_id:
            return
        old_key = (record.scene_id, record.cell_id)
        old_ids = self._cell_anchors.get(old_key)
        if old_ids is not None:
            old_ids.remove(record.anchor_id)
            if not old_ids:
                del self._cell_anchors[old_key]
        record.cell_id = new_cell_id
        self._cell_anchors.setdefault((record.scene_id, new_cell_id), []).append(record.anchor_id)

    def _find_best_live_anchor(
        self,
        key: tuple[str, int],
        unit: np.ndarray | None,
        ref_now: int,
        *,
        require_merge: bool,
        candidate_cell_ids: tuple[int, ...] | None = None,
    ) -> tuple[_AnchorRecord | None, float, float]:
        scene_id, exact_cell_id = key
        if candidate_cell_ids is None:
            ids = self._cell_anchors.get(key)
            if not ids:
                return None, 0.0, 0.0
            candidates: list[tuple[int, str]] = [(0, aid) for aid in ids]
        else:
            candidates = []
            for cid in candidate_cell_ids:
                cell_ids = self._cell_anchors.get((scene_id, cid))
                if not cell_ids:
                    continue
                is_not_exact = 0 if cid == exact_cell_id else 1
                candidates.extend((is_not_exact, aid) for aid in cell_ids)
            if not candidates:
                return None, 0.0, 0.0
        best_rec: _AnchorRecord | None = None
        best_score_sim = -math.inf
        best_raw_sim = 0.0
        best_strength = 0.0
        best_tie: tuple[int, float, int, int, str] = (0, 0.0, 0, 0, "")
        for is_not_exact, anchor_id in candidates:
            rec = self._anchors[anchor_id]
            strength = self._decayed_strength(rec, ref_now)
            if strength < self._policy.forget_threshold:
                continue
            raw_sim = _cosine_unit(unit, rec.unit_vector)
            if require_merge and raw_sim < self._policy.merge_similarity:
                continue
            if require_merge or not self._policy.weight_novelty_by_strength:
                rank_sim = raw_sim
            else:
                rank_sim = max(0.0, raw_sim) * strength
            tie = (is_not_exact, -strength, -rec.hit_count, rec.first_seen_ms, rec.anchor_id)
            if (
                best_rec is None
                or rank_sim > best_score_sim
                or (rank_sim == best_score_sim and tie < best_tie)
            ):
                best_rec = rec
                best_score_sim = rank_sim
                best_raw_sim = raw_sim
                best_strength = strength
                best_tie = tie
        if best_rec is None:
            return None, 0.0, 0.0
        return best_rec, best_raw_sim, best_strength

    def _build_novelty(
        self,
        *,
        cell_id: int,
        best_sim: float,
        best_anchor_id: str | None,
        best_strength: float,
        candidate_hits: int,
        candidate_dwell_ms: int,
        matched_live: bool,
    ) -> NoveltyResult:
        if best_anchor_id is None:
            score = 1.0
        else:
            effective_sim = max(0.0, best_sim)
            if self._policy.weight_novelty_by_strength:
                effective_sim *= best_strength
            score = min(1.0, max(0.0, 1.0 - effective_sim))
        is_novel = score >= self._policy.novelty_threshold
        meets_persistence = (
            not matched_live
            and candidate_hits >= self._policy.min_hits
            and candidate_dwell_ms >= self._policy.min_persist_ms
        )
        persistent_score = score if meets_persistence else 0.0
        is_persistent_novel = meets_persistence and is_novel
        return NoveltyResult(
            score=score,
            persistent_score=persistent_score,
            is_novel=is_novel,
            is_persistent_novel=is_persistent_novel,
            best_similarity=best_sim,
            matched_anchor_id=best_anchor_id,
            matched_anchor_strength=best_strength,
            cell_id=cell_id,
            candidate_hits=candidate_hits,
            candidate_dwell_ms=candidate_dwell_ms,
        )

    def _reinforce_anchor(
        self,
        record: _AnchorRecord,
        state: WorldState,
        vec: np.ndarray,
        ref_now: int,
    ) -> None:
        decayed = self._decay_record_in_place(record, ref_now)
        record.strength = min(1.0, decayed + self._policy.reinforce_boost)
        record.strength_ms = max(record.strength_ms, ref_now)
        new_count = record.hit_count + 1
        inv = 1.0 / new_count
        record.x += (state.x - record.x) * inv
        record.y += (state.y - record.y) * inv
        record.z += (state.z - record.z) * inv
        record.confidence += (state.confidence - record.confidence) * inv
        record.vector = record.vector + (vec - record.vector) * inv
        record.unit_vector = _unit_vector(record.vector)
        record.hit_count = new_count
        record.first_seen_ms = min(record.first_seen_ms, state.timestamp_ms)
        if state.timestamp_ms >= record.last_seen_ms:
            record.last_seen_ms = state.timestamp_ms
            record.scale_level = state.scale_level
            record.metadata = copy.deepcopy(state.metadata)
        if self._policy.match_neighbor_cells:
            self._reindex_anchor_cell(record)

    def _find_candidate_cluster(
        self,
        key: tuple[str, int],
        entry: _BufferEntry,
        ref_now: int,
        *,
        candidate_cell_ids: tuple[int, ...] | None = None,
    ) -> _CandidateCluster:
        scene_id, cell_id = key
        cutoff = ref_now - self._policy.ring_window_ms if self._policy.ring_window_ms > 0 else 0
        if candidate_cell_ids is None:
            cell_entries = [
                e
                for e in self._buffer
                if e.scene_id == scene_id
                and e.cell_id == cell_id
                and (self._policy.ring_window_ms == 0 or e.timestamp_ms >= cutoff)
            ]
            cell_entries.append(entry)
            clusters = _cluster_entries(cell_entries, self._policy.merge_similarity)
        else:
            neighbor_set = set(candidate_cell_ids)
            cell_entries = [
                e
                for e in self._buffer
                if e.scene_id == scene_id
                and e.cell_id in neighbor_set
                and (self._policy.ring_window_ms == 0 or e.timestamp_ms >= cutoff)
            ]
            cell_entries.append(entry)
            clusters = _cluster_entries(
                cell_entries,
                self._policy.merge_similarity,
                spatial_order=self._policy.spatial_order,
            )
        for cluster in clusters:
            if any(e.seq == entry.seq for e in cluster.entries):
                return cluster
        raise RuntimeError("candidate entry missing from clustered results")

    def _promote_cluster(
        self,
        key: tuple[str, int],
        cluster: _CandidateCluster,
    ) -> _AnchorRecord:
        scene_id, cell_id = key
        entries = cluster.entries
        count = len(entries)
        mean_vec = cluster.vec_sum / count
        mean_x = sum(e.x for e in entries) / count
        mean_y = sum(e.y for e in entries) / count
        mean_z = sum(e.z for e in entries) / count
        anchor_cell_id = (
            _encode_spatial_cell(mean_x, mean_y, mean_z, self._policy.spatial_order)
            if self._policy.match_neighbor_cells
            else cell_id
        )
        latest = entries[-1]
        anchor_id = f"anchor-{self._next_anchor_seq:06d}"
        self._next_anchor_seq += 1
        rec = _AnchorRecord(
            anchor_id=anchor_id,
            scene_id=scene_id,
            cell_id=anchor_cell_id,
            x=mean_x,
            y=mean_y,
            z=mean_z,
            vector=mean_vec,
            unit_vector=_unit_vector(mean_vec),
            first_seen_ms=cluster.min_ts,
            last_seen_ms=cluster.max_ts,
            strength_ms=cluster.max_ts,
            hit_count=count,
            strength=1.0,
            confidence=sum(e.confidence for e in entries) / count,
            scale_level=latest.scale_level,
            metadata=copy.deepcopy(latest.metadata),
        )
        self._anchors[anchor_id] = rec
        self._cell_anchors.setdefault((scene_id, anchor_cell_id), []).append(anchor_id)
        self._total_promoted += 1
        self._total_hits_compacted += count - 1
        return rec

    def _promote_all_eligible(self, ref_now: int) -> int:
        del ref_now  # Expiry already ran before promotion in consolidate().
        if not self._buffer:
            return 0
        consumed: set[int] = set()
        promoted = 0
        if self._policy.match_neighbor_cells:
            by_scene: dict[str, list[_BufferEntry]] = {}
            for entry in self._buffer:
                by_scene.setdefault(entry.scene_id, []).append(entry)
            for scene_id in sorted(by_scene):
                clusters = _cluster_entries(
                    by_scene[scene_id],
                    self._policy.merge_similarity,
                    spatial_order=self._policy.spatial_order,
                )
                for cluster in clusters:
                    if (
                        len(cluster.entries) >= self._policy.min_hits
                        and (cluster.max_ts - cluster.min_ts) >= self._policy.min_persist_ms
                    ):
                        self._promote_cluster((scene_id, cluster.entries[-1].cell_id), cluster)
                        consumed.update(e.seq for e in cluster.entries)
                        promoted += 1
        else:
            by_cell: dict[tuple[str, int], list[_BufferEntry]] = {}
            for entry in self._buffer:
                by_cell.setdefault((entry.scene_id, entry.cell_id), []).append(entry)
            for key in sorted(by_cell):
                clusters = _cluster_entries(by_cell[key], self._policy.merge_similarity)
                for cluster in clusters:
                    if (
                        len(cluster.entries) >= self._policy.min_hits
                        and (cluster.max_ts - cluster.min_ts) >= self._policy.min_persist_ms
                    ):
                        self._promote_cluster(key, cluster)
                        consumed.update(e.seq for e in cluster.entries)
                        promoted += 1
        if consumed:
            self._buffer = deque(
                (entry for entry in self._buffer if entry.seq not in consumed),
                maxlen=self._policy.ring_capacity,
            )
        return promoted

    def _merge_all_duplicates(self, ref_now: int) -> int:
        total_merged = 0
        if self._policy.match_neighbor_cells:
            for scene_id in sorted({key[0] for key in self._cell_anchors}):
                total_merged += len(self._merge_scene_duplicates(scene_id, ref_now))
            return total_merged
        for key in sorted(list(self._cell_anchors)):
            merged_map = self._merge_duplicates_in_cell(key, ref_now)
            total_merged += len(merged_map)
        return total_merged

    def _merge_scene_duplicates(
        self,
        scene_id: str,
        ref_now: int,
        *,
        seed_anchor_id: str | None = None,
    ) -> dict[str, str]:
        """Merge duplicate anchors across 1-ring neighbor cells in *scene_id*."""
        merged_into: dict[str, str] = {}
        active_cells: set[int] | None = None
        if seed_anchor_id is not None:
            seed = self._anchors.get(seed_anchor_id)
            if seed is None:
                return merged_into
            ix, iy, iz = _grid_coords(seed.x, seed.y, seed.z, self._policy.spatial_order)
            active_cells = set(_neighbor_cell_ids_for_grid(ix, iy, iz, self._policy.spatial_order))

        changed = True
        while changed:
            changed = False
            if active_cells is None:
                ids = [
                    aid
                    for (sid, _), cell_ids in self._cell_anchors.items()
                    if sid == scene_id
                    for aid in cell_ids
                ]
            else:
                ids = [
                    aid
                    for cid in active_cells
                    for aid in self._cell_anchors.get((scene_id, cid), ())
                ]
            if len(ids) < 2:
                break
            ordered = sorted(
                ids,
                key=lambda aid: (
                    -self._decayed_strength(self._anchors[aid], ref_now),
                    -self._anchors[aid].hit_count,
                    self._anchors[aid].first_seen_ms,
                    aid,
                ),
            )
            rank = {aid: idx for idx, aid in enumerate(ordered)}
            removed: set[str] = set()
            for keep_id in ordered:
                if keep_id in removed:
                    continue
                keep = self._anchors[keep_id]
                ix, iy, iz = _grid_coords(keep.x, keep.y, keep.z, self._policy.spatial_order)
                neighbors = _neighbor_cell_ids_for_grid(ix, iy, iz, self._policy.spatial_order)
                other_ids = sorted(
                    (
                        aid
                        for cid in neighbors
                        for aid in self._cell_anchors.get((scene_id, cid), ())
                        if aid in rank and aid not in removed and rank[aid] > rank[keep_id]
                    ),
                    key=lambda aid: rank[aid],
                )
                for other_id in other_ids:
                    if other_id in removed:
                        continue
                    other = self._anchors[other_id]
                    if (
                        _cosine_unit(keep.unit_vector, other.unit_vector)
                        >= self._policy.merge_similarity
                    ):
                        old_cell = keep.cell_id
                        self._merge_into(keep, other, ref_now)
                        self._remove_anchor(other_id)
                        self._reindex_anchor_cell(keep)
                        removed.add(other_id)
                        merged_into[other_id] = keep_id
                        self._total_merged += 1
                        self._total_hits_compacted += 1
                        changed = True
                        if active_cells is not None:
                            kx, ky, kz = _grid_coords(
                                keep.x, keep.y, keep.z, self._policy.spatial_order
                            )
                            active_cells.update(
                                _neighbor_cell_ids_for_grid(kx, ky, kz, self._policy.spatial_order)
                            )
                        if keep.cell_id != old_cell:
                            break
                if changed:
                    break
        if merged_into:
            for absorbed, target in list(merged_into.items()):
                while target in merged_into:
                    target = merged_into[target]
                merged_into[absorbed] = target
        return merged_into

    def _merge_duplicates_in_cell(self, key: tuple[str, int], ref_now: int) -> dict[str, str]:
        """Merge duplicate anchors in *key* and return ``{absorbed_id: survivor_id}``."""
        merged_into: dict[str, str] = {}
        changed = True
        while changed:
            changed = False
            ids = self._cell_anchors.get(key)
            if not ids or len(ids) < 2:
                break
            ordered = sorted(
                ids,
                key=lambda aid: (
                    -self._decayed_strength(self._anchors[aid], ref_now),
                    -self._anchors[aid].hit_count,
                    self._anchors[aid].first_seen_ms,
                    aid,
                ),
            )
            removed: set[str] = set()
            for i, keep_id in enumerate(ordered):
                if keep_id in removed:
                    continue
                keep = self._anchors[keep_id]
                for other_id in ordered[i + 1 :]:
                    if other_id in removed:
                        continue
                    other = self._anchors[other_id]
                    if (
                        _cosine_unit(keep.unit_vector, other.unit_vector)
                        >= self._policy.merge_similarity
                    ):
                        self._merge_into(keep, other, ref_now)
                        self._remove_anchor(other_id)
                        removed.add(other_id)
                        merged_into[other_id] = keep_id
                        self._total_merged += 1
                        self._total_hits_compacted += 1
                        changed = True
        if merged_into:
            for absorbed, target in list(merged_into.items()):
                while target in merged_into:
                    target = merged_into[target]
                merged_into[absorbed] = target
        return merged_into

    def _merge_into(self, target: _AnchorRecord, other: _AnchorRecord, ref_now: int) -> None:
        s_target = self._decay_record_in_place(target, ref_now)
        s_other = self._decay_record_in_place(other, ref_now)
        n_target = target.hit_count
        n_other = other.hit_count
        total = n_target + n_other
        target.x = (target.x * n_target + other.x * n_other) / total
        target.y = (target.y * n_target + other.y * n_other) / total
        target.z = (target.z * n_target + other.z * n_other) / total
        target.confidence = (target.confidence * n_target + other.confidence * n_other) / total
        target.vector = (target.vector * n_target + other.vector * n_other) / total
        target.unit_vector = _unit_vector(target.vector)
        target.hit_count = total
        target.first_seen_ms = min(target.first_seen_ms, other.first_seen_ms)
        if other.last_seen_ms > target.last_seen_ms:
            target.scale_level = other.scale_level
            target.metadata = other.metadata
        target.last_seen_ms = max(target.last_seen_ms, other.last_seen_ms)
        target.strength = max(s_target, s_other)
        target.strength_ms = max(target.strength_ms, other.strength_ms, ref_now)

    def _enforce_caps(self, ref_now: int, *, cell_key: tuple[str, int] | None = None) -> int:
        forgotten = 0
        per_cell = self._policy.max_anchors_per_cell
        if per_cell is not None:
            keys = [cell_key] if cell_key is not None else sorted(list(self._cell_anchors))
            for key in keys:
                ids = self._cell_anchors.get(key)
                if not ids or len(ids) <= per_cell:
                    continue
                ordered = self._sort_ids_keep_first(ids, ref_now)
                for drop_id in ordered[per_cell:]:
                    self._remove_anchor(drop_id)
                    forgotten += 1

        global_cap = self._policy.max_anchors
        if global_cap is not None and len(self._anchors) > global_cap:
            ordered = self._sort_ids_keep_first(list(self._anchors), ref_now)
            for drop_id in ordered[global_cap:]:
                self._remove_anchor(drop_id)
                forgotten += 1

        if forgotten:
            self._total_forgotten += forgotten
        return forgotten

    def _sort_ids_keep_first(self, ids: Sequence[str], ref_now: int) -> list[str]:
        return sorted(
            ids,
            key=lambda aid: (
                -self._decayed_strength(self._anchors[aid], ref_now),
                -self._anchors[aid].hit_count,
                -self._anchors[aid].last_seen_ms,
                aid,
            ),
        )
