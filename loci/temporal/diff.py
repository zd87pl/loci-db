"""Spatial-temporal diff engine: git diff for physical space.

Compares 4D world states across two time windows (``t1`` vs ``t2``) by
grouping observations into 3D Hilbert cells at a chosen resolution, reducing
each cell's embeddings (``"mean"``, ``"latest"``, or ``"medoid"``), pairing
cells (exact match plus optional cross-boundary ``radius`` matching), and
emitting only the cells that changed, appeared, or disappeared.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from hilbertcurve.hilbertcurve import HilbertCurve

from loci.spatial.hilbert import SpatialBounds

ChangeKind = Literal["changed", "appeared", "disappeared"]
ReduceMode = Literal["mean", "latest", "medoid"]
TimeSpec = int | tuple[int, int]

_VALID_REDUCE_MODES: frozenset[str] = frozenset({"mean", "latest", "medoid"})
_VALID_DISTANCES: frozenset[str] = frozenset({"cosine", "euclidean", "dot"})
# 3 * 21 = 63 bits fits comfortably inside uint64.
_FAST_MAX_ORDER_3D = 21
# Guard against oversized pairwise distance allocations during radius matching.
_RADIUS_PAIR_BUDGET = 4_000_000


# ------------------------------------------------------------------
# Input validation & normalisation
# ------------------------------------------------------------------


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_int_non_negative(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def normalize_time_window(spec: TimeSpec, *, name: str) -> tuple[int, int]:
    """Normalise a time window specification to an inclusive ``(start_ms, end_ms)`` tuple."""
    if isinstance(spec, int) and not isinstance(spec, bool):
        t = _validate_int_non_negative(spec, name)
        return (t, t)
    if isinstance(spec, tuple) and len(spec) == 2:
        start_ms = _validate_int_non_negative(spec[0], f"{name}[0]")
        end_ms = _validate_int_non_negative(spec[1], f"{name}[1]")
        if start_ms > end_ms:
            raise ValueError(f"{name} start_ms ({start_ms}) must be <= end_ms ({end_ms})")
        return (start_ms, end_ms)
    raise ValueError(f"{name} must be a non-negative int or (start_ms, end_ms) tuple, got {spec!r}")


def normalize_region(region: SpatialBounds | dict[str, Any] | None) -> SpatialBounds | None:
    """Normalise and validate an optional spatial bounding box."""
    if region is None:
        return None
    bounds = region if isinstance(region, SpatialBounds) else SpatialBounds.from_dict(region)
    for axis in ("x", "y", "z"):
        lo = getattr(bounds, f"{axis}_min")
        hi = getattr(bounds, f"{axis}_max")
        if not _is_real_number(lo) or not math.isfinite(lo):
            raise ValueError(f"region.{axis}_min must be a finite number, got {lo!r}")
        if not _is_real_number(hi) or not math.isfinite(hi):
            raise ValueError(f"region.{axis}_max must be a finite number, got {hi!r}")
        if lo > hi:
            raise ValueError(f"region.{axis}_min ({lo}) must be <= region.{axis}_max ({hi})")
    return bounds


def validate_diff_params(
    *,
    resolution: int,
    threshold: float,
    radius: float,
    distance: str,
    reduce: str,
    min_confidence: float | None = None,
) -> None:
    """Validate scalar parameters shared by clients and :func:`compute_spatial_diff`."""
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution < 1:
        raise ValueError(f"resolution must be an int >= 1, got {resolution!r}")
    if not _is_real_number(threshold) or not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"threshold must be a finite number >= 0, got {threshold!r}")
    if not _is_real_number(radius) or not math.isfinite(radius) or radius < 0.0:
        raise ValueError(f"radius must be a finite number >= 0, got {radius!r}")
    if distance not in _VALID_DISTANCES:
        raise ValueError(f"distance must be one of {sorted(_VALID_DISTANCES)}, got {distance!r}")
    if reduce not in _VALID_REDUCE_MODES:
        raise ValueError(f"reduce must be one of {sorted(_VALID_REDUCE_MODES)}, got {reduce!r}")
    if min_confidence is not None and (
        not _is_real_number(min_confidence) or not math.isfinite(min_confidence)
    ):
        raise ValueError(f"min_confidence must be a finite number or None, got {min_confidence!r}")


# ------------------------------------------------------------------
# 3D Hilbert encoding (vectorised Skilling's transform)
# ------------------------------------------------------------------


def _hilbert_distances_3d_uint64(cells: np.ndarray, order: int) -> np.ndarray:
    """3D Hilbert distances for ``order <= 21`` (``3 * order <= 63`` bits).

    *cells* is a ``(3, n)`` ``uint64`` array of ``(ix, iy, iz)`` coordinates
    in ``[0, 2**order)``.  Uses Skilling's transform followed by bit
    interleaving — bit-for-bit identical to
    ``HilbertCurve(p=order, n=3).distance_from_point``.
    """
    x = [cells[0].copy(), cells[1].copy(), cells[2].copy()]
    top = 1 << (order - 1)
    q = top
    while q > 1:
        low_bits = np.uint64(q - 1)
        bit = np.uint64(q)
        for i in range(3):
            set_bit = (x[i] & bit) != 0
            swap = np.where(set_bit, np.uint64(0), (x[0] ^ x[i]) & low_bits)
            x[0] ^= np.where(set_bit, low_bits, swap)
            x[i] ^= swap
        q >>= 1
    x[1] ^= x[0]
    x[2] ^= x[1]
    fold = np.zeros_like(x[0])
    q = top
    while q > 1:
        fold ^= np.where((x[2] & np.uint64(q)) != 0, np.uint64(q - 1), np.uint64(0))
        q >>= 1
    x[0] ^= fold
    x[1] ^= fold
    x[2] ^= fold
    distance = np.zeros_like(x[0])
    one = np.uint64(1)
    for b in range(order - 1, -1, -1):
        shift = np.uint64(b)
        distance = (distance << one) | ((x[0] >> shift) & one)
        distance = (distance << one) | ((x[1] >> shift) & one)
        distance = (distance << one) | ((x[2] >> shift) & one)
    return np.asarray(distance)


def encode_hilbert_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode normalised 3D coordinates onto a true 3D Hilbert curve.

    Quantises each axis with ``np.clip(np.rint(coord * side), 0, side)`` where
    ``side = (1 << order) - 1`` (round-half-to-even, matching
    :mod:`loci.spatial.hilbert`).

    For ``order <= 21``, runs a vectorised 3D Skilling's transform returning
    ``uint64`` keys and ``uint64`` grid coordinates.  For ``order > 21``,
    falls back to ``HilbertCurve(p=order, n=3).distance_from_point`` returning
    an ``object`` array of arbitrary-precision Python ``int`` keys.

    Returns:
        ``(keys, grid_coords)`` with shapes ``(n,)`` and ``(n, 3)``.
    """
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError(f"order must be an int >= 1, got {order!r}")

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    za = np.asarray(z, dtype=np.float64)
    if xa.ndim != 1 or ya.ndim != 1 or za.ndim != 1 or not (len(xa) == len(ya) == len(za)):
        raise ValueError("x, y, and z must be 1D arrays of equal length")

    n = len(xa)
    if n == 0:
        if order <= _FAST_MAX_ORDER_3D:
            return np.empty(0, dtype=np.uint64), np.empty((0, 3), dtype=np.uint64)
        return np.empty(0, dtype=object), np.empty((0, 3), dtype=np.int64)

    if not (np.isfinite(xa).all() and np.isfinite(ya).all() and np.isfinite(za).all()):
        raise ValueError("coordinates x, y, z must all be finite")

    side = (1 << order) - 1
    if order <= _FAST_MAX_ORDER_3D:
        side_f = float(side)
        ix = np.clip(np.rint(xa * side_f), 0.0, side_f).astype(np.uint64)
        iy = np.clip(np.rint(ya * side_f), 0.0, side_f).astype(np.uint64)
        iz = np.clip(np.rint(za * side_f), 0.0, side_f).astype(np.uint64)
        cells = np.vstack((ix, iy, iz))
        keys = _hilbert_distances_3d_uint64(cells, order)
        return keys, np.ascontiguousarray(cells.T)

    # Arbitrary-precision fallback for order > 21.
    curve = HilbertCurve(p=order, n=3)
    side_f = float(side)
    coord_dtype: type[Any] = np.int64 if order <= 62 else object
    if order <= 53:
        ix_i = np.clip(np.rint(xa * side_f), 0.0, side_f).astype(np.int64)
        iy_i = np.clip(np.rint(ya * side_f), 0.0, side_f).astype(np.int64)
        iz_i = np.clip(np.rint(za * side_f), 0.0, side_f).astype(np.int64)
        coords_list = list(zip(ix_i.tolist(), iy_i.tolist(), iz_i.tolist(), strict=True))
        grid_coords = np.column_stack((ix_i, iy_i, iz_i))
    else:
        coords_list = [
            (
                max(0, min(side, round(float(vx) * side))),
                max(0, min(side, round(float(vy) * side))),
                max(0, min(side, round(float(vz) * side))),
            )
            for vx, vy, vz in zip(xa.tolist(), ya.tolist(), za.tolist(), strict=True)
        ]
        grid_coords = np.array(coords_list, dtype=coord_dtype)
    keys_obj = np.empty(n, dtype=object)
    for idx, pt in enumerate(coords_list):
        keys_obj[idx] = int(curve.distance_from_point(pt))
    return keys_obj, grid_coords


# ------------------------------------------------------------------
# Columnar input batch
# ------------------------------------------------------------------


@dataclass
class WindowBatch:
    """Columnar container holding all states fetched for one time window."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    timestamp_ms: np.ndarray
    vectors: np.ndarray
    ids: list[Any]
    payloads: list[Any]

    def __len__(self) -> int:
        return len(self.ids)


def empty_window_batch(dim: int = 0) -> WindowBatch:
    """Return an empty :class:`WindowBatch` with vector width *dim*."""
    return WindowBatch(
        x=np.empty(0, dtype=np.float64),
        y=np.empty(0, dtype=np.float64),
        z=np.empty(0, dtype=np.float64),
        timestamp_ms=np.empty(0, dtype=np.int64),
        vectors=np.empty((0, dim), dtype=np.float64),
        ids=[],
        payloads=[],
    )


def concat_window_batches(batches: Sequence[WindowBatch], *, default_dim: int = 0) -> WindowBatch:
    """Concatenate non-empty :class:`WindowBatch` instances without copying singletons."""
    non_empty = [b for b in batches if len(b) > 0]
    if not non_empty:
        dim = batches[0].vectors.shape[1] if batches else default_dim
        return empty_window_batch(dim)
    if len(non_empty) == 1:
        return non_empty[0]
    dim = non_empty[0].vectors.shape[1]
    for b in non_empty[1:]:
        if b.vectors.shape[1] != dim:
            raise ValueError(
                f"inconsistent vector dimensions across collections: {dim} vs {b.vectors.shape[1]}"
            )
    ids: list[Any] = []
    payloads: list[Any] = []
    for b in non_empty:
        ids.extend(b.ids)
        payloads.extend(b.payloads)
    return WindowBatch(
        x=np.concatenate([b.x for b in non_empty]),
        y=np.concatenate([b.y for b in non_empty]),
        z=np.concatenate([b.z for b in non_empty]),
        timestamp_ms=np.concatenate([b.timestamp_ms for b in non_empty]),
        vectors=np.vstack([b.vectors for b in non_empty]),
        ids=ids,
        payloads=payloads,
    )


# ------------------------------------------------------------------
# Public result dataclasses
# ------------------------------------------------------------------


@dataclass(frozen=True)
class CellSnapshot:
    """Summary of one window's observations inside a 3D Hilbert cell."""

    state_ids: tuple[str, ...]
    representative_id: str
    position: tuple[float, float, float]
    timestamp_min_ms: int
    timestamp_max_ms: int
    count: int
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_ids": list(self.state_ids),
            "representative_id": self.representative_id,
            "position": list(self.position),
            "timestamp_min_ms": self.timestamp_min_ms,
            "timestamp_max_ms": self.timestamp_max_ms,
            "count": self.count,
            "metadata": copy.deepcopy(self.metadata),
        }


@dataclass(frozen=True)
class CellChange:
    """A single changed, appeared, or disappeared 3D Hilbert cell."""

    kind: ChangeKind
    hilbert_key: int
    cell: tuple[int, int, int]
    position: tuple[float, float, float]
    drift: float | None
    before: CellSnapshot | None
    after: CellSnapshot | None
    before_cell: tuple[int, int, int] | None
    before_hilbert_key: int | None
    radius_matched: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "hilbert_key": self.hilbert_key,
            "cell": list(self.cell),
            "position": list(self.position),
            "drift": self.drift,
            "before": self.before.to_dict() if self.before is not None else None,
            "after": self.after.to_dict() if self.after is not None else None,
            "before_cell": list(self.before_cell) if self.before_cell is not None else None,
            "before_hilbert_key": self.before_hilbert_key,
            "radius_matched": self.radius_matched,
        }


@dataclass(frozen=True)
class DiffSummary:
    """Aggregate counts and timing for a :class:`SpatialDiffResult`."""

    changed: int
    appeared: int
    disappeared: int
    unchanged: int
    cells_compared: int
    t1_cells: int
    t2_cells: int
    t1_states: int
    t2_states: int
    radius_matches: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "changed": self.changed,
            "appeared": self.appeared,
            "disappeared": self.disappeared,
            "unchanged": self.unchanged,
            "cells_compared": self.cells_compared,
            "t1_cells": self.t1_cells,
            "t2_cells": self.t2_cells,
            "t1_states": self.t1_states,
            "t2_states": self.t2_states,
            "radius_matches": self.radius_matches,
            "elapsed_ms": self.elapsed_ms,
        }


def _format_ts(ts_min: int, ts_max: int) -> str:
    if ts_min == ts_max:
        return f"{ts_min}ms"
    return f"{ts_min}..{ts_max}ms"


def _format_snapshot_details(snap: CellSnapshot) -> str:
    parts = [
        f"id={snap.representative_id}",
        f"t={_format_ts(snap.timestamp_min_ms, snap.timestamp_max_ms)}",
        f"n={snap.count}",
    ]
    label = snap.metadata.get("label")
    if label is not None:
        parts.append(f"label={label!r}")
    return "  ".join(parts)


@dataclass(frozen=True)
class SpatialDiffResult:
    """Result of comparing two time windows in 3D Hilbert space."""

    t1: tuple[int, int]
    t2: tuple[int, int]
    resolution: int
    threshold: float
    radius: float
    distance: str
    reduce: ReduceMode
    region: SpatialBounds | None
    changes: tuple[CellChange, ...]
    summary: DiffSummary

    def __len__(self) -> int:
        return len(self.changes)

    def __bool__(self) -> bool:
        return bool(self.changes)

    def __iter__(self) -> Iterator[CellChange]:
        return iter(self.changes)

    def format(
        self,
        *,
        show_unchanged: bool = False,
        max_changes: int | None = None,
    ) -> str:
        """Render the diff in a git-diff-style text format."""
        header_parts = [
            "diff --loci",
            f"t1=[{self.t1[0]},{self.t1[1]}]",
            f"t2=[{self.t2[0]},{self.t2[1]}]",
            f"resolution={self.resolution}",
            f"metric={self.distance}",
            f"threshold={self.threshold}",
            f"reduce={self.reduce}",
        ]
        if self.radius > 0.0:
            header_parts.append(f"radius={self.radius}")
        if self.region is not None:
            r = self.region
            header_parts.append(
                f"region=[{r.x_min:.3g}..{r.x_max:.3g},"
                f"{r.y_min:.3g}..{r.y_max:.3g},"
                f"{r.z_min:.3g}..{r.z_max:.3g}]"
            )
        lines = [" ".join(header_parts)]

        if not self.changes:
            lines.append("(no changes)")
        else:
            shown = self.changes if max_changes is None else self.changes[: max(0, max_changes)]
            for change in shown:
                px, py, pz = change.position
                pos_str = f"({px:.3f}, {py:.3f}, {pz:.3f})"
                if change.radius_matched and change.before_cell is not None:
                    assert change.before_hilbert_key is not None
                    lines.append(
                        f"@@ cell {change.before_cell} -> {change.cell} "
                        f"hilbert=0x{change.before_hilbert_key:04x} -> 0x{change.hilbert_key:04x} "
                        f"pos={pos_str} [radius] @@"
                    )
                else:
                    lines.append(
                        f"@@ cell {change.cell} hilbert=0x{change.hilbert_key:04x} pos={pos_str} @@"
                    )

                if change.kind == "disappeared":
                    assert change.before is not None
                    lines.append(f"- disappeared  {_format_snapshot_details(change.before)}")
                elif change.kind == "appeared":
                    assert change.after is not None
                    lines.append(f"+ appeared     {_format_snapshot_details(change.after)}")
                else:
                    assert change.before is not None and change.after is not None
                    drift_val = 0.0 if change.drift is None else change.drift
                    t_before = _format_ts(
                        change.before.timestamp_min_ms, change.before.timestamp_max_ms
                    )
                    t_after = _format_ts(
                        change.after.timestamp_min_ms, change.after.timestamp_max_ms
                    )
                    parts = [
                        f"~ changed      drift={drift_val:.4f}",
                        f"id={change.before.representative_id} -> {change.after.representative_id}",
                        f"t={t_before} -> {t_after}",
                        f"n={change.before.count} -> {change.after.count}",
                    ]
                    before_label = change.before.metadata.get("label")
                    after_label = change.after.metadata.get("label")
                    if before_label is not None or after_label is not None:
                        if before_label == after_label:
                            parts.append(f"label={after_label!r}")
                        else:
                            parts.append(f"label={before_label!r} -> {after_label!r}")
                    lines.append("  ".join(parts))

            remaining = len(self.changes) - len(shown)
            if remaining > 0:
                lines.append(f"... (+{remaining} more change(s))")

        if show_unchanged:
            lines.append(f"= {self.summary.unchanged} unchanged cell(s)")

        s = self.summary
        total_states = s.t1_states + s.t2_states
        extra = f", {s.radius_matches} radius-matched" if s.radius_matches else ""
        lines.append(
            f"summary: {s.changed} changed, {s.appeared} appeared, "
            f"{s.disappeared} disappeared, {s.unchanged} unchanged "
            f"({s.cells_compared} cells compared, {total_states} states, "
            f"{s.elapsed_ms:.2f} ms{extra})"
        )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()

    def to_dict(self) -> dict[str, Any]:
        region_dict: dict[str, float] | None = None
        if self.region is not None:
            r = self.region
            region_dict = {
                "x_min": float(r.x_min),
                "x_max": float(r.x_max),
                "y_min": float(r.y_min),
                "y_max": float(r.y_max),
                "z_min": float(r.z_min),
                "z_max": float(r.z_max),
                "t_min": float(r.t_min),
                "t_max": float(r.t_max),
            }
        return {
            "t1": list(self.t1),
            "t2": list(self.t2),
            "resolution": self.resolution,
            "threshold": self.threshold,
            "radius": self.radius,
            "distance": self.distance,
            "reduce": self.reduce,
            "region": region_dict,
            "changes": [c.to_dict() for c in self.changes],
            "summary": self.summary.to_dict(),
        }


# ------------------------------------------------------------------
# Internal grouping, reduction & drift helpers
# ------------------------------------------------------------------


@dataclass
class _CellGroups:
    batch: WindowBatch
    keys: Any  # np.ndarray (uint64) for order <= 21, list[int] for order > 21
    order: np.ndarray  # int64 row indices sorted stably by Hilbert key
    starts: np.ndarray  # int64 group start offsets in order
    ends: np.ndarray  # int64 group end offsets (exclusive) in order
    cell_coords: np.ndarray  # (n_cells, 3) integer grid coordinates
    positions: np.ndarray  # (n_cells, 3) float64 mean normalised positions
    ts_min: np.ndarray  # (n_cells,) int64
    ts_max: np.ndarray  # (n_cells,) int64
    counts: np.ndarray  # (n_cells,) int64
    rep_vectors: np.ndarray  # (n_cells, dim) float64
    rep_rows: np.ndarray | None  # (n_cells,) int64 (computed lazily for "mean")

    @property
    def n_cells(self) -> int:
        return len(self.starts)

    def key_at(self, idx: int) -> int:
        return int(self.keys[idx])

    def cell_at(self, idx: int) -> tuple[int, int, int]:
        row = self.cell_coords[idx]
        return (int(row[0]), int(row[1]), int(row[2]))

    def pos_at(self, idx: int) -> tuple[float, float, float]:
        row = self.positions[idx]
        return (float(row[0]), float(row[1]), float(row[2]))

    def build_snapshot(self, idx: int) -> CellSnapshot:
        """Build a defensively isolated :class:`CellSnapshot` for cell *idx*."""
        s = int(self.starts[idx])
        e = int(self.ends[idx])
        rows = self.order[s:e]
        batch = self.batch
        if self.rep_rows is not None:
            rep_row = int(self.rep_rows[idx])
        else:
            rep_row = _pick_latest_row(rows, batch.timestamp_ms)

        state_ids: tuple[str, ...]
        if len(rows) == 1:
            state_ids = (str(batch.ids[int(rows[0])]),)
        else:
            ordered_rows = sorted(
                rows.tolist(),
                key=lambda r: (int(batch.timestamp_ms[r]), str(batch.ids[r])),
            )
            state_ids = tuple(str(batch.ids[r]) for r in ordered_rows)

        payload = batch.payloads[rep_row]
        raw_meta = payload.get("metadata") if isinstance(payload, dict) else None
        metadata = copy.deepcopy(raw_meta) if isinstance(raw_meta, dict) else {}

        return CellSnapshot(
            state_ids=state_ids,
            representative_id=str(batch.ids[rep_row]),
            position=self.pos_at(idx),
            timestamp_min_ms=int(self.ts_min[idx]),
            timestamp_max_ms=int(self.ts_max[idx]),
            count=int(self.counts[idx]),
            metadata=metadata,
        )


def _pick_latest_row(rows: np.ndarray, timestamps: np.ndarray) -> int:
    """Return the row index with the greatest timestamp (ties -> last row)."""
    if len(rows) == 1:
        return int(rows[0])
    ts = timestamps[rows]
    max_ts = ts.max()
    # Last index matching max_ts matches the store's latest-inserted tie-break.
    hits = np.flatnonzero(ts == max_ts)
    return int(rows[int(hits[-1])])


def _pairwise_distances(vecs: np.ndarray, distance: str) -> np.ndarray:
    """Symmetric ``(k, k)`` intra-cell distance matrix with zero diagonal."""
    if distance == "euclidean":
        diff = vecs[:, None, :] - vecs[None, :, :]
        mat = np.asarray(np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)), dtype=np.float64)
    elif distance == "dot":
        mat = np.asarray(1.0 - (vecs @ vecs.T), dtype=np.float64)
    else:
        norms = np.sqrt(np.einsum("ij,ij->i", vecs, vecs))
        dots = vecs @ vecs.T
        denom = np.outer(norms, norms)
        cos_sim = np.zeros_like(dots, dtype=np.float64)
        nonzero = denom > 0.0
        cos_sim[nonzero] = np.clip(dots[nonzero] / denom[nonzero], -1.0, 1.0)
        mat = 1.0 - cos_sim
        zero_norm = norms == 0.0
        if zero_norm.any():
            both_zero = np.outer(zero_norm, zero_norm)
            one_zero = np.outer(zero_norm, ~zero_norm) | np.outer(~zero_norm, zero_norm)
            mat[both_zero] = 0.0
            mat[one_zero] = 1.0
    np.fill_diagonal(mat, 0.0)
    return mat


def _pick_medoid_row(
    rows: np.ndarray,
    vectors: np.ndarray,
    timestamps: np.ndarray,
    distance: str,
) -> int:
    """Return the observed row minimizing total intra-cell distance."""
    if len(rows) == 1:
        return int(rows[0])
    vecs = vectors[rows]
    dist_mat = _pairwise_distances(vecs, distance)
    totals = dist_mat.sum(axis=1)
    ts = timestamps[rows]
    # Primary: smallest total distance. Tie-breakers: newest timestamp, latest row.
    tie_pos = -np.arange(len(rows), dtype=np.int64)
    best_local = int(np.lexsort((tie_pos, -ts, totals))[0])
    return int(rows[best_local])


def _group_cells(
    batch: WindowBatch,
    *,
    resolution: int,
    reduce: ReduceMode,
    distance: str,
) -> _CellGroups:
    n = len(batch)
    dim = batch.vectors.shape[1] if batch.vectors.ndim == 2 else 0
    if n == 0:
        empty_keys: Any = np.empty(0, dtype=np.uint64) if resolution <= _FAST_MAX_ORDER_3D else []
        return _CellGroups(
            batch=batch,
            keys=empty_keys,
            order=np.empty(0, dtype=np.int64),
            starts=np.empty(0, dtype=np.int64),
            ends=np.empty(0, dtype=np.int64),
            cell_coords=np.empty((0, 3), dtype=np.int64),
            positions=np.empty((0, 3), dtype=np.float64),
            ts_min=np.empty(0, dtype=np.int64),
            ts_max=np.empty(0, dtype=np.int64),
            counts=np.empty(0, dtype=np.int64),
            rep_vectors=np.empty((0, dim), dtype=np.float64),
            rep_rows=np.empty(0, dtype=np.int64) if reduce != "mean" else None,
        )

    keys, grid_coords = encode_hilbert_3d(batch.x, batch.y, batch.z, resolution)
    if resolution <= _FAST_MAX_ORDER_3D:
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
        starts = np.flatnonzero(is_new)
        unique_keys: Any = sorted_keys[starts]
    else:
        py_keys: list[int] = keys.tolist()
        py_order = sorted(range(n), key=py_keys.__getitem__)
        order = np.array(py_order, dtype=np.int64)
        starts_list = [0]
        unique_list = [py_keys[py_order[0]]]
        for pos in range(1, n):
            k = py_keys[py_order[pos]]
            if k != unique_list[-1]:
                starts_list.append(pos)
                unique_list.append(k)
        starts = np.array(starts_list, dtype=np.int64)
        unique_keys = unique_list

    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    counts = ends - starts

    pos_x = np.add.reduceat(batch.x[order], starts) / counts
    pos_y = np.add.reduceat(batch.y[order], starts) / counts
    pos_z = np.add.reduceat(batch.z[order], starts) / counts
    positions = np.column_stack((pos_x, pos_y, pos_z))

    ts_sorted = batch.timestamp_ms[order]
    ts_min = np.minimum.reduceat(ts_sorted, starts)
    ts_max = np.maximum.reduceat(ts_sorted, starts)
    cell_coords = grid_coords[order[starts]]

    rep_rows: np.ndarray | None = None
    if reduce == "mean":
        vecs_sorted = batch.vectors[order]
        rep_vectors = np.add.reduceat(vecs_sorted, starts, axis=0) / counts[:, None]
    elif reduce == "latest":
        rep_rows = order[starts].copy()
        multi = np.flatnonzero(counts > 1)
        for idx in multi.tolist():
            rows = order[int(starts[idx]) : int(ends[idx])]
            rep_rows[idx] = _pick_latest_row(rows, batch.timestamp_ms)
        rep_vectors = batch.vectors[rep_rows]
    else:
        rep_rows = order[starts].copy()
        multi = np.flatnonzero(counts > 1)
        for idx in multi.tolist():
            rows = order[int(starts[idx]) : int(ends[idx])]
            rep_rows[idx] = _pick_medoid_row(rows, batch.vectors, batch.timestamp_ms, distance)
        rep_vectors = batch.vectors[rep_rows]

    return _CellGroups(
        batch=batch,
        keys=unique_keys,
        order=order,
        starts=starts,
        ends=ends,
        cell_coords=cell_coords,
        positions=positions,
        ts_min=ts_min,
        ts_max=ts_max,
        counts=counts,
        rep_vectors=rep_vectors,
        rep_rows=rep_rows,
    )


def _compute_drift_vectorised(a: np.ndarray, b: np.ndarray, distance: str) -> np.ndarray:
    """Compute pairwise drift between aligned ``(m, d)`` matrices *a* and *b*."""
    m = len(a)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if distance == "euclidean":
        diff = a - b
        return np.asarray(np.sqrt(np.einsum("ij,ij->i", diff, diff)), dtype=np.float64)
    if distance == "dot":
        return np.asarray(1.0 - np.einsum("ij,ij->i", a, b), dtype=np.float64)
    # cosine: 1 - cos_sim, with 0.0 when both zero and 1.0 when exactly one is zero.
    norm_a = np.sqrt(np.einsum("ij,ij->i", a, a))
    norm_b = np.sqrt(np.einsum("ij,ij->i", b, b))
    denom = norm_a * norm_b
    dots = np.einsum("ij,ij->i", a, b)
    cos_sim = np.zeros(m, dtype=np.float64)
    nonzero = denom > 0.0
    cos_sim[nonzero] = np.clip(dots[nonzero] / denom[nonzero], -1.0, 1.0)
    drifts = 1.0 - cos_sim
    both_zero = (norm_a == 0.0) & (norm_b == 0.0)
    one_zero = (norm_a == 0.0) ^ (norm_b == 0.0)
    drifts[both_zero] = 0.0
    drifts[one_zero] = 1.0
    return np.asarray(drifts, dtype=np.float64)


def _pair_exact(
    g1: _CellGroups, g2: _CellGroups, *, fast_keys: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(matched1, matched2, unpaired1, unpaired2)`` index arrays."""
    if g1.n_cells == 0 or g2.n_cells == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.arange(g1.n_cells, dtype=np.int64),
            np.arange(g2.n_cells, dtype=np.int64),
        )
    if fast_keys:
        _, idx1, idx2 = np.intersect1d(g1.keys, g2.keys, assume_unique=True, return_indices=True)
        m1 = np.zeros(g1.n_cells, dtype=bool)
        m2 = np.zeros(g2.n_cells, dtype=bool)
        m1[idx1] = True
        m2[idx2] = True
        return (
            idx1.astype(np.int64, copy=False),
            idx2.astype(np.int64, copy=False),
            np.flatnonzero(~m1),
            np.flatnonzero(~m2),
        )

    # Two-pointer merge over sorted Python int lists.
    k1: list[int] = g1.keys
    k2: list[int] = g2.keys
    i = j = 0
    matched1: list[int] = []
    matched2: list[int] = []
    unpaired1: list[int] = []
    unpaired2: list[int] = []
    n1, n2 = len(k1), len(k2)
    while i < n1 and j < n2:
        if k1[i] == k2[j]:
            matched1.append(i)
            matched2.append(j)
            i += 1
            j += 1
        elif k1[i] < k2[j]:
            unpaired1.append(i)
            i += 1
        else:
            unpaired2.append(j)
            j += 1
    while i < n1:
        unpaired1.append(i)
        i += 1
    while j < n2:
        unpaired2.append(j)
        j += 1
    return (
        np.array(matched1, dtype=np.int64),
        np.array(matched2, dtype=np.int64),
        np.array(unpaired1, dtype=np.int64),
        np.array(unpaired2, dtype=np.int64),
    )


def _match_radius(
    g1: _CellGroups,
    g2: _CellGroups,
    unpaired1: np.ndarray,
    unpaired2: np.ndarray,
    radius: float,
) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    """Greedy closest-first 1-to-1 matching between unpaired cells within *radius*.

    Ties are broken deterministically by ``(distance, t1_hilbert_key, t2_hilbert_key)``.
    """
    if radius <= 0.0 or len(unpaired1) == 0 or len(unpaired2) == 0:
        return [], unpaired1, unpaired2

    p1 = g1.positions[unpaired1]
    p2 = g2.positions[unpaired2]
    r_sq = radius * radius
    candidates: list[tuple[float, int, int, int, int]] = []

    chunk = max(1, _RADIUS_PAIR_BUDGET // max(1, len(p2)))
    for start in range(0, len(p1), chunk):
        stop = min(start + chunk, len(p1))
        diff = p1[start:stop, None, :] - p2[None, :, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        hits_a, hits_b = np.nonzero(dist_sq <= r_sq)
        if len(hits_a) == 0:
            continue
        dists = np.sqrt(dist_sq[hits_a, hits_b]).tolist()
        for local_a, local_b, dist in zip(hits_a.tolist(), hits_b.tolist(), dists, strict=True):
            i1 = int(unpaired1[start + local_a])
            i2 = int(unpaired2[local_b])
            candidates.append((dist, g1.key_at(i1), g2.key_at(i2), i1, i2))

    if not candidates:
        return [], unpaired1, unpaired2

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    used1: set[int] = set()
    used2: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _, _, _, i1, i2 in candidates:
        if i1 in used1 or i2 in used2:
            continue
        used1.add(i1)
        used2.add(i2)
        matched.append((i1, i2))

    rem1 = np.array([int(i) for i in unpaired1.tolist() if int(i) not in used1], dtype=np.int64)
    rem2 = np.array([int(i) for i in unpaired2.tolist() if int(i) not in used2], dtype=np.int64)
    return matched, rem1, rem2


# ------------------------------------------------------------------
# Core public entry point
# ------------------------------------------------------------------


def compute_spatial_diff(
    t1_data: WindowBatch,
    t2_data: WindowBatch,
    *,
    t1: tuple[int, int],
    t2: tuple[int, int],
    resolution: int,
    threshold: float = 0.1,
    radius: float = 0.0,
    distance: str = "cosine",
    reduce: ReduceMode = "mean",
    region: SpatialBounds | None = None,
    started_at: float | None = None,
) -> SpatialDiffResult:
    """Compute a spatial-temporal diff between two pre-fetched window batches."""
    t_start = time.perf_counter() if started_at is None else started_at
    t1_win = normalize_time_window(t1, name="t1")
    t2_win = normalize_time_window(t2, name="t2")
    bounds = normalize_region(region)
    validate_diff_params(
        resolution=resolution,
        threshold=threshold,
        radius=radius,
        distance=distance,
        reduce=reduce,
    )
    if len(t1_data) > 0 and len(t2_data) > 0:
        d1 = t1_data.vectors.shape[1]
        d2 = t2_data.vectors.shape[1]
        if d1 != d2:
            raise ValueError(f"vector dimension mismatch between t1 ({d1}) and t2 ({d2})")

    g1 = _group_cells(t1_data, resolution=resolution, reduce=reduce, distance=distance)
    g2 = _group_cells(t2_data, resolution=resolution, reduce=reduce, distance=distance)

    fast_keys = resolution <= _FAST_MAX_ORDER_3D
    exact1, exact2, unpaired1, unpaired2 = _pair_exact(g1, g2, fast_keys=fast_keys)

    changes: list[CellChange] = []
    unchanged = 0
    changed_count = 0

    # Exact-cell pairs: vectorised drift, copy metadata only when changed.
    if len(exact1) > 0:
        drifts = _compute_drift_vectorised(
            g1.rep_vectors[exact1],
            g2.rep_vectors[exact2],
            distance,
        )
        changed_mask = drifts > threshold
        changed_pos = np.flatnonzero(changed_mask)
        unchanged += len(exact1) - len(changed_pos)
        changed_count += len(changed_pos)
        for p in changed_pos.tolist():
            i1 = int(exact1[p])
            i2 = int(exact2[p])
            key = g2.key_at(i2)
            cell = g2.cell_at(i2)
            changes.append(
                CellChange(
                    kind="changed",
                    hilbert_key=key,
                    cell=cell,
                    position=g2.pos_at(i2),
                    drift=float(drifts[p]),
                    before=g1.build_snapshot(i1),
                    after=g2.build_snapshot(i2),
                    before_cell=g1.cell_at(i1),
                    before_hilbert_key=g1.key_at(i1),
                    radius_matched=False,
                )
            )

    # Cross-boundary radius matching on unpaired cells only.
    radius_pairs, unpaired1, unpaired2 = _match_radius(g1, g2, unpaired1, unpaired2, radius)
    radius_matches = len(radius_pairs)
    if radius_pairs:
        r_idx1 = np.array([pair[0] for pair in radius_pairs], dtype=np.int64)
        r_idx2 = np.array([pair[1] for pair in radius_pairs], dtype=np.int64)
        r_drifts = _compute_drift_vectorised(
            g1.rep_vectors[r_idx1],
            g2.rep_vectors[r_idx2],
            distance,
        )
        r_changed_pos = np.flatnonzero(r_drifts > threshold)
        unchanged += len(radius_pairs) - len(r_changed_pos)
        changed_count += len(r_changed_pos)
        for p in r_changed_pos.tolist():
            i1 = int(r_idx1[p])
            i2 = int(r_idx2[p])
            changes.append(
                CellChange(
                    kind="changed",
                    hilbert_key=g2.key_at(i2),
                    cell=g2.cell_at(i2),
                    position=g2.pos_at(i2),
                    drift=float(r_drifts[p]),
                    before=g1.build_snapshot(i1),
                    after=g2.build_snapshot(i2),
                    before_cell=g1.cell_at(i1),
                    before_hilbert_key=g1.key_at(i1),
                    radius_matched=True,
                )
            )

    # Remaining unpaired t1 cells disappeared.
    for i1 in unpaired1.tolist():
        key1 = g1.key_at(i1)
        cell1 = g1.cell_at(i1)
        changes.append(
            CellChange(
                kind="disappeared",
                hilbert_key=key1,
                cell=cell1,
                position=g1.pos_at(i1),
                drift=None,
                before=g1.build_snapshot(i1),
                after=None,
                before_cell=cell1,
                before_hilbert_key=key1,
                radius_matched=False,
            )
        )

    # Remaining unpaired t2 cells appeared.
    for i2 in unpaired2.tolist():
        changes.append(
            CellChange(
                kind="appeared",
                hilbert_key=g2.key_at(i2),
                cell=g2.cell_at(i2),
                position=g2.pos_at(i2),
                drift=None,
                before=None,
                after=g2.build_snapshot(i2),
                before_cell=None,
                before_hilbert_key=None,
                radius_matched=False,
            )
        )

    changes.sort(key=lambda c: (c.hilbert_key, c.kind))
    appeared_count = len(unpaired2)
    disappeared_count = len(unpaired1)
    cells_compared = changed_count + unchanged + appeared_count + disappeared_count
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    summary = DiffSummary(
        changed=changed_count,
        appeared=appeared_count,
        disappeared=disappeared_count,
        unchanged=unchanged,
        cells_compared=cells_compared,
        t1_cells=g1.n_cells,
        t2_cells=g2.n_cells,
        t1_states=len(t1_data),
        t2_states=len(t2_data),
        radius_matches=radius_matches,
        elapsed_ms=elapsed_ms,
    )
    return SpatialDiffResult(
        t1=t1_win,
        t2=t2_win,
        resolution=resolution,
        threshold=float(threshold),
        radius=float(radius),
        distance=distance,
        reduce=reduce,
        region=bounds,
        changes=tuple(changes),
        summary=summary,
    )
