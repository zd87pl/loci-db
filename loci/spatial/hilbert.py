"""Multi-resolution Hilbert curve encoding for (x, y, z, t) coordinates.

Encodes a normalised 4D coordinate at multiple Hilbert resolutions for
efficient spatial pre-filtering in Qdrant.  Points near bucket boundaries
are captured by the overlap_factor in query_buckets().

When the ``loci_core`` Rust extension is available, :meth:`HilbertIndex.encode`
and the module-level :func:`encode` route through the native implementation
(bit-for-bit identical to the pure-Python path, which remains as fallback).
The per-call speedup is bounded by Python/Rust FFI overhead; the headline
~14,000x figure applies to native batch encoding only.
"""

from __future__ import annotations

import itertools
import math
import threading
from dataclasses import dataclass

import numpy as np
from hilbertcurve.hilbertcurve import HilbertCurve

try:
    import loci_core as _rust

    _RUST_AVAILABLE = True
except ImportError:
    # No fallback assignment: every use of _rust is guarded by
    # _RUST_AVAILABLE (same pattern as loci/temporal/sharding.py), which
    # keeps mypy happy both with and without the extension installed.
    _RUST_AVAILABLE = False

# The Rust extension packs 4D Hilbert distances into a u64, so it only
# supports orders where 4 * order <= 64.  Higher orders fall back to the
# pure-Python big-int implementation.
_RUST_MAX_ORDER_4D = 16


# The (x, y, z, t) -> distance table of an order is a pure function of the
# order, so every HilbertIndex shares one copy.
_LUT_CACHE: dict[int, np.ndarray] = {}
_LUT_LOCK = threading.Lock()

# Cells encoded per numpy pass by the vectorised bucket cover.
_COVER_CHUNK_CELLS = 1 << 20


def _hilbert_distances_4d(cells: np.ndarray, order: int) -> np.ndarray:
    """Hilbert distances of integer grid cells, vectorised (``order <= 16``).

    *cells* is a ``(4, n)`` uint64 array of (x, y, z, t) grid coordinates in
    ``[0, 2**order)``.  Skilling's transform followed by bit interleaving,
    bit-for-bit identical to ``HilbertCurve(order, 4).distance_from_point``.
    """
    x = [cells[i].copy() for i in range(4)]
    top = 1 << (order - 1)
    q = top
    while q > 1:
        low_bits = np.uint64(q - 1)
        bit = np.uint64(q)
        for i in range(4):
            set_bit = (x[i] & bit) != 0
            swap = np.where(set_bit, np.uint64(0), (x[0] ^ x[i]) & low_bits)
            x[0] ^= np.where(set_bit, low_bits, swap)
            x[i] ^= swap
        q >>= 1
    for i in range(1, 4):
        x[i] ^= x[i - 1]
    fold = np.zeros_like(x[0])
    q = top
    while q > 1:
        fold ^= np.where((x[3] & np.uint64(q)) != 0, np.uint64(q - 1), np.uint64(0))
        q >>= 1
    distance = np.zeros_like(x[0])
    for i in range(4):
        x[i] ^= fold
    for b in range(order - 1, -1, -1):
        for i in range(4):
            distance = (distance << np.uint64(1)) | ((x[i] >> np.uint64(b)) & np.uint64(1))
    return np.asarray(distance)


def _cover_ids_4d(ranges: tuple[tuple[int, int], ...], order: int) -> list[int]:
    """Sorted Hilbert ids of every cell in the inclusive index *ranges*."""
    (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi), (t_lo, t_hi) = ranges
    if x_hi < x_lo or y_hi < y_lo or z_hi < z_lo or t_hi < t_lo:
        return []
    ys = np.arange(y_lo, y_hi + 1, dtype=np.uint64)
    zs = np.arange(z_lo, z_hi + 1, dtype=np.uint64)
    ts = np.arange(t_lo, t_hi + 1, dtype=np.uint64)
    slab = len(ys) * len(zs) * len(ts)
    step = max(1, _COVER_CHUNK_CELLS // slab)
    parts = []
    for start in range(x_lo, x_hi + 1, step):
        xs = np.arange(start, min(start + step, x_hi + 1), dtype=np.uint64)
        grid = np.meshgrid(xs, ys, zs, ts, indexing="ij")
        cells = np.stack([axis.ravel() for axis in grid])
        parts.append(_hilbert_distances_4d(cells, order))
    # The curve is a bijection: distinct cells have distinct ids.
    ids: list[int] = np.sort(np.concatenate(parts)).tolist()
    return ids


def _make_curve(resolution_order: int) -> HilbertCurve:
    """Create a 4-dimensional Hilbert curve with the given resolution."""
    return HilbertCurve(p=resolution_order, n=4)


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def _validate_finite(x: float, y: float, z: float, t: float) -> None:
    """Reject NaN/inf coordinates with the same error type on both backends."""
    for name, value in (("x", x), ("y", y), ("z", z), ("t", t)):
        if not math.isfinite(value):
            raise ValueError(f"coordinate '{name}' must be finite (got {value})")


def _encode_point(curve: HilbertCurve, x: float, y: float, z: float, t: float, order: int) -> int:
    """Encode one 4D point at *order*, using the Rust extension when possible.

    The Rust and pure-Python paths are bit-for-bit identical (both use
    round-half-to-even quantisation followed by Skilling's algorithm).
    """
    if _RUST_AVAILABLE and order <= _RUST_MAX_ORDER_4D:
        return int(_rust.encode_hilbert_4d(x, y, z, t, order))
    side = (1 << order) - 1
    coords = [
        _clamp(int(round(x * side)), 0, side),
        _clamp(int(round(y * side)), 0, side),
        _clamp(int(round(z * side)), 0, side),
        _clamp(int(round(t * side)), 0, side),
    ]
    return int(curve.distance_from_point(coords))


@dataclass(frozen=True)
class SpatialBounds:
    """Axis-aligned bounding box in normalised [0, 1] coordinates."""

    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    z_min: float = 0.0
    z_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> SpatialBounds:
        return cls(
            x_min=d.get("x_min", 0.0),
            x_max=d.get("x_max", 1.0),
            y_min=d.get("y_min", 0.0),
            y_max=d.get("y_max", 1.0),
            z_min=d.get("z_min", 0.0),
            z_max=d.get("z_max", 1.0),
            t_min=d.get("t_min", 0.0),
            t_max=d.get("t_max", 1.0),
        )


class HilbertIndex:
    """Multi-resolution Hilbert encoding.

    Each point is encoded at multiple resolutions:
    - p=4:  coarse grid (16^4 cells)    — fast, low precision
    - p=8:  medium grid (256^4 cells)   — balanced
    - p=12: fine grid (4096^4 cells)    — slow, high precision

    Stored as payload: hilbert_r4, hilbert_r8, hilbert_r12

    Query filtering uses the coarsest resolution (p=4) by default,
    which produces manageable MatchAny filter sets (<100 IDs for
    typical spatial queries).  Higher resolutions are stored for
    payload-level post-filtering and narrow point lookups.
    """

    _LUT_MAX_SIDE = 16  # Build LUT for resolutions where 2^p <= this

    def __init__(self, resolutions: list[int] | None = None) -> None:
        self.resolutions = resolutions or [4, 8, 12]
        self._curves: dict[int, HilbertCurve] = {r: _make_curve(r) for r in self.resolutions}
        # LUTs are looked up lazily on first query_buckets() call (shared
        # module-level cache keyed by order), so nothing is paid at client
        # construction or insert time.
        self._luts: dict[int, np.ndarray] = {}

    def _lut_for(self, resolution: int) -> np.ndarray | None:
        """Return the LUT for *resolution*, building it lazily on first use.

        Returns None for resolutions that do not get a LUT (grid side
        larger than ``_LUT_MAX_SIDE`` or not in the configured resolutions).
        """
        lut = self._luts.get(resolution)
        if (
            lut is None
            and resolution in self.resolutions
            and (1 << resolution) <= self._LUT_MAX_SIDE
        ):
            with _LUT_LOCK:
                lut = _LUT_CACHE.get(resolution)
                if lut is None:
                    lut = _LUT_CACHE[resolution] = self._build_lut(resolution)
            self._luts[resolution] = lut
        return lut

    def _build_lut(self, resolution: int) -> np.ndarray:
        """Precompute the full (x, y, z, t) → hilbert_distance LUT for *resolution*."""
        side = 1 << resolution
        axis = np.arange(side, dtype=np.uint64)
        grid = np.meshgrid(axis, axis, axis, axis, indexing="ij")
        cells = np.stack([g.ravel() for g in grid])
        lut = _hilbert_distances_4d(cells, resolution).astype(np.uint32)
        return lut.reshape(side, side, side, side)

    def encode(
        self,
        x: float,
        y: float,
        z: float,
        t_normalized: float,
    ) -> dict[str, int]:
        """Encode a point at all configured resolutions.

        Uses the Rust ``loci_core`` extension when available (one native
        call per configured resolution); the pure-Python fallback is
        bit-for-bit identical.

        Returns:
            Dict with keys like ``hilbert_r4``, ``hilbert_r8``, etc.
        """
        _validate_finite(x, y, z, t_normalized)
        return {
            f"hilbert_r{r}": _encode_point(self._curves[r], x, y, z, t_normalized, r)
            for r in self.resolutions
        }

    def query_buckets(
        self,
        bounds: SpatialBounds | dict,
        resolution: int | None = None,
        overlap_factor: float = 1.2,
    ) -> list[int]:
        """Return Hilbert IDs covering the spatial bounds at the given resolution.

        The bounds are expanded by ``overlap_factor`` to catch points near
        bucket boundaries.  overlap_factor=1.2 means a 20% larger search
        region, followed by exact post-filter on returned results.

        Args:
            bounds: Spatial bounding box.
            resolution: Hilbert resolution to use (default: lowest configured).
            overlap_factor: Multiplier for expanding query region (>=1.0).

        Returns:
            Sorted list of unique Hilbert IDs.
        """
        res, curve, ranges = self._expanded_index_ranges(bounds, resolution, overlap_factor)
        (ix_lo, ix_hi), (iy_lo, iy_hi), (iz_lo, iz_hi), (it_lo, it_hi) = ranges

        lut = self._lut_for(res)
        if lut is not None:
            sub = lut[
                ix_lo : ix_hi + 1,
                iy_lo : iy_hi + 1,
                iz_lo : iz_hi + 1,
                it_lo : it_hi + 1,
            ]
            # The curve is a bijection, so the cells' ids are already unique.
            ids: list[int] = np.sort(sub, axis=None).tolist()
            return ids

        if res <= _RUST_MAX_ORDER_4D:
            # No LUT at this resolution: encode the covered cells in numpy
            # (same index ranges, same curve, so the same ids as the
            # per-cell loop below).
            return _cover_ids_4d(ranges, res)

        # Orders beyond 64-bit ids: per-cell big-int encoding.
        big_ids: set[int] = set()
        for ix, iy, iz, it in itertools.product(
            range(ix_lo, ix_hi + 1),
            range(iy_lo, iy_hi + 1),
            range(iz_lo, iz_hi + 1),
            range(it_lo, it_hi + 1),
        ):
            big_ids.add(curve.distance_from_point([ix, iy, iz, it]))

        return sorted(big_ids)

    def estimated_bucket_count(
        self,
        bounds: SpatialBounds | dict,
        resolution: int | None = None,
        overlap_factor: float = 1.2,
    ) -> int:
        """Estimate how many Hilbert buckets query_buckets() would enumerate."""
        _, _, ranges = self._expanded_index_ranges(bounds, resolution, overlap_factor)
        total = 1
        for lo, hi in ranges:
            total *= hi - lo + 1
        return total

    def cover_is_empty(
        self,
        bounds: SpatialBounds | dict,
        resolution: int | None = None,
        overlap_factor: float = 1.2,
    ) -> bool:
        """True when query_buckets() would return no ids, without enumerating them."""
        _, _, ranges = self._expanded_index_ranges(bounds, resolution, overlap_factor)
        return any(hi < lo for lo, hi in ranges)

    def payload_field(self, resolution: int | None = None) -> str:
        """Return the payload field name for the given resolution."""
        res = resolution if resolution is not None else self.resolutions[0]
        return f"hilbert_r{res}"

    def _expanded_index_ranges(
        self,
        bounds: SpatialBounds | dict,
        resolution: int | None = None,
        overlap_factor: float = 1.2,
    ) -> tuple[int, HilbertCurve, tuple[tuple[int, int], ...]]:
        if isinstance(bounds, dict):
            bounds = SpatialBounds.from_dict(bounds)

        res = resolution if resolution is not None else self.resolutions[0]
        if res not in self._curves:
            self._curves[res] = _make_curve(res)
        curve = self._curves[res]
        side = (1 << res) - 1

        # NaN compares false to every bound, and ``max``/``min`` then keep
        # the finite side, which would expand a NaN box to the whole cube.
        # An empty range makes cover_is_empty true and query_buckets return [].
        coords = (
            bounds.x_min,
            bounds.x_max,
            bounds.y_min,
            bounds.y_max,
            bounds.z_min,
            bounds.z_max,
            bounds.t_min,
            bounds.t_max,
        )
        if not all(math.isfinite(value) for value in coords):
            empty = ((1, 0), (1, 0), (1, 0), (1, 0))
            return res, curve, empty

        min_pad = 1.0 / max(side, 1)

        def _expand(lo: float, hi: float) -> tuple[float, float]:
            span = hi - lo
            pad = max(span * (overlap_factor - 1.0) / 2.0, min_pad)
            return max(0.0, lo - pad), min(1.0, hi + pad)

        x_lo, x_hi = _expand(bounds.x_min, bounds.x_max)
        y_lo, y_hi = _expand(bounds.y_min, bounds.y_max)
        z_lo, z_hi = _expand(bounds.z_min, bounds.z_max)
        t_lo, t_hi = _expand(bounds.t_min, bounds.t_max)

        ranges = (
            (_clamp(math.floor(x_lo * side), 0, side), _clamp(math.ceil(x_hi * side), 0, side)),
            (_clamp(math.floor(y_lo * side), 0, side), _clamp(math.ceil(y_hi * side), 0, side)),
            (_clamp(math.floor(z_lo * side), 0, side), _clamp(math.ceil(z_hi * side), 0, side)),
            (_clamp(math.floor(t_lo * side), 0, side), _clamp(math.ceil(t_hi * side), 0, side)),
        )
        return res, curve, ranges


# ---------------------------------------------------------------------------
# Module-level backward-compatible functions (delegate to default p=4)
# ---------------------------------------------------------------------------

_DEFAULT_ORDER = 4
_DEFAULT_CURVE = _make_curve(_DEFAULT_ORDER)


def encode(
    x: float,
    y: float,
    z: float,
    t_norm: float,
    *,
    resolution_order: int | None = None,
) -> int:
    """Encode a normalised (x, y, z, t) point to a Hilbert index.

    All coordinates must be in [0, 1].  They are quantised to integer
    grid coordinates in ``[0, 2**resolution_order - 1]`` before encoding.

    Uses the Rust ``loci_core`` extension when available; the pure-Python
    fallback produces bit-for-bit identical results.
    """
    order = resolution_order if resolution_order is not None else _DEFAULT_ORDER
    _validate_finite(x, y, z, t_norm)
    if _RUST_AVAILABLE and order <= _RUST_MAX_ORDER_4D:
        return int(_rust.encode_hilbert_4d(x, y, z, t_norm, order))
    curve = _DEFAULT_CURVE if order == _DEFAULT_ORDER else _make_curve(order)
    return _encode_point(curve, x, y, z, t_norm, order)


def decode(
    hilbert_id: int,
    *,
    resolution_order: int | None = None,
) -> tuple[float, float, float, float]:
    """Decode a Hilbert index back to normalised (x, y, z, t).

    Note: Rust backend currently provides 3D decode only; 4D decode
    falls back to the Python implementation.
    """
    order = resolution_order if resolution_order is not None else _DEFAULT_ORDER
    curve = _DEFAULT_CURVE if order == _DEFAULT_ORDER else _make_curve(order)
    side = (1 << order) - 1

    coords = curve.point_from_distance(hilbert_id)
    return (
        coords[0] / side,
        coords[1] / side,
        coords[2] / side,
        coords[3] / side,
    )
