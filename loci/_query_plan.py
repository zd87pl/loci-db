"""Shared pieces of the Qdrant query path of ``LociClient`` and ``AsyncLociClient``.

No I/O of its own, so both clients plan a search the same way.

A box query filters on the exact ``x`` / ``y`` / ``z`` (and timestamp) Range
conditions alone.  The Hilbert bucket cover is not sent: every point inside
the box is also inside the cover, so it never changed which points match, and
at one million points the extra ``MatchAny`` list made the same search two to
three times slower.  The cover is still worked out far enough to keep the old
edge cases: bounds that cover no bucket search no raw points, and bounds the
cover could not be computed for raise as before.

When the box is expected to hold few points the search is run exact
(``SearchParams(exact=True)``): Qdrant then scores every matching point
instead of walking the HNSW graph, which under a selective filter misses
neighbours.  The expectation is the box's share of the unit cube times the
collection's point count, so it assumes points spread evenly; a box on a
dense cluster costs more than planned (never a wrong answer, and never more
than scoring the whole collection).  Above the limit the search is the
approximate one it always was, so a box just over the limit can return worse
neighbours than a slightly smaller one.

Collections created before the FLOAT indexes on ``x`` / ``y`` / ``z`` existed
have only the Hilbert bucket fields indexed.  There the bucket list is the
one indexed spatial condition (without it Qdrant checks the payload of every
point), so for those collections the request is the one it always was: the
``MatchAny`` bucket list plus the ranges, with Qdrant's default search
parameters (an exact search there would check the payload of every point).
:func:`box_index_state` tells the kinds apart from the collection's payload
schema.

Everything here is plain computation on the caller's thread; the sync client
starts no threads of its own.
"""

from __future__ import annotations

import math
from typing import Final

from qdrant_client.models import FieldCondition, MatchAny, PayloadSchemaType, SearchParams

from loci.spatial.adaptive import AdaptiveResolution
from loci.spatial.hilbert import HilbertIndex, SpatialBounds
from loci.spatial.query_plan import bounds_for_epoch, choose_query_resolution
from loci.temporal.sharding import epoch_id

# An exact search scores every matching vector.  Measured on Qdrant 1.18 with
# one million points: about 10 to 14 ms for 250k matches at 128 dimensions and
# about 16 ms for 125k matches at 512, against 4 to 7 ms for the HNSW walk,
# whose recall@10 at those sizes was 0.3 to 0.9.
EXACT_SCAN_MAX_POINTS: Final = 250_000
EXACT_SCAN_MAX_FLOATS: Final = 64_000_000

# How long a collection's point count is reused for the estimate.
POINT_COUNT_TTL_S: Final = 30.0

EXACT_SEARCH: Final = SearchParams(exact=True)

# How long "x / y / z are not indexed" is believed before the collection is
# asked again (the owner may add the indexes while a client is running), and
# how long a failed point count is not asked for again.
LEGACY_INDEX_TTL_S: Final = 60.0
POINT_COUNT_RETRY_S: Final = 5.0

_BOX_FIELDS: Final = ("x", "y", "z")
_HILBERT_FIELD_PREFIX: Final = "hilbert_r"


def indexed_fields(collection_info: object) -> dict[str, str] | None:
    """Payload fields of a collection that have an index, with the index type.

    None when *collection_info* carries no payload schema (a backend or test
    double that does not report one).
    """
    schema = getattr(collection_info, "payload_schema", None)
    if not isinstance(schema, dict):
        return None
    fields: dict[str, str] = {}
    for name, info in schema.items():
        data_type = getattr(info, "data_type", None)
        fields[str(name)] = str(getattr(data_type, "value", data_type))
    return fields


# What a collection's payload indexes mean for a box query.
BOX_INDEXED: Final = "indexed"  # FLOAT indexes on x / y / z: ranges only, exact when small
BOX_HILBERT: Final = "hilbert"  # only the Hilbert fields are indexed: the request it always got
BOX_UNINDEXED: Final = "unindexed"  # neither: ranges only, backend default search


def box_index_state(fields: dict[str, str] | None) -> str:
    """Classify a collection by the payload indexes a box query can use.

    ``BOX_HILBERT`` is a data collection created before ``x`` / ``y`` / ``z``
    got FLOAT indexes; ``BOX_UNINDEXED`` is a summary collection of that age
    (summaries carry no Hilbert fields).  In both, an exact search would
    check the payload of every point, so they keep the backend's default
    search.  An unknown or empty schema (a test double; the embedded engine,
    which keeps no indexes at all) counts as ``BOX_INDEXED``: there is
    nothing a bucket list could make faster.
    """
    if not fields:
        return BOX_INDEXED
    float_type = PayloadSchemaType.FLOAT.value
    if all(fields.get(axis) == float_type for axis in _BOX_FIELDS):
        return BOX_INDEXED
    if any(name.startswith(_HILBERT_FIELD_PREFIX) for name in fields):
        return BOX_HILBERT
    return BOX_UNINDEXED


def hilbert_prefilter(
    hilbert: HilbertIndex,
    adaptive: AdaptiveResolution | None,
    spatial_bounds: SpatialBounds | dict,
    time_window_ms: tuple[int, int] | None,
    epoch_size_ms: int,
    overlap_factor: float,
) -> FieldCondition | None:
    """The Hilbert ``MatchAny`` condition for a box (None when the cover is empty).

    A window inside one epoch narrows t to that epoch's share (full 4D
    selectivity); anything else covers the full t range and leaves the time
    dimension to the timestamp Range condition.
    """
    window, ep = _cover_window(time_window_ms, epoch_size_ms)
    resolution = choose_query_resolution(
        hilbert, adaptive, spatial_bounds, window, ep, epoch_size_ms, overlap_factor
    )
    hids = hilbert.query_buckets(
        bounds_for_epoch(spatial_bounds, window, ep, epoch_size_ms),
        resolution=resolution,
        overlap_factor=overlap_factor,
    )
    if not hids:
        return None
    return FieldCondition(key=hilbert.payload_field(resolution), match=MatchAny(any=hids))


def _cover_window(
    time_window_ms: tuple[int, int] | None, epoch_size_ms: int
) -> tuple[tuple[int, int] | None, int]:
    """The window and epoch the bucket cover is computed for."""
    window = time_window_ms
    if window is not None and epoch_id(window[0], epoch_size_ms) != epoch_id(
        window[1], epoch_size_ms
    ):
        window = None
    ep = epoch_id(window[0], epoch_size_ms) if window is not None else 0
    return window, ep


def hilbert_cover_is_empty(
    hilbert: HilbertIndex,
    adaptive: AdaptiveResolution | None,
    spatial_bounds: SpatialBounds | dict,
    time_window_ms: tuple[int, int] | None,
    epoch_size_ms: int,
    overlap_factor: float,
) -> bool:
    """True when no Hilbert bucket overlaps the box (the raw search is skipped).

    Uses the resolution and bounds the bucket cover would use: a window
    inside one epoch narrows t to that epoch's share, anything else covers
    the full t range.
    """
    window, ep = _cover_window(time_window_ms, epoch_size_ms)
    resolution = choose_query_resolution(
        hilbert, adaptive, spatial_bounds, window, ep, epoch_size_ms, overlap_factor
    )
    return hilbert.cover_is_empty(
        bounds_for_epoch(spatial_bounds, window, ep, epoch_size_ms),
        resolution=resolution,
        overlap_factor=overlap_factor,
    )


def box_fraction(spatial_bounds: SpatialBounds | dict) -> float:
    """Share of the unit cube that the box covers (0.0 for an inverted box)."""
    bounds = (
        spatial_bounds
        if isinstance(spatial_bounds, SpatialBounds)
        else SpatialBounds.from_dict(spatial_bounds)
    )
    fraction = 1.0
    for axis in ("x", "y", "z"):
        raw_lo = getattr(bounds, f"{axis}_min")
        raw_hi = getattr(bounds, f"{axis}_max")
        if not math.isfinite(raw_lo) or not math.isfinite(raw_hi):
            return 0.0
        lo = max(0.0, raw_lo)
        hi = min(1.0, raw_hi)
        fraction *= max(0.0, hi - lo)
    return fraction


def use_exact_search(
    spatial_bounds: SpatialBounds | dict | None,
    points_count: int | None,
    vector_size: int,
) -> bool:
    """Whether a search with this box should score every matching point.

    False without a box or without a known point count: the search then runs
    with Qdrant's defaults, as it always did.
    """
    if spatial_bounds is None or points_count is None:
        return False
    expected = box_fraction(spatial_bounds) * points_count
    return expected <= EXACT_SCAN_MAX_POINTS and expected * vector_size <= EXACT_SCAN_MAX_FLOATS


def as_point_count(value: object) -> int | None:
    """A backend ``count`` answer as a plain int, or None when it is not one."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None
