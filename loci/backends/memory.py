"""In-memory vector store backed by numpy.

Implements the same operations as Qdrant (insert, search, filter, retrieve)
using vectorised numpy similarity.  Designed for:
- Unit and integration tests without Docker
- Benchmarks that measure Loci's indexing overhead in isolation
- Rapid prototyping and demos

Queries run against a columnar shadow index (``_ColumnIndex``): vectors live in
one contiguous float64 matrix and every payload field that a filter touches is
materialised as a column, so filtering is a handful of vectorised numpy passes
instead of a Python loop over every point.  Semantics are identical to the
per-point ``_matches`` reference (which remains the fallback for any condition
that cannot be vectorised exactly), and candidate order is the insertion order
of the point dict, so tie-breaking is unchanged.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np


@dataclass
class _Point:
    id: str
    vector: list[float]
    payload: dict[str, Any]


@dataclass
class _Collection:
    name: str
    vector_size: int
    distance: str  # "cosine" | "dot" | "euclidean"
    points: dict[str, _Point] = field(default_factory=dict)
    payload_indices: set[str] = field(default_factory=set)
    index: _ColumnIndex = field(init=False)

    def __post_init__(self) -> None:
        self.index = _ColumnIndex(self.vector_size)


class MemoryStore:
    """In-memory vector store with the same semantics as Qdrant.

    Thread-safe for single-writer / multi-reader workloads (GIL-protected).
    For async usage, wrap calls in ``asyncio.to_thread``.
    """

    def __init__(self) -> None:
        self._collections: dict[str, _Collection] = {}

    # ------------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------------

    def create_collection(self, name: str, vector_size: int, distance: str = "cosine") -> None:
        if name not in self._collections:
            self._collections[name] = _Collection(
                name=name, vector_size=vector_size, distance=distance
            )

    def collection_exists(self, name: str) -> bool:
        return name in self._collections

    def delete_collection(self, name: str) -> None:
        """Remove a collection and all its points."""
        self._collections.pop(name, None)

    def create_payload_index(self, collection: str, field_name: str) -> None:
        if collection in self._collections:
            self._collections[collection].payload_indices.add(field_name)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def upsert(self, collection: str, points: list[dict]) -> None:
        """Insert or update points.

        Each dict must have ``id``, ``vector``, and ``payload`` keys.
        Vectors and payloads are copied on write so later caller-side
        mutation cannot corrupt stored points.

        Raises:
            ValueError: If any vector does not match the collection's
                configured ``vector_size``.
        """
        col = self._collections[collection]
        for p in points:
            vector = list(p["vector"])
            if len(vector) != col.vector_size:
                raise ValueError(
                    f"vector for point {p['id']!r} has dimension {len(vector)}, "
                    f"expected {col.vector_size} for collection {collection!r}"
                )
            point = _Point(id=p["id"], vector=vector, payload=copy.deepcopy(p["payload"]))
            col.points[p["id"]] = point
            col.index.upsert(point)

    def set_payload(self, collection: str, point_id: str, payload: dict) -> None:
        col = self._collections[collection]
        if point_id in col.points:
            point = col.points[point_id]
            point.payload.update(copy.deepcopy(payload))
            col.index.update_fields(point, payload.keys())

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_points(self, collection: str, ids: list[str]) -> int:
        """Delete points by id.  Returns the number actually removed."""
        col = self._collections.get(collection)
        if col is None:
            return 0
        removed = 0
        for pid in ids:
            if col.points.pop(pid, None) is not None:
                col.index.delete(pid)
                removed += 1
        return removed

    def delete_points_in_time_range(
        self,
        collection: str,
        start_ms: int,
        end_ms_exclusive: int,
        *,
        field: str = "timestamp_ms",
    ) -> int:
        """Delete points with ``start_ms <= payload[field] < end_ms_exclusive``.

        Points missing *field* are never deleted.  Returns the number of
        points removed (0 for a missing collection).
        """
        col = self._collections.get(collection)
        if col is None:
            return 0
        rows = col.index.time_range_rows(col.points, field, start_ms, end_ms_exclusive)
        doomed = [col.index.ids[r] for r in rows]
        for pid in doomed:
            del col.points[pid]
            col.index.delete(pid)
        return len(doomed)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def retrieve(self, collection: str, ids: list[str]) -> list[dict]:
        col = self._collections.get(collection)
        if col is None:
            return []
        results = []
        for pid in ids:
            if pid in col.points:
                p = col.points[pid]
                results.append(_point_to_dict(p))
        return results

    def search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int = 10,
        payload_filter: dict | None = None,
    ) -> list[dict]:
        """Brute-force ANN search with optional payload filtering.

        Args:
            collection: Collection name.
            query_vector: Query embedding.
            limit: Max results.
            payload_filter: Dict of ``{field: value}`` for exact match,
                or ``{field: {"gte": v, "lte": v}}`` for range,
                or ``{field: {"any": [...]}}`` for set membership.

        Returns:
            List of ``{"id", "vector", "payload", "score"}`` dicts,
            sorted by score descending.  Scores are always
            higher-is-better: euclidean distances are negated.
        """
        col = self._collections.get(collection)
        if col is None:
            return []

        rows = col.index.matching_rows(col.points, payload_filter)
        if len(rows) == 0:
            return []

        index = col.index
        # Every row matched (unfiltered search, no tombstones): score the
        # matrix in place instead of gathering a copy of it.
        mat = index.vectors[: index.n] if len(rows) == index.n else index.vectors[rows]
        scores = _score_matrix(col.distance, query_vector, mat)
        top_k = min(limit, len(rows))
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        ids = col.index.ids
        return [
            _point_to_dict(col.points[ids[rows[i]]], score=float(scores[i])) for i in top_indices
        ]

    def scroll(
        self,
        collection: str,
        payload_filter: dict | None = None,
        limit: int = 10,
        order_by: str | None = None,
    ) -> list[dict]:
        col = self._collections.get(collection)
        if col is None:
            return []

        if order_by is None and not payload_filter:
            results: list[dict] = []
            for p in col.points.values():
                results.append(_point_to_dict(p))
                if len(results) >= limit:
                    break
            return results

        ids = col.index.ids
        rows = col.index.matching_rows(col.points, payload_filter)
        if order_by is None:
            # The reference loop appended before checking the limit, so a
            # non-positive limit still returned the first match.
            return [_point_to_dict(col.points[ids[r]]) for r in rows[: max(limit, 1)]]

        candidates = [col.points[ids[r]] for r in rows]
        candidates.sort(key=lambda p: p.payload.get(order_by, 0))
        return [_point_to_dict(p) for p in candidates[:limit]]

    @property
    def total_points(self) -> int:
        return sum(len(c.points) for c in self._collections.values())

    def collection_count(self, name: str) -> int:
        col = self._collections.get(name)
        return len(col.points) if col else 0

    def payload_value_range(self, collection: str, field: str) -> tuple[Any, Any] | None:
        """Return ``(min, max)`` of a payload field across a collection.

        Points missing *field* are skipped; returns ``None`` when nothing
        carries the field (or the collection does not exist).  Cheap stats
        helper — no point copies are made.
        """
        col = self._collections.get(collection)
        if col is None:
            return None
        values = [v for p in col.points.values() if (v := p.payload.get(field)) is not None]
        if not values:
            return None
        return min(values), max(values)


def _point_to_dict(p: _Point, score: float | None = None) -> dict:
    """Return a defensive copy of a stored point.

    Vectors and payloads are copied so callers cannot mutate stored state
    through returned results (and vice versa).
    """
    result: dict[str, Any] = {
        "id": p.id,
        "vector": list(p.vector),
        "payload": copy.deepcopy(p.payload),
    }
    if score is not None:
        result["score"] = score
    return result


# ------------------------------------------------------------------
# Distance functions
# ------------------------------------------------------------------


def _score_matrix(distance: str, query_vector: list[float], mat: np.ndarray) -> np.ndarray:
    """Similarity of *query_vector* against every row of *mat* (higher is better)."""
    q = np.asarray(query_vector, dtype=np.float64)

    if distance == "cosine":
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return np.zeros(len(mat))
        norms = np.linalg.norm(mat, axis=1)
        norms[norms == 0] = 1.0
        return cast(np.ndarray, (mat @ q) / (norms * q_norm))
    elif distance == "dot":
        return mat @ q
    else:  # euclidean
        return cast(np.ndarray, -np.linalg.norm(mat - q, axis=1))


# ------------------------------------------------------------------
# Filter matching
# ------------------------------------------------------------------


def _matches(payload: dict, filters: dict) -> bool:
    """Check if a payload matches all filter conditions."""
    for key, condition in filters.items():
        value = payload.get(key)
        if isinstance(condition, dict):
            if "any" in condition and value not in condition["any"]:
                return False
            if "gte" in condition and (value is None or value < condition["gte"]):
                return False
            if "lte" in condition and (value is None or value > condition["lte"]):
                return False
            if "lt" in condition and (value is None or value >= condition["lt"]):
                return False
            if "gt" in condition and (value is None or value <= condition["gt"]):
                return False
        else:
            if value != condition:
                return False
    return True


# ------------------------------------------------------------------
# Columnar shadow index
# ------------------------------------------------------------------

# Integers beyond this magnitude do not round-trip through float64, so a
# column holding one is kept as an object column (exact Python comparisons).
_MAX_EXACT_INT = 2**53
_RANGE_OPS = ("gte", "lte", "lt", "gt")


def _is_number(v: Any) -> bool:
    """True for values a float64 column represents exactly (bool counts: True == 1)."""
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, np.integer)):
        return -_MAX_EXACT_INT <= int(v) <= _MAX_EXACT_INT
    return isinstance(v, (float, np.floating))


def _is_nan(v: Any) -> bool:
    return isinstance(v, (float, np.floating)) and math.isnan(v)


class _Column:
    """One payload field across every row.

    ``kind == "num"``: ``values`` is float64 and ``present`` marks rows whose
    payload value is not ``None`` (a missing key reads as ``None`` in
    ``_matches`` too).  ``kind == "obj"``: ``values`` is an object array of the
    raw payload values, used for strings and anything float64 cannot hold.
    """

    __slots__ = ("kind", "values", "present")

    def __init__(self, kind: str, capacity: int) -> None:
        self.kind = kind
        if kind == "num":
            self.values = np.zeros(capacity, dtype=np.float64)
            self.present = np.zeros(capacity, dtype=bool)
        else:
            self.values = np.empty(capacity, dtype=object)
            self.present = np.zeros(0, dtype=bool)  # unused for object columns

    def accepts(self, v: Any) -> bool:
        return self.kind == "obj" or v is None or _is_number(v)

    def set(self, row: int, v: Any) -> None:
        if self.kind == "num":
            if v is None:
                self.present[row] = False
                self.values[row] = 0.0
            else:
                self.present[row] = True
                self.values[row] = float(v)
        else:
            self.values[row] = v

    def grow(self, capacity: int) -> None:
        self.values = _grow(self.values, capacity)
        if self.kind == "num":
            self.present = _grow(self.present, capacity)

    def take(self, keep: np.ndarray) -> None:
        n = len(keep)
        cap = len(self.values)
        values = self.values[keep]
        self.values = _grow(values, cap) if n < cap else values
        if self.kind == "num":
            present = self.present[keep]
            self.present = _grow(present, cap) if n < cap else present


def _grow(arr: np.ndarray, capacity: int) -> np.ndarray:
    out = np.zeros((capacity, *arr.shape[1:]), dtype=arr.dtype)
    if arr.dtype == object:
        out[:] = None
    out[: len(arr)] = arr
    return out


class _ColumnIndex:
    """Columnar mirror of a collection's points, kept in sync on every write.

    Rows are appended in insertion order; a re-upserted id keeps its row
    (like a dict keeps its key position) and deletes leave tombstones that
    are compacted away in order.  Ascending row order over live rows is
    therefore exactly ``dict`` iteration order of ``_Collection.points``.
    """

    _COMPACT_MIN_DEAD = 1024

    def __init__(self, vector_size: int) -> None:
        self.vector_size = vector_size
        self.n = 0  # rows used (live + dead)
        self.dead = 0
        self.ids: list[str | None] = []
        self.row_of: dict[str, int] = {}
        self._cap = 0
        self._mat = np.zeros((0, vector_size), dtype=np.float64)
        self._alive = np.zeros(0, dtype=bool)
        self._columns: dict[str, _Column] = {}

    # -- views ---------------------------------------------------------

    @property
    def vectors(self) -> np.ndarray:
        return self._mat

    # -- writes --------------------------------------------------------

    def upsert(self, point: _Point) -> None:
        row = self.row_of.get(point.id)
        if row is None:
            if self.n == self._cap:
                self._reserve(max(64, self._cap * 2))
            row = self.n
            self.n += 1
            self.ids.append(point.id)
            self.row_of[point.id] = row
            self._alive[row] = True
        self._mat[row] = point.vector
        for name in list(self._columns):
            self._set_cell(name, row, point.payload.get(name))

    def update_fields(self, point: _Point, names: Any) -> None:
        row = self.row_of.get(point.id)
        if row is None:
            return
        for name in names:
            if name in self._columns:
                self._set_cell(name, row, point.payload.get(name))

    def delete(self, point_id: str) -> None:
        row = self.row_of.pop(point_id, None)
        if row is None:
            return
        self._alive[row] = False
        self.ids[row] = None
        self.dead += 1
        if self.dead >= self._COMPACT_MIN_DEAD and self.dead * 2 >= self.n:
            self._compact()

    def _set_cell(self, name: str, row: int, v: Any) -> None:
        column = self._columns[name]
        if not column.accepts(v):
            # A value float64 cannot hold exactly: drop the column; it is
            # rebuilt as an object column on the next query that needs it.
            del self._columns[name]
            return
        column.set(row, v)

    def _reserve(self, capacity: int) -> None:
        self._mat = _grow(self._mat, capacity)
        self._alive = _grow(self._alive, capacity)
        for column in self._columns.values():
            column.grow(capacity)
        self._cap = capacity

    def _compact(self) -> None:
        keep = np.flatnonzero(self._alive[: self.n])
        n = len(keep)
        mat = self._mat[keep]
        self._mat = _grow(mat, self._cap)
        self._alive = np.zeros(self._cap, dtype=bool)
        self._alive[:n] = True
        for column in self._columns.values():
            column.take(keep)
        self.ids = [self.ids[r] for r in keep]
        self.row_of = {pid: i for i, pid in enumerate(self.ids) if pid is not None}
        self.n = n
        self.dead = 0

    # -- columns -------------------------------------------------------

    def _column(self, name: str, points: dict[str, _Point]) -> _Column:
        column = self._columns.get(name)
        if column is not None:
            return column
        values = [
            points[pid].payload.get(name) if pid is not None else None for pid in self.ids[: self.n]
        ]
        kind = "num" if all(v is None or _is_number(v) for v in values) else "obj"
        column = _Column(kind, self._cap)
        for row, v in enumerate(values):
            column.set(row, v)
        self._columns[name] = column
        return column

    # -- reads ---------------------------------------------------------

    def matching_rows(self, points: dict[str, _Point], payload_filter: dict | None) -> np.ndarray:
        """Live rows matching *payload_filter*, in insertion order.

        Keys are applied in filter order, like ``_matches``: a key that cannot
        be vectorised is checked per row, but only on the rows that survived
        the keys before it, so a row the reference rejects early is never
        compared (and cannot raise) on a later key here either.
        """
        mask = self._alive[: self.n].copy()
        if payload_filter:
            ids = self.ids
            for key, condition in payload_filter.items():
                column = self._column(key, points)
                cond_mask = _vector_condition(column, self.n, condition)
                if cond_mask is not None:
                    mask &= cond_mask
                    continue
                rows = np.flatnonzero(mask)
                one = {key: condition}
                for r in rows:
                    if not _matches(points[ids[r]].payload, one):  # type: ignore[index]
                        mask[r] = False
        return np.flatnonzero(mask)

    def time_range_rows(
        self, points: dict[str, _Point], field: str, start: Any, end_exclusive: Any
    ) -> np.ndarray:
        """Live rows with ``start <= payload[field] < end_exclusive`` (missing never matches)."""
        column = self._column(field, points)
        alive = self._alive[: self.n]
        if column.kind == "num" and _is_number(start) and _is_number(end_exclusive):
            values = column.values[: self.n]
            present = column.present[: self.n]
            with np.errstate(invalid="ignore"):
                mask = alive & present & (values >= float(start)) & (values < float(end_exclusive))
            return np.flatnonzero(mask)
        rows = np.flatnonzero(alive)
        ids = self.ids
        keep = [
            (v := points[ids[r]].payload.get(field)) is not None  # type: ignore[index]
            and start <= v < end_exclusive
            for r in rows
        ]
        return rows[np.asarray(keep, dtype=bool)]


def _numeric_any_items(items: Any) -> np.ndarray | None:
    """float64 array of the ``any`` items a numeric value could equal, or ``None``.

    Hilbert covers send thousands of plain ints here, so a homogeneous int,
    bool or float list is converted in one numpy call; mixed lists take the
    per-item path.  Strings are dropped (a number never equals a string);
    ``None``, NaN and anything else force the exact per-row fallback.
    """
    seq = list(items) if isinstance(items, (set, frozenset)) else items
    if len(seq) == 0:
        return np.zeros(0, dtype=np.float64)
    try:
        arr = np.asarray(seq)
    except (ValueError, TypeError):
        arr = None
    if arr is not None and arr.ndim == 1:
        if arr.dtype.kind in "iu":
            if int(arr.min()) >= -_MAX_EXACT_INT and int(arr.max()) <= _MAX_EXACT_INT:
                return arr.astype(np.float64)
            return None
        if arr.dtype.kind == "b":
            return arr.astype(np.float64)
        if arr.dtype.kind == "f":
            return None if bool(np.isnan(arr).any()) else arr.astype(np.float64)
    numeric: list[float] = []
    for item in seq:
        if isinstance(item, (str, bytes)):
            continue
        if item is None or _is_nan(item) or not _is_number(item):
            return None
        numeric.append(float(item))
    return np.asarray(numeric, dtype=np.float64)


def _vector_condition(column: _Column, n: int, condition: Any) -> np.ndarray | None:
    """Boolean mask over rows ``[0, n)`` for one filter key, or ``None`` to fall back.

    Mirrors ``_matches`` exactly; anything whose Python semantics a float64
    or object comparison might not reproduce (NaN or ``None`` operands,
    unhashable or exotic types, string ranges) returns ``None`` and is
    evaluated per row by ``_matches`` instead.
    """
    if isinstance(condition, dict):
        if column.kind != "num":
            return None
        values = column.values[:n]
        present = column.present[:n]
        mask = np.ones(n, dtype=bool)
        if "any" in condition:
            items = condition["any"]
            if not isinstance(items, (list, tuple, set, frozenset)):
                return None
            wanted = _numeric_any_items(items)
            if wanted is None:
                return None
            mask &= present & np.isin(values, wanted)
        for op in _RANGE_OPS:
            if op not in condition:
                continue
            bound = condition[op]
            if not _is_number(bound):
                return None
            bound = float(bound)
            # Reference: fail when ``value is None or value <op'> bound``,
            # so NaN values pass (every comparison with NaN is False).
            with np.errstate(invalid="ignore"):
                if op == "gte":
                    mask &= present & ~(values < bound)
                elif op == "lte":
                    mask &= present & ~(values > bound)
                elif op == "lt":
                    mask &= present & ~(values >= bound)
                else:
                    mask &= present & ~(values <= bound)
        return mask

    # Exact match: the reference fails when ``value != condition``.
    if condition is None or _is_nan(condition):
        return None
    if column.kind == "num":
        if isinstance(condition, (str, bytes)):
            return np.zeros(n, dtype=bool)
        if not _is_number(condition):
            return None
        eq: np.ndarray = column.present[:n] & (column.values[:n] == float(condition))
        return eq
    if isinstance(condition, (str, bytes)) or _is_number(condition):
        result = column.values[:n] == condition
        if isinstance(result, np.ndarray) and result.dtype == bool and result.shape == (n,):
            return result
    return None
