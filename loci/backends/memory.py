"""In-memory vector store backed by numpy.

Implements the same operations as Qdrant (insert, search, filter, retrieve)
using vectorised numpy similarity.  Designed for:
- Unit and integration tests without Docker
- Benchmarks that measure Loci's indexing overhead in isolation
- Rapid prototyping and demos

Storage is columnar.  Each collection keeps

* one contiguous float32 vector matrix (amortised growth) with cached
  per-row norms, used to rank the filter survivors, next to the float64
  matrix of the vectors exactly as written, used to re-score the
  shortlist and to return vectors, so scores and returned vectors carry
  full double precision.  The float32 cut is checked against a rounding
  bound and widened (or skipped, for magnitudes float32 cannot hold)
  whenever it could miss a row, so the result is always the top-k by the
  float64 scores; rows are in insertion order (an overwrite keeps its
  row, a delete leaves a tombstone, compaction preserves the order of
  live rows);
* the payload dicts, which stay the source of truth for every key;
* typed columns derived from the payload for the fields queries filter on
  (float64 numeric columns for ``x``/``y``/``z``/``confidence``/
  ``timestamp_ms``/``hilbert_r*`` and dictionary-encoded columns for
  ``scene_id``/``scale_level``).  A column answers a filter condition only
  when it can do so EXACTLY; every other key, value or condition shape is
  evaluated by the reference matcher :func:`_matches` on the surviving rows;
* sorted-key indexes (a 3D Morton key over ``x``/``y``/``z`` and the
  ``scene_id`` code) used purely for candidate selection: the exact
  column conditions are always re-evaluated on the candidates.  The keys
  live in memory only and are never written to the payload.
"""

from __future__ import annotations

import copy
import math
import re
import threading
from array import array
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np

# ------------------------------------------------------------------
# Tunables (module-level so tests can exercise the index paths on
# small collections)
# ------------------------------------------------------------------

#: Candidate selection for filters carrying x/y/z ranges: ``"morton"``
#: (sorted 3D Morton keys, box -> key ranges), ``"grid"`` (sorted uniform
#: grid cell ids, box -> cell runs) or ``"mask"`` (no index, plain
#: vectorised mask over all rows).  All three return identical results.
_SPATIAL_INDEX = "morton"
#: Rows appended since the last merge are scanned with a plain mask.  The
#: linear tail is folded into a small sorted L0 once it holds this many
#: rows, and L0 is folded into the main run at ``_INDEX_TAIL_MIN`` (or
#: 1/8 of the main run, whichever is larger).
_INDEX_TAIL_MIN = 4096
_INDEX_L0_TAIL = 512
#: An index is skipped when it would hand back more than this fraction of
#: the collection: a contiguous column scan is cheaper than a gather.
_INDEX_MAX_FRACTION = 0.25
#: Compaction runs when at least this many rows are dead AND the dead rows
#: are a quarter of all rows.
_COMPACT_MIN_DEAD = 64
#: Unordered scrolls with a small limit scan the collection in growing
#: chunks so limit-1 probes stay cheap.
_SCROLL_CHUNK = 4096
#: Appended rows get their float32 copy, norm and column entries in bulk:
#: before the next read, or once this many are waiting.
_SYNC_MAX_PENDING = 1024
_SCORE_CHUNK = 4096
#: Compaction moves the vector matrices in place in steps of about this many
#: bytes, so the move never needs a second copy of the live rows.
_COMPACT_CHUNK_BYTES = 1 << 20
#: Top-k over at least this many float32 scores first derives a threshold
#: from every ``_TOP_SAMPLE_STRIDE``-th score, then partitions only the
#: scores at or above it.
_TOP_SAMPLE_MIN = 1 << 16
_TOP_SAMPLE_STRIDE = 64
#: Groups (scenes) whose latest row is remembered by ``latest_point_id``.
_LATEST_GROUPS_MAX = 1 << 16
#: Ranking more than this fraction of a collection scores the whole matrix
#: in one BLAS call instead of gathering the candidate rows.
_FULL_SCORE_FRACTION = 1 / 16

_NULL, _VALID, _OTHER = 0, 1, 2
_EXACT_INT = 2**53  # ints below this magnitude are exact in float64
_TABLE_MAX = 1 << 22  # `any` lists below this value are answered by table lookup
_NUMERIC_KEYS = ("x", "y", "z", "confidence", "timestamp_ms")
_STRING_KEYS = ("scene_id", "scale_level")
_EQ_INDEXED_KEYS = ("scene_id",)
_SPATIAL_AXES = ("x", "y", "z")
_HILBERT_KEY = re.compile(r"hilbert_r\d+\Z")
# Immutable scalar types: shared, not copied.
_ATOMIC = frozenset(
    {
        int,
        float,
        str,
        bool,
        type(None),
        bytes,
        complex,
        np.float64,
        np.float32,
        np.int64,
        np.int32,
        np.bool_,
        np.str_,
    }
)
# Number types whose comparisons a float64 column reproduces exactly (below
# 2**53 in magnitude).  ``np.float64`` and ``np.int64`` compare with Python
# numbers in float64 / as exact integers; other numpy scalars do not
# (``np.float32(0.1) <= 0.1`` is evaluated in float32), so rows holding them
# are left to the reference matcher.
_FLOAT_TYPES = frozenset({float, np.float64})
_INT_TYPES = frozenset({int, bool, np.int64})
_NUMBER_TYPES = _FLOAT_TYPES | _INT_TYPES
_BLOCK_TYPES = frozenset({float, int, np.float64, np.int64})
_STRING_TYPES = frozenset({str, np.str_})
_FLOAT32_EPS = 2.0**-24  # unit roundoff of float32
# Row and query norms between these bounds cannot overflow or lose their
# relative precision to underflow in a float32 score.
_FAST_NORM_MIN, _FAST_NORM_MAX = 1e-12, 1e12
_MORTON_BITS = 20  # per axis; 60-bit keys
_GRID_BITS = 7  # per axis; 128^3 cells
_MORTON_MAX_CELLS = 256
_GRID_MAX_RUNS = 8192
_KEY_UNINDEXED = 1 << 62  # sort key of rows whose x/y/z are not all plain numbers

_RANGE_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "gte": np.greater_equal,
    "lte": np.less_equal,
    "gt": np.greater,
    "lt": np.less,
}


# ------------------------------------------------------------------
# Copies
# ------------------------------------------------------------------


def _copy_value(value: Any) -> Any:
    kind = type(value)
    if kind in _ATOMIC:
        return value
    if kind is dict:
        return {k: (v if type(v) in _ATOMIC else _copy_value(v)) for k, v in value.items()}
    if kind is list:
        return [v if type(v) in _ATOMIC else _copy_value(v) for v in value]
    return copy.deepcopy(value)


def _copy_payload(payload: Any) -> Any:
    """Deep copy of a payload; a fast path for plain dicts/lists of scalars.

    Equivalent to ``copy.deepcopy`` for JSON-like payloads; anything else
    (other container types, cycles) is handed to ``copy.deepcopy``.
    """
    if type(payload) is dict:
        try:
            return {k: (v if type(v) in _ATOMIC else _copy_value(v)) for k, v in payload.items()}
        except RecursionError:
            pass
    return copy.deepcopy(payload)


def _as_row(vector: Any) -> Any:
    """A list of numbers as a double array (the fastest route into numpy)."""
    if type(vector) is list:
        try:
            return array("d", vector)
        except TypeError:
            return vector
    return vector


# ------------------------------------------------------------------
# Typed columns
# ------------------------------------------------------------------

_UNPLANNABLE = object()
_OPAQUE = object()  # column value of a row whose payload is not a dict


def _field(payload: Any, key: str) -> Any:
    """``payload.get(key)``; ``_OPAQUE`` for a payload that is not a dict, so
    every column marks the row for the reference matcher (which then fails
    on it exactly as it always has)."""
    return payload.get(key) if isinstance(payload, dict) else _OPAQUE


def _classify_number(value: Any) -> tuple[float, int]:
    """Map a payload value to ``(float64 value, state)`` for a numeric column.

    ``_VALID`` only when the float64 compares exactly like the stored
    value against every bound or option a plan accepts: floats and
    ints/bools below 2**53 in magnitude.  That bound applies to floats too
    (so not NaN, not infinite): a float of 2**53 or more compares with an
    int bound of that size digit by digit in Python, which neither a float64
    bound nor an infinite one reproduces.
    """
    kind = type(value)
    if kind is float:
        return (value, _VALID) if -_EXACT_INT < value < _EXACT_INT else (math.nan, _OTHER)
    if kind in _NUMBER_TYPES:
        if -_EXACT_INT < value < _EXACT_INT:
            return float(value), _VALID
        return math.nan, _OTHER
    if value is None:
        return math.nan, _NULL
    return math.nan, _OTHER


def _bound_as_float(bound: Any) -> float | None:
    """A range bound as a float64 that orders exactly like *bound* against
    every ``_VALID`` column value, or ``None`` when that is not possible."""
    kind = type(bound)
    if kind in _FLOAT_TYPES:
        return float(bound) if bound == bound else None
    if kind in _INT_TYPES:
        if -_EXACT_INT < bound < _EXACT_INT:
            return float(bound)
        # Beyond every valid column value: only the sign matters.
        return math.inf if bound > 0 else -math.inf
    return None


def _number_options(options: list[Any] | tuple[Any, ...]) -> np.ndarray | None:
    """The members of an ``any`` list a ``_VALID`` column value can equal, as
    a sorted unique float64 array; ``None`` when the list holds something
    the column cannot compare exactly (NaN, arbitrary objects)."""
    kinds = set(map(type, options))
    wanted: np.ndarray | None = None
    if kinds == {int}:
        try:
            wanted = np.array(options, dtype=np.float64)
        except OverflowError:
            wanted = None
        else:
            # Ints at or beyond 2**53 equal no valid column value.
            wanted = wanted[np.abs(wanted) < _EXACT_INT]
    if wanted is None:
        kept: list[float] = []
        for option in options:
            kind = type(option)
            if kind in _NUMBER_TYPES:
                number, state = _classify_number(option)
                if state == _VALID:
                    kept.append(number)
                elif option != option:
                    return None  # NaN: identity semantics of `in`
                # else: at or beyond 2**53, equal to no valid column value
            elif option is not None and kind not in _STRING_TYPES:
                return None
        wanted = np.array(kept, dtype=np.float64)
    if len(wanted) > 1 and not bool((wanted[1:] > wanted[:-1]).all()):
        wanted = np.unique(wanted)
    return wanted


def _isin_sorted(values: np.ndarray, options: np.ndarray) -> np.ndarray:
    """``values[i] in options`` for a sorted, unique float64 *options*."""
    count = len(options)
    if count == 0:
        return np.zeros(len(values), dtype=bool)
    if count <= 4:
        mask = values == options[0]
        for option in options[1:]:
            mask |= values == option
        return np.asarray(mask)
    top = options[-1]
    if (
        options[0] >= 0
        and top < _TABLE_MAX
        and len(values) > 64
        and bool((options == np.floor(options)).all())
    ):
        # Small non-negative integral domain (Hilbert bucket ids): a lookup
        # table beats a binary search per row.  Non-integral values and NaN
        # (rows without a plain number) never hit a set slot.
        size = int(top) + 2
        table = np.zeros(size, dtype=bool)
        table[options.astype(np.int64)] = True
        ok = (values >= 0) & (values <= top)
        slot = np.where(ok, values, size - 1).astype(np.int64)
        return np.asarray(table[slot] & (slot == values))
    idx = np.searchsorted(options, values)
    np.minimum(idx, count - 1, out=idx)
    return np.asarray(options[idx] == values)


class _NumPlan:
    """A condition on a numeric column, answered exactly for ``_VALID`` rows."""

    __slots__ = ("any", "column", "never", "null_ok", "ops", "priority")

    def __init__(self, column: _NumColumn) -> None:
        self.column = column
        self.ops: list[tuple[Callable[[Any, Any], Any], float]] = []
        self.any: np.ndarray | None = None
        self.never = False  # no _VALID row can match
        self.null_ok = False  # rows whose value is None / missing match
        self.priority = 3

    def bounds(self) -> tuple[float, float] | None:
        """Closed interval containing every matching valid value (or None)."""
        if self.never or self.null_ok:
            return None
        lo, hi = -math.inf, math.inf
        for op, bound in self.ops:
            if op is np.greater_equal or op is np.greater:
                lo = max(lo, bound)
            elif op is np.less_equal or op is np.less:
                hi = min(hi, bound)
            else:  # equality
                lo, hi = max(lo, bound), min(hi, bound)
        if lo == -math.inf and hi == math.inf:
            return None
        return lo, hi

    def tautological(self, n: int) -> bool:
        """True when every non-null row of the column already satisfies this range."""
        if self.never or self.null_ok or self.any is not None or not self.ops:
            return False
        column = self.column
        if column.n_other:
            return False
        low, high, nulls = column.cached_bounds(n)
        if nulls or low == math.inf:
            return False
        for op, bound in self.ops:
            if op is np.greater_equal and low < bound:
                return False
            if op is np.greater and not (low > bound):
                return False
            if op is np.less_equal and high > bound:
                return False
            if op is np.less and not (high < bound):
                return False
            if op is np.equal and not (low == bound and high == bound):
                return False
        return True

    def mask(self, sel: Any) -> tuple[np.ndarray, np.ndarray | None]:
        """``(passes, needs_python)`` for the rows selected by *sel*."""
        column = self.column
        values = column.vals[sel]
        mask: np.ndarray | None = None
        if self.never:
            mask = np.zeros(len(values), dtype=bool)
        else:
            for op, bound in self.ops:
                part = op(values, bound)
                mask = part if mask is None else mask & part
            if self.any is not None:
                part = _isin_sorted(values, self.any)
                if mask is None:
                    mask = part
                else:
                    mask &= part
            if mask is None:
                # No constraint for valid rows, but NaN slots must not leak in.
                mask = column.state[sel] == _VALID
        other: np.ndarray | None = None
        if self.null_ok or column.n_other:
            state = column.state[sel]
            if self.null_ok:
                mask |= state == _NULL
            if column.n_other:
                other = state == _OTHER
                if other.any():
                    mask |= other
                else:
                    other = None
        return mask, other


class _NumColumn:
    """float64 values + per-row state for one numeric payload key.

    Slots that are not ``_VALID`` hold NaN, so every comparison is False
    for them without consulting the state array.
    """

    __slots__ = (
        "_bounds_max",
        "_bounds_min",
        "_bounds_n",
        "_bounds_nulls",
        "_bounds_ok",
        "n_other",
        "state",
        "vals",
    )

    def __init__(self, capacity: int) -> None:
        self.vals = np.full(capacity, np.nan, dtype=np.float64)
        self.state = np.zeros(capacity, dtype=np.uint8)
        self.n_other = 0
        self._bounds_ok = False
        self._bounds_n = 0
        self._bounds_min = math.inf
        self._bounds_max = -math.inf
        self._bounds_nulls = 0

    def _invalidate_bounds(self) -> None:
        self._bounds_ok = False

    def cached_bounds(self, n: int) -> tuple[float, float, int]:
        """``(min, max, null_count)`` of rows ``[:n]``, recomputed only after a write."""
        if self._bounds_ok and self._bounds_n == n:
            return self._bounds_min, self._bounds_max, self._bounds_nulls
        state = self.state[:n]
        valid = state == _VALID
        self._bounds_nulls = int(np.count_nonzero(state == _NULL))
        if valid.any():
            values = self.vals[:n][valid]
            self._bounds_min = float(values.min())
            self._bounds_max = float(values.max())
        else:
            self._bounds_min = math.inf
            self._bounds_max = -math.inf
        self._bounds_n = n
        self._bounds_ok = True
        return self._bounds_min, self._bounds_max, self._bounds_nulls

    def resize(self, capacity: int) -> None:
        old = len(self.vals)
        self.vals.resize(capacity, refcheck=False)
        self.state.resize(capacity, refcheck=False)  # new slots are _NULL (0)
        if capacity > old:
            self.vals[old:] = np.nan
        self._invalidate_bounds()

    def take(self, keep: np.ndarray) -> bool:
        count = len(keep)
        self.vals[:count] = self.vals[keep]
        self.vals[count:] = np.nan
        self.state[:count] = self.state[keep]
        self.state[count:] = _NULL
        self.n_other = int(np.count_nonzero(self.state[:count] == _OTHER))
        self._invalidate_bounds()
        return False

    def set_row(self, row: int, value: Any) -> bool:
        """Store *value*; returns True when the column entry changed."""
        new_value, new_state = _classify_number(value)
        old_state = int(self.state[row])
        if old_state == new_state and (new_state != _VALID or self.vals[row] == new_value):
            return new_state == _OTHER  # an opaque value may have changed
        self.n_other += (new_state == _OTHER) - (old_state == _OTHER)
        self.vals[row] = new_value
        self.state[row] = new_state
        self._invalidate_bounds()
        return True

    def set_new(self, row: int, value: Any) -> None:
        """Fill one fresh row (previously unset)."""
        number, state = _classify_number(value)
        if state == _VALID:
            self.vals[row] = number
            self.state[row] = _VALID
        elif state == _OTHER:
            self.state[row] = _OTHER
            self.n_other += 1
        self._invalidate_bounds()

    def set_block(self, start: int, values: list[Any]) -> None:
        """Fill fresh rows ``start..start+len(values)`` (previously unset)."""
        stop = start + len(values)
        kinds = set(map(type, values))
        if kinds <= _BLOCK_TYPES:
            try:
                block = np.array(values, dtype=np.float64)
            except OverflowError:
                block = None
            # Same rule as _classify_number (NaN fails the comparison too).
            if block is not None and bool((np.abs(block) < _EXACT_INT).all()):
                self.vals[start:stop] = block
                self.state[start:stop] = _VALID
                self._invalidate_bounds()
                return
        for row, value in enumerate(values, start):
            number, state = _classify_number(value)
            self.vals[row] = number
            self.state[row] = state
            self.n_other += state == _OTHER
        self._invalidate_bounds()

    def plan(self, key: str, condition: Any) -> Any:
        """A :class:`_NumPlan`, ``None`` (no constraint) or ``_UNPLANNABLE``."""
        plan = _NumPlan(self)
        if not isinstance(condition, dict):
            kind = type(condition)
            if kind in _NUMBER_TYPES:
                number, state = _classify_number(condition)
                if state == _VALID:
                    plan.ops.append((np.equal, number))
                    plan.priority = 1
                elif condition != condition:
                    return _UNPLANNABLE  # NaN
                else:
                    plan.never = True  # a number no valid row can hold
            elif condition is None:
                plan.never = True
                plan.null_ok = True
            elif kind in _STRING_TYPES:
                plan.never = True
            else:
                return _UNPLANNABLE
            return plan
        constrained = False
        if "any" in condition:
            options = condition["any"]
            if type(options) not in (list, tuple):
                return _UNPLANNABLE
            wanted = _number_options(options)
            if wanted is None:
                return _UNPLANNABLE
            plan.any = wanted
            plan.priority = 5 if len(wanted) <= 16 else 6
            constrained = True
        for name, op in _RANGE_OPS.items():
            if name in condition:
                bound = _bound_as_float(condition[name])
                if bound is None:
                    return _UNPLANNABLE
                plan.ops.append((op, bound))
                constrained = True
        if not constrained:
            return None
        plan.null_ok = _matches({}, {key: condition})
        return plan


class _StrPlan:
    """A condition on a dictionary-encoded string column."""

    __slots__ = ("codes", "column", "null_ok", "priority")

    def __init__(self, column: _StrColumn, codes: list[int], null_ok: bool) -> None:
        self.column = column
        self.codes = codes  # matching dictionary codes (may be empty)
        self.null_ok = null_ok
        self.priority = 0 if len(codes) <= 1 else 5

    def mask(self, sel: Any) -> tuple[np.ndarray, np.ndarray | None]:
        column = self.column
        codes = column.codes[sel]
        wanted = self.codes
        if len(wanted) <= 3:
            mask = np.zeros(len(codes), dtype=bool) if not wanted else codes == wanted[0]
            for code in wanted[1:]:
                mask |= codes == code
            if self.null_ok:
                mask |= codes == -1
        else:
            table = np.zeros(len(column.code_of) + 2, dtype=bool)
            table[np.array(wanted, dtype=np.int64) + 2] = True
            table[1] = self.null_ok
            mask = table[codes + 2]
        other: np.ndarray | None = None
        if column.n_other:
            other = codes == -2
            if other.any():
                mask |= other
            else:
                other = None
        return mask, other


class _StrColumn:
    """int32 dictionary codes: >= 0 a string, -1 None / missing, -2 anything else."""

    __slots__ = ("code_of", "codes", "n_other")

    def __init__(self, capacity: int) -> None:
        self.codes = np.full(capacity, -1, dtype=np.int32)
        self.code_of: dict[str, int] = {}
        self.n_other = 0

    def resize(self, capacity: int) -> None:
        old = len(self.codes)
        self.codes.resize(capacity, refcheck=False)
        if capacity > old:
            self.codes[old:] = -1

    def take(self, keep: np.ndarray) -> bool:
        """Keep the rows *keep*; True when the codes were renumbered."""
        count = len(keep)
        self.codes[:count] = self.codes[keep]
        self.codes[count:] = -1
        live = self.codes[:count]
        self.n_other = int(np.count_nonzero(live == -2))
        used = np.unique(live[live >= 0])
        if len(self.code_of) <= 2 * len(used) + 1024:
            return False
        # Drop dictionary entries no live row refers to.
        remap = np.full(len(self.code_of), -1, dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        self.code_of = {s: int(remap[c]) for s, c in self.code_of.items() if remap[c] >= 0}
        valid = live >= 0
        live[valid] = remap[live[valid]]
        return True

    def _code(self, value: Any) -> int:
        if type(value) in _STRING_TYPES:
            code = self.code_of.get(value)
            if code is None:
                code = self.code_of[value] = len(self.code_of)
            return code
        return -1 if value is None else -2

    def set_row(self, row: int, value: Any) -> bool:
        new = self._code(value)
        old = int(self.codes[row])
        if old == new:
            return new == -2
        self.n_other += (new == -2) - (old == -2)
        self.codes[row] = new
        return True

    def set_new(self, row: int, value: Any) -> None:
        code = self._code(value)
        if code != -1:
            self.codes[row] = code
            self.n_other += code == -2

    def set_block(self, start: int, values: list[Any]) -> None:
        kinds = set(map(type, values))
        code_of = self.code_of
        if kinds <= _STRING_TYPES:
            for value in set(values):
                if value not in code_of:
                    code_of[value] = len(code_of)
            block = np.fromiter(map(code_of.__getitem__, values), dtype=np.int32, count=len(values))
        else:
            block = np.fromiter(map(self._code, values), dtype=np.int32, count=len(values))
            self.n_other += int(np.count_nonzero(block == -2))
        self.codes[start : start + len(values)] = block

    def plan(self, key: str, condition: Any) -> Any:
        code_of = self.code_of
        if not isinstance(condition, dict):
            kind = type(condition)
            if kind in _STRING_TYPES:
                code = code_of.get(condition)
                return _StrPlan(self, [] if code is None else [code], False)
            if condition is None:
                return _StrPlan(self, [], True)
            if kind in _NUMBER_TYPES:
                return _StrPlan(self, [], False)  # a string never equals a number
            return _UNPLANNABLE
        for name in _RANGE_OPS:
            if name in condition:
                return _UNPLANNABLE  # ordering strings: left to the reference matcher
        if "any" not in condition:
            return None
        options = condition["any"]
        if type(options) not in (list, tuple):
            return _UNPLANNABLE
        codes: set[int] = set()
        null_ok = False
        for option in options:
            kind = type(option)
            if kind in _STRING_TYPES:
                code = code_of.get(option)
                if code is not None:
                    codes.add(code)
            elif option is None:
                null_ok = True
            elif kind not in _NUMBER_TYPES:
                return _UNPLANNABLE
        return _StrPlan(self, sorted(codes), null_ok)


# ------------------------------------------------------------------
# Sorted-key indexes (candidate selection only)
# ------------------------------------------------------------------


def _merge_sorted(
    keys: np.ndarray, rows: np.ndarray, new_keys: np.ndarray, new_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Merge two key-sorted runs.  Equal keys keep a stable order."""
    if len(keys) == 0:
        return new_keys, new_rows
    if len(new_keys) == 0:
        return keys, rows
    keys = np.concatenate([keys, new_keys])
    rows = np.concatenate([rows, new_rows])
    order = np.argsort(keys, kind="stable")
    return keys[order], rows[order]


def _range_rows(
    keys: np.ndarray, rows: np.ndarray, lows: np.ndarray, highs: np.ndarray
) -> np.ndarray:
    """Rows of one sorted run whose key lies in any ``[lows[i], highs[i]]``."""
    if len(keys) == 0 or len(lows) == 0:
        return np.empty(0, dtype=np.int64)
    starts = np.searchsorted(keys, lows, side="left")
    ends = np.searchsorted(keys, highs, side="right")
    lengths = ends - starts
    keep = lengths > 0
    if not keep.all():
        starts, lengths = starts[keep], lengths[keep]
    total = int(lengths.sum())
    if not total:
        return np.empty(0, dtype=np.int64)
    step = np.ones(total, dtype=np.int64)
    step[0] = starts[0]
    if len(starts) > 1:
        offsets = np.cumsum(lengths[:-1])
        step[offsets] = starts[1:] - (starts[:-1] + lengths[:-1]) + 1
    return rows[np.cumsum(step)]


class _SortedRun:
    """Rows sorted by an int64 key, in two levels plus a short linear tail.

    L1 (``l1_keys`` / ``l1_rows``) holds the rows below ``l1_n``.  L0 holds
    the rows in ``[l1_n, built_n)``.  Rows at or above ``built_n`` are the
    unsorted tail, kept short so a small box does not scan thousands of
    unmerged rows.  Dirty rows (key changed since the merge) are always
    handed back as candidates.  Deleted rows are filtered by the caller's
    live mask.
    """

    __slots__ = ("built_n", "dirty", "l0_keys", "l0_rows", "l1_keys", "l1_n", "l1_rows")

    def __init__(self) -> None:
        self.l1_keys = np.empty(0, dtype=np.int64)
        self.l1_rows = np.empty(0, dtype=np.int64)
        self.l0_keys = np.empty(0, dtype=np.int64)
        self.l0_rows = np.empty(0, dtype=np.int64)
        self.l1_n = 0
        self.built_n = 0
        self.dirty: set[int] = set()

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]

    def touch(self, row: int) -> None:
        if row < self.built_n:
            self.dirty.add(row)

    def remap(self, live: np.ndarray, new_row: np.ndarray) -> None:
        """Follow a compaction: drop the dead rows and renumber the others.

        Compaction keeps the relative order of rows, so both levels stay
        sorted and the merged prefix stays below the (shrunken) ``built_n``.
        """

        def _remap(keys: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if len(rows) == 0:
                return keys, rows
            keep = live[rows]
            return keys[keep], new_row[rows[keep]]

        self.l1_keys, self.l1_rows = _remap(self.l1_keys, self.l1_rows)
        self.l0_keys, self.l0_rows = _remap(self.l0_keys, self.l0_rows)
        self.dirty = {int(new_row[row]) for row in self.dirty if live[row]}
        self.l1_n = int(np.count_nonzero(live[: self.l1_n]))
        self.built_n = int(np.count_nonzero(live[: self.built_n]))

    def needs(self, used: int) -> bool:
        """True when the tail, L0, or the dirty set is large enough to fold."""
        tail_limit = min(_INDEX_L0_TAIL, _INDEX_TAIL_MIN)
        if used - self.built_n >= tail_limit:
            return True
        l0_len = self.built_n - self.l1_n
        if l0_len and l0_len >= max(_INDEX_TAIL_MIN, self.l1_n >> 3):
            return True
        return len(self.dirty) > max(64, self.l1_n >> 6)

    def pending(self, used: int) -> np.ndarray:
        """Rows a refresh would re-key: dirty rows, then the tail."""
        tail = np.arange(self.built_n, used, dtype=np.int64)
        if not self.dirty:
            return tail
        moved = np.fromiter(self.dirty, dtype=np.int64, count=len(self.dirty))
        return np.concatenate([moved, tail])

    def _strip(
        self, keys: np.ndarray, rows: np.ndarray, doomed: list[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        if not doomed or len(rows) == 0:
            return keys, rows
        width = max(self.built_n, max(doomed) + 1)
        stale = np.zeros(width, dtype=bool)
        stale[np.asarray(doomed, dtype=np.int64)] = True
        keep = ~stale[rows]
        return keys[keep], rows[keep]

    def refresh(self, used: int, key_of: Callable[[np.ndarray], np.ndarray]) -> None:
        """Fold the tail into L0, and L0 into L1 once L0 is large enough."""
        fresh: list[int] = []
        if self.dirty:
            l0_dirty = [row for row in self.dirty if row >= self.l1_n]
            if l0_dirty:
                self.l0_keys, self.l0_rows = self._strip(self.l0_keys, self.l0_rows, l0_dirty)
                self.dirty.difference_update(l0_dirty)
                fresh.extend(l0_dirty)
        if used > self.built_n:
            fresh.extend(range(self.built_n, used))
            self.built_n = used
        if fresh:
            rows = np.asarray(fresh, dtype=np.int64)
            keys = np.asarray(key_of(rows), dtype=np.int64)
            order = np.argsort(keys, kind="stable")
            self.l0_keys, self.l0_rows = _merge_sorted(
                self.l0_keys, self.l0_rows, keys[order], rows[order]
            )
        l0_len = self.built_n - self.l1_n
        if l0_len >= max(_INDEX_TAIL_MIN, self.l1_n >> 3) or len(self.dirty) > max(
            64, self.l1_n >> 6
        ):
            self._flush_l0(key_of)

    def _flush_l0(self, key_of: Callable[[np.ndarray], np.ndarray]) -> None:
        """Merge L0 and any L1 rows whose key changed into L1."""
        l1_dirty = [row for row in self.dirty if row < self.l1_n]
        if l1_dirty:
            self.l1_keys, self.l1_rows = self._strip(self.l1_keys, self.l1_rows, l1_dirty)
            rows = np.asarray(l1_dirty, dtype=np.int64)
            keys = np.asarray(key_of(rows), dtype=np.int64)
            order = np.argsort(keys, kind="stable")
            self.l1_keys, self.l1_rows = _merge_sorted(
                self.l1_keys, self.l1_rows, keys[order], rows[order]
            )
        if len(self.l0_rows):
            self.l1_keys, self.l1_rows = _merge_sorted(
                self.l1_keys, self.l1_rows, self.l0_keys, self.l0_rows
            )
            self.l0_keys = np.empty(0, dtype=np.int64)
            self.l0_rows = np.empty(0, dtype=np.int64)
        self.l1_n = self.built_n
        self.dirty.clear()

    def candidates(self, lows: np.ndarray, highs: np.ndarray, used: int) -> np.ndarray | None:
        """Rows whose key lies in any ``[lows[i], highs[i]]`` plus tail and
        dirty rows; ``None`` when that is too large a share of the collection."""
        l1 = _range_rows(self.l1_keys, self.l1_rows, lows, highs)
        l0 = _range_rows(self.l0_keys, self.l0_rows, lows, highs)
        rows = l1 if len(l0) == 0 else l0 if len(l1) == 0 else np.concatenate([l1, l0])
        tail = used - self.built_n
        if len(rows) + tail + len(self.dirty) > used * _INDEX_MAX_FRACTION:
            return None
        parts = [rows]
        if self.dirty:
            # Dirty rows are merged rows (never in the tail); a level may
            # still list them under their old key.
            extra = np.fromiter(self.dirty, dtype=np.int64, count=len(self.dirty))
            if len(rows):
                parts[0] = rows[~np.isin(rows, extra)]
            parts.append(extra)
        if tail:
            parts.append(np.arange(self.built_n, used, dtype=np.int64))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _spread3(values: np.ndarray) -> np.ndarray:
    """Spread the low 21 bits of each uint64 to every third bit."""
    v = values & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
    return np.asarray(v)


def _morton3(qx: np.ndarray, qy: np.ndarray, qz: np.ndarray) -> np.ndarray:
    key = (
        _spread3(qx.astype(np.uint64))
        | (_spread3(qy.astype(np.uint64)) << np.uint64(1))
        | (_spread3(qz.astype(np.uint64)) << np.uint64(2))
    )
    return np.asarray(key.astype(np.int64))


def _morton_keys(q: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    return _morton3(q[0], q[1], q[2])


def _spread3_int(value: int) -> int:
    spread = 0
    for bit in range(_MORTON_BITS):
        spread |= ((value >> bit) & 1) << (3 * bit)
    return spread


# Bit-spread of every 10-bit value: two lookups spread a 20-bit coordinate.
_SPREAD10 = [_spread3_int(value) for value in range(1 << 10)]


def _morton_spread(value: int) -> int:
    """Spread a coordinate of at most ``_MORTON_BITS`` bits onto every third bit."""
    return _SPREAD10[value & 1023] | (_SPREAD10[(value >> 10) & 1023] << 30)


def _morton_cover(qlo: list[int], qhi: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Key ranges of an octree cover of the quantised box.

    Cells that lie wholly inside the box are kept whole; only cells that
    straddle the boundary are subdivided.  A cell that cannot be subdivided
    without exceeding the range budget is emitted as a superset, so the
    cover never drops a point inside the box.  Adjacent ranges on the curve
    are merged.
    """
    ranges: list[tuple[int, int]] = []
    # Do not emit a partial cell coarser than the uniform level the old
    # cover used: that level keeps the covering cells within the budget,
    # and a coarser partial cell would pull in most of the collection.
    shift_floor = 0
    while True:
        spans = [
            (hi >> shift_floor) - (lo >> shift_floor) + 1 for lo, hi in zip(qlo, qhi, strict=True)
        ]
        if spans[0] * spans[1] * spans[2] <= _MORTON_MAX_CELLS:
            break
        shift_floor += 1
    # (origin x, origin y, origin z, shift).  The root covers [0, 2**bits).
    stack = [(0, 0, 0, _MORTON_BITS)]
    while stack:
        ox, oy, oz, shift = stack.pop()
        side = 1 << shift
        if (
            ox > qhi[0]
            or oy > qhi[1]
            or oz > qhi[2]
            or ox + side - 1 < qlo[0]
            or oy + side - 1 < qlo[1]
            or oz + side - 1 < qlo[2]
        ):
            continue
        inside = (
            ox >= qlo[0]
            and oy >= qlo[1]
            and oz >= qlo[2]
            and ox + side - 1 <= qhi[0]
            and oy + side - 1 <= qhi[1]
            and oz + side - 1 <= qhi[2]
        )
        if inside or shift <= shift_floor:
            cell = (
                _morton_spread(ox >> shift)
                | (_morton_spread(oy >> shift) << 1)
                | (_morton_spread(oz >> shift) << 2)
            )
            bits = 3 * shift
            ranges.append((cell << bits, ((cell + 1) << bits) - 1))
            continue
        half = side >> 1
        child = shift - 1
        for dz in (0, half):
            if oz + dz > qhi[2] or oz + dz + half - 1 < qlo[2]:
                continue
            for dy in (0, half):
                if oy + dy > qhi[1] or oy + dy + half - 1 < qlo[1]:
                    continue
                for dx in (0, half):
                    if ox + dx > qhi[0] or ox + dx + half - 1 < qlo[0]:
                        continue
                    stack.append((ox + dx, oy + dy, oz + dz, child))
    if not ranges:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    ranges.sort()
    merged: list[list[int]] = [[ranges[0][0], ranges[0][1]]]
    for low, high in ranges[1:]:
        if low <= merged[-1][1] + 1:
            if high > merged[-1][1]:
                merged[-1][1] = high
        else:
            merged.append([low, high])
    lows = np.array([item[0] for item in merged], dtype=np.int64)
    highs = np.array([item[1] for item in merged], dtype=np.int64)
    return lows, highs


def _grid_keys(q: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    drop = _MORTON_BITS - _GRID_BITS
    key = (((q[2] >> drop) << _GRID_BITS) | (q[1] >> drop)) << _GRID_BITS | (q[0] >> drop)
    return np.asarray(key)


def _grid_cover(qlo: list[int], qhi: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """One key range per (y, z) cell pair: a contiguous run of x cells.

    Falls back to whole z slabs when that would be too many runs.
    """
    drop = _MORTON_BITS - _GRID_BITS
    (x0, y0, z0), (x1, y1, z1) = (
        [v >> drop for v in qlo],
        [v >> drop for v in qhi],
    )
    side = 1 << _GRID_BITS
    if (y1 - y0 + 1) * (z1 - z0 + 1) > _GRID_MAX_RUNS:
        slabs = np.arange(z0, z1 + 1, dtype=np.int64) << (2 * _GRID_BITS)
        return slabs, slabs + (side * side - 1)
    ys = np.arange(y0, y1 + 1, dtype=np.int64)
    zs = np.arange(z0, z1 + 1, dtype=np.int64)
    base = ((zs[:, None] << _GRID_BITS) | ys[None, :]).ravel() << _GRID_BITS
    if x0 == 0 and x1 == side - 1:
        # Full x rows are contiguous along y too.
        first = np.ones(len(base), dtype=bool)
        first[1:] = base[1:] != base[:-1] + side
        last = np.ones(len(base), dtype=bool)
        last[:-1] = first[1:]
        return base[first], base[last] + (side - 1)
    return base + x0, base + x1


_SPATIAL_STRATEGIES: dict[
    str,
    tuple[
        Callable[[tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray],
        Callable[[list[int], list[int]], tuple[np.ndarray, np.ndarray]],
    ],
] = {
    "morton": (_morton_keys, _morton_cover),
    "grid": (_grid_keys, _grid_cover),
}


class _SpatialIndex:
    """Sorted space-filling keys over the x/y/z columns of one collection.

    Coordinates are quantised monotonically (floor of an affine map,
    clamped), so a row inside a box always quantises inside the quantised
    box whatever its value; rows whose x/y/z are not all plain numbers get
    ``_KEY_UNINDEXED`` and are always candidates.
    """

    __slots__ = ("high", "low", "run", "strategy")

    def __init__(self, strategy: str) -> None:
        self.strategy = strategy
        self.run = _SortedRun()
        self.low = [0.0, 0.0, 0.0]
        self.high = [1.0, 1.0, 1.0]

    def _columns(self, col: _Collection) -> list[_NumColumn]:
        return [col.columns[axis] for axis in _SPATIAL_AXES]  # type: ignore[misc]

    def _keys(self, col: _Collection, rows: np.ndarray) -> np.ndarray:
        columns = self._columns(col)
        ok = columns[0].state[rows] == _VALID
        ok &= columns[1].state[rows] == _VALID
        ok &= columns[2].state[rows] == _VALID
        top = float((1 << _MORTON_BITS) - 1)
        quantised = []
        for axis, column in enumerate(columns):
            low = self.low[axis]
            scale = (1 << _MORTON_BITS) / (self.high[axis] - low)
            values = np.where(ok, column.vals[rows], low)
            cells = np.floor((values - low) * scale)
            np.clip(cells, 0.0, top, out=cells)
            quantised.append(cells.astype(np.int64))
        keys = _SPATIAL_STRATEGIES[self.strategy][0]((quantised[0], quantised[1], quantised[2]))
        keys[~ok] = _KEY_UNINDEXED
        return keys

    def _outside(self, col: _Collection, rows: np.ndarray) -> bool:
        """True when a finite coordinate of *rows* lies outside the domain."""
        for axis, column in enumerate(self._columns(col)):
            values = column.vals[rows]
            values = values[np.isfinite(values)]
            if len(values) and (
                float(values.min()) < self.low[axis] or float(values.max()) > self.high[axis]
            ):
                return True
        return False

    def _fit(self, col: _Collection) -> None:
        """Quantisation domain for the current rows: the unit cube when the
        data fits in it (the clients' normalised coordinates), otherwise the
        data's bounding box with headroom so a growing map rebuilds rarely."""
        for axis, column in enumerate(self._columns(col)):
            values = column.vals[: col.n]
            values = values[np.isfinite(values)]
            low, high = 0.0, 1.0
            if len(values):
                lo = float(np.min(values))
                hi = float(np.max(values))
                if lo < 0.0 or hi > 1.0:
                    pad = 0.25 * (hi - lo) or 1.0
                    low, high = lo - pad, hi + pad
            self.low[axis], self.high[axis] = low, high

    def maintain(self, col: _Collection) -> None:
        run = self.run
        if not run.needs(col.n):
            return
        col.sync()
        if self._outside(col, run.pending(col.n)):
            # Keys depend on the domain: start over with one that fits.
            run.reset()
            self._fit(col)
        run.refresh(col.n, lambda rows: self._keys(col, rows))

    def _cell(self, axis: int, value: float) -> int:
        low = self.low[axis]
        top = float((1 << _MORTON_BITS) - 1)
        cell = (value - low) * ((1 << _MORTON_BITS) / (self.high[axis] - low))
        return int(math.floor(min(max(cell, 0.0), top)))

    def candidates(
        self, col: _Collection, box: list[tuple[float, float] | None]
    ) -> np.ndarray | None:
        top = (1 << _MORTON_BITS) - 1
        qlo, qhi = [0, 0, 0], [top, top, top]
        for axis, bounds in enumerate(box):
            if bounds is None:
                continue
            if bounds[0] > bounds[1]:
                # Inverted range: nothing valid matches; opaque rows still do.
                qlo, qhi = [1, 1, 1], [0, 0, 0]
                break
            qlo[axis] = self._cell(axis, bounds[0])
            qhi[axis] = self._cell(axis, bounds[1])
        if qlo[0] > qhi[0]:
            lows = highs = np.array([_KEY_UNINDEXED], dtype=np.int64)
        else:
            lows, highs = _SPATIAL_STRATEGIES[self.strategy][1](qlo, qhi)
            lows = np.append(lows, _KEY_UNINDEXED)
            highs = np.append(highs, _KEY_UNINDEXED)
        return self.run.candidates(lows, highs, col.n)


def _largest(scores: np.ndarray, count: int) -> np.ndarray:
    """Positions of the *count* largest of *scores* (``count < len(scores)``).

    For long arrays the *count*-th largest of a strided sample is a lower
    bound of the true cut (at least *count* scores reach it), so only the
    scores at or above it need partitioning: one comparison pass instead
    of a partition of everything.
    """
    total = len(scores)
    if total >= _TOP_SAMPLE_MIN and 2 * _TOP_SAMPLE_STRIDE * count <= total:
        sample = scores[::_TOP_SAMPLE_STRIDE]
        cut = np.partition(sample, len(sample) - count)[len(sample) - count]
        at = np.flatnonzero(scores >= cut)
        if len(at) == count:
            return at
        if len(at) > count:
            return np.asarray(at[np.argpartition(scores[at], len(at) - count)[len(at) - count :]])
    return np.asarray(np.argpartition(scores, total - count)[total - count :])


# ------------------------------------------------------------------
# Collections
# ------------------------------------------------------------------


class _Point:
    """Read-only view of one stored point (``id``, ``vector``, ``payload``).

    ``payload`` is the stored dict itself: treat it as read-only.
    """

    __slots__ = ("_col", "id", "payload")

    def __init__(self, col: _Collection, point_id: Any, payload: dict[str, Any]) -> None:
        self._col = col
        self.id = point_id
        self.payload = payload

    @property
    def vector(self) -> list[float]:
        col = self._col
        with col.lock:  # rows move on compaction, the matrix on growth
            vector: list[float] = col.exact[col.id_to_row[self.id]].tolist()
        return vector


class _PointsView(Mapping[Any, _Point]):
    """Read-only ``id -> point`` mapping in insertion order.

    For code that used to walk the old ``points`` dict (the demo's heatmap);
    iteration takes a snapshot under the store lock.
    """

    __slots__ = ("_col",)

    def __init__(self, col: _Collection) -> None:
        self._col = col

    def __getitem__(self, point_id: Any) -> _Point:
        col = self._col
        with col.lock:
            return _Point(col, point_id, col.payloads[col.id_to_row[point_id]])

    def __iter__(self) -> Iterator[Any]:
        with self._col.lock:
            return iter(list(self._col.id_to_row))

    def __len__(self) -> int:
        return len(self._col.id_to_row)

    def __contains__(self, point_id: object) -> bool:
        return point_id in self._col.id_to_row

    def values(self) -> list[_Point]:  # type: ignore[override]
        col = self._col
        with col.lock:
            payloads = col.payloads
            return [_Point(col, pid, payloads[row]) for pid, row in col.id_to_row.items()]

    def items(self) -> list[tuple[Any, _Point]]:  # type: ignore[override]
        return [(point.id, point) for point in self.values()]


class _Collection:
    """Columnar storage for one collection (see the module docstring)."""

    def __init__(
        self, name: str, vector_size: int, distance: str, lock: threading.RLock | None = None
    ) -> None:
        self.lock = lock if lock is not None else threading.RLock()
        self.name = name
        self.vector_size = vector_size
        self.distance = distance  # "cosine" | "dot" | "euclidean"
        self.payload_indices: set[str] = set()
        self.capacity = 0
        self.n = 0  # rows in use, dead ones included
        # Rows below this have their float32 copy, norm and column entries
        # derived; newer rows are derived in bulk before the next read.
        self.synced = 0
        self.known_keys: set[Any] = set()
        self.dead = 0
        # Bounds on the norms of the derived rows (largest, smallest
        # non-zero): they decide whether float32 ranking is trustworthy
        # and how far a float32 score can be from the exact one.
        self.norm_hi = 0.0
        self.norm_lo = math.inf
        self.rescored = 0  # rows scored in float64 by the last top()
        # Bumped whenever a derived row changes a column entry, dies or
        # moves; `latest` entries computed under another version are stale.
        self.version = 0
        self.latest: dict[tuple[str, str, str], tuple[int, int, int, float]] = {}
        self.vecs = np.empty((0, vector_size), dtype=np.float32)  # ranking copy
        self.exact = np.empty((0, vector_size), dtype=np.float64)  # as written
        self.norms = np.empty(0, dtype=np.float32)  # zero norms stored as 1.0
        self.live = np.empty(0, dtype=bool)
        self.ids: list[Any] = []
        self.payloads: list[Any] = []
        self.id_to_row: dict[Any, int] = {}
        self.columns: dict[str, _NumColumn | _StrColumn] = {}
        for key in _NUMERIC_KEYS:
            self.columns[key] = _NumColumn(0)
        for key in _STRING_KEYS:
            self.columns[key] = _StrColumn(0)
        self.spatial = _SpatialIndex(_SPATIAL_INDEX) if _SPATIAL_INDEX != "mask" else None
        self.eq_runs: dict[str, _SortedRun] = {key: _SortedRun() for key in _EQ_INDEXED_KEYS}

    @property
    def points(self) -> _PointsView:
        return _PointsView(self)

    @property
    def live_count(self) -> int:
        return len(self.id_to_row)

    # -- storage -------------------------------------------------------

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["lock"]  # not copyable; the owning store hands its own back
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.lock = threading.RLock()

    def reserve(self, rows: int) -> None:
        if rows > self.capacity:
            # Exactly what is asked for at first (a collection of a few
            # points costs a few rows), doubling while small, then 12.5%.
            capacity = self.capacity
            grown = capacity * 2 if capacity < 256 else capacity + (capacity >> 3)
            self._resize(max(rows, grown))

    def _resize(self, capacity: int) -> None:
        """Grow or shrink every per-row array in place.

        ``ndarray.resize`` reallocates instead of allocate-copy-free, which
        on large arrays would leave the old block resident in the allocator
        (several times the live size after repeated growth).  Nothing holds
        a view across this call: every access goes through ``self`` under
        the store lock.
        """
        self.vecs.resize((capacity, self.vector_size), refcheck=False)
        self.exact.resize((capacity, self.vector_size), refcheck=False)
        self.norms.resize(capacity, refcheck=False)
        self.live.resize(capacity, refcheck=False)  # new slots are dead (False)
        for column in self.columns.values():
            column.resize(capacity)
        self.capacity = capacity

    def note_keys(self, payload: Any) -> None:
        """Create numeric columns for ``hilbert_r*`` keys seen for the first time."""
        if not isinstance(payload, dict):
            return
        known = self.known_keys
        if payload.keys() <= known:
            return
        for key in payload:
            if key in known:
                continue
            known.add(key)
            if type(key) is str and key not in self.columns and _HILBERT_KEY.match(key):
                column = _NumColumn(self.capacity)
                live = self.live[: self.synced].tolist()
                for row in range(self.synced):
                    if live[row]:
                        column.set_new(row, _field(self.payloads[row], key))
                self.columns[key] = column

    def append(
        self,
        ids: list[Any],
        vectors: list[Any],
        payloads: list[Any],
        keys: list[Any] | None = None,
    ) -> None:
        """Store new rows; derived data is filled in by :meth:`sync`.

        *keys* are the mapping keys when they are not the ids themselves
        (equal objects: the id written first stays the key).  Nothing is
        changed when a vector cannot be stored.
        """
        count = len(ids)
        start, stop = self.n, self.n + count
        self.reserve(stop)
        if count == 1:
            self.exact[start] = _as_row(vectors[0])
        else:
            block: Any = vectors
            if all(type(vector) is list for vector in vectors):
                buffer = array("d")
                try:
                    for vector in vectors:
                        buffer.fromlist(vector)
                except TypeError:
                    pass
                else:
                    block = np.frombuffer(buffer).reshape(count, self.vector_size)
            self.exact[start:stop] = block
        self.live[start:stop] = True
        self.ids.extend(ids)
        self.payloads.extend(payloads)
        id_to_row = self.id_to_row
        for row, point_id in enumerate(ids if keys is None else keys, start):
            id_to_row[point_id] = row
        self.n = stop
        for payload in payloads:
            self.note_keys(payload)

    def sync(self) -> None:
        """Derive the float32 copy, norms and column entries of new rows."""
        start, stop = self.synced, self.n
        if start == stop:
            return
        block = self.exact[start:stop]
        payloads = self.payloads[start:stop]
        plain = all(type(payload) is dict for payload in payloads)
        if stop - start < 8:
            for at, row in enumerate(range(start, stop)):
                self._derive_vector(row, block[at])
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                # Values float32 cannot hold become inf; the norm bounds
                # then keep the float32 copy out of every ranking.
                self.vecs[start:stop] = block
                norms = np.sqrt(np.einsum("ij,ij->i", block, block))
                self._note_norms(norms)
                norms[norms == 0] = 1.0
                self.norms[start:stop] = norms
        if stop - start < 8:
            for key, column in self.columns.items():
                for row, payload in enumerate(payloads, start):
                    column.set_new(row, payload.get(key) if plain else _field(payload, key))
        elif plain:
            for key, column in self.columns.items():
                column.set_block(start, [payload.get(key) for payload in payloads])
        else:
            for key, column in self.columns.items():
                column.set_block(start, [_field(payload, key) for payload in payloads])
        self.synced = stop

    def _derive_vector(self, row: int, stored: np.ndarray) -> None:
        """float32 copy and norm of one row."""
        norm = math.sqrt(float(np.dot(stored, stored)))
        if norm < _FAST_NORM_MAX:
            self.vecs[row] = stored
        else:  # may not fit float32 (see sync)
            with np.errstate(over="ignore", invalid="ignore"):
                self.vecs[row] = stored
        if norm > self.norm_hi or norm != norm:
            self.norm_hi = norm if norm == norm else math.inf
        if 0.0 < norm < self.norm_lo:
            self.norm_lo = norm
        self.norms[row] = norm if norm else 1.0

    def _note_norm(self, norm: float) -> None:
        if norm > self.norm_hi or norm != norm:
            self.norm_hi = norm if norm == norm else math.inf
        if 0.0 < norm < self.norm_lo:
            self.norm_lo = norm

    def _note_norms(self, norms: np.ndarray) -> None:
        self._note_norm(float(norms.max()))
        low = float(norms.min())
        if low == 0.0:
            positive = norms[norms > 0]
            low = float(positive.min()) if len(positive) else math.inf
        self._note_norm(low)

    def _refit_norms(self) -> None:
        """Tighten the norm bounds to the rows in use (after compaction)."""
        if self.norm_lo >= _FAST_NORM_MIN and self.norm_hi <= _FAST_NORM_MAX:
            # In this range the float32 norms are the true ones to 1e-7
            # (a zero norm is stored as 1.0, which only loosens the bounds).
            self.norm_hi, self.norm_lo = 0.0, math.inf
            if self.n:
                norms = self.norms[: self.n]
                self.norm_hi = float(np.max(norms)) * (1.0 + 1e-6)
                self.norm_lo = float(np.min(norms)) / (1.0 + 1e-6)
            return
        self.norm_hi, self.norm_lo = 0.0, math.inf
        step = max(1, _COMPACT_CHUNK_BYTES // (8 * max(self.vector_size, 1)))
        with np.errstate(over="ignore", invalid="ignore"):
            for start in range(0, self.n, step):
                block = self.exact[start : start + step]
                self._note_norms(np.sqrt(np.einsum("ij,ij->i", block, block)))

    def overwrite(self, row: int, point_id: Any, vector: Any, payload: Any) -> None:
        self.exact[row] = _as_row(vector)
        previous = self.payloads[row]
        self.ids[row] = point_id  # an equal id of another type replaces the old one
        self.payloads[row] = payload
        self.note_keys(payload)
        if row >= self.synced:
            return
        self.version += 1
        self._derive_vector(row, self.exact[row])
        plain = type(payload) is dict and type(previous) is dict
        moved = False
        for key, column in self.columns.items():
            if plain:
                new, old = payload.get(key), previous.get(key)
            else:
                new, old = _field(payload, key), _field(previous, key)
            if new is old or (type(new) is type(old) and type(new) in _ATOMIC and new == old):
                continue  # same column entry
            if column.set_row(row, new):
                moved = moved or key in _SPATIAL_AXES
                run = self.eq_runs.get(key)
                if run is not None:
                    run.touch(row)
        if moved and self.spatial is not None:
            self.spatial.run.touch(row)

    def update_payload(self, row: int, patch: Any) -> bool:
        """``payload.update(patch)``; True when a derived column entry changed.

        Raises whatever ``dict.update`` raises for the stored payload and
        *patch*; the columns follow the payload even when it stops half-way.
        """
        stored = self.payloads[row]
        if type(patch) is dict and isinstance(stored, dict):
            stored.update(patch)
            self.note_keys(patch)
            if row >= self.synced:
                return False
            changed = False
            for key, value in patch.items():
                column = self.columns.get(key)
                if column is not None and column.set_row(row, value):
                    changed = True
                    self._touch(row, key)
        else:
            try:
                stored.update(patch)
            finally:
                changed = self._rederive(row)
                self.version += 1
            return changed
        if changed:
            self.version += 1
        return changed

    def _touch(self, row: int, key: str) -> None:
        if key in _SPATIAL_AXES and self.spatial is not None:
            self.spatial.run.touch(row)
        run = self.eq_runs.get(key)
        if run is not None:
            run.touch(row)

    def _rederive(self, row: int) -> bool:
        """Re-read every column entry of *row* from its payload."""
        stored = self.payloads[row]
        self.note_keys(stored)
        if row >= self.synced:
            return False
        changed = False
        for key, column in self.columns.items():
            if column.set_row(row, _field(stored, key)):
                changed = True
                self._touch(row, key)
        return changed

    def remove(self, row: int) -> None:
        """Tombstone a row (the caller has called :meth:`sync`)."""
        del self.id_to_row[self.ids[row]]
        self.ids[row] = None
        self.payloads[row] = None
        self.live[row] = False
        self.dead += 1
        self.version += 1

    def _codes_of(self, key: str) -> Callable[[np.ndarray], np.ndarray]:
        codes = self.columns[key].codes  # type: ignore[union-attr]
        return lambda rows: codes[rows].astype(np.int64)

    def after_write(self) -> None:
        """Compaction and index upkeep; called once at the end of every write."""
        if self.n - self.synced >= _SYNC_MAX_PENDING:
            self.sync()
        if self.dead >= _COMPACT_MIN_DEAD and self.dead * 4 >= self.n:
            self._compact()
        if self.spatial is not None:
            self.spatial.maintain(self)
        for key, run in self.eq_runs.items():
            if run.needs(self.n):
                self.sync()
                run.refresh(self.n, self._codes_of(key))

    def _compact(self) -> None:
        """Drop dead rows, preserving the relative order of live rows."""
        self.sync()
        live = self.live[: self.n].copy()
        keep = np.flatnonzero(live)
        count = len(keep)
        # Move the matrices in place, front to back in small steps: row i
        # comes from keep[i] >= i, so a step never overwrites a row a later
        # step still has to read, and no second copy of the live rows is
        # ever allocated.  Rows before the first dead one stay where they are.
        first = int(np.argmin(live)) if count < self.n else count
        step = max(1, _COMPACT_CHUNK_BYTES // (8 * max(self.vector_size, 1)))
        for start in range(first, count, step):
            source = keep[start : start + step]
            stop = start + len(source)
            self.vecs[start:stop] = self.vecs[source]
            self.exact[start:stop] = self.exact[source]
        self.norms[:count] = self.norms[keep]
        self.live[:count] = True
        self.live[count:] = False
        recoded = {key: column.take(keep) for key, column in self.columns.items()}
        rows = keep.tolist()
        old_ids, old_payloads = self.ids, self.payloads
        self.ids = [old_ids[row] for row in rows]
        self.payloads = [old_payloads[row] for row in rows]
        self.id_to_row = {key: at for at, key in enumerate(self.id_to_row)}
        self.n = self.synced = count
        self.dead = 0
        self.version += 1
        self.latest.clear()
        # The sorted runs stay sorted: drop the dead rows and renumber.
        new_row = np.cumsum(live, dtype=np.int64) - 1
        if self.spatial is not None:
            self.spatial.run.remap(live, new_row)
        for key, run in self.eq_runs.items():
            if recoded[key]:
                run.reset()  # the keys were dictionary codes that changed
            else:
                run.remap(live, new_row)
        if self.capacity > 4 * max(count, 64):
            self._resize(max(2 * count, 64))
        self._refit_norms()

    # -- latest row of a string-keyed group ----------------------------

    def latest_of(
        self, key: str, value: str, order_by: str, column: _NumColumn
    ) -> tuple[int, float] | None:
        """``(row, order value)`` of the last row of the ascending stable
        *order_by* scroll over the rows whose *key* equals *value*.

        ``None`` when there is no such row or one of them does not hold a
        plain number under *order_by* (the caller then takes the general
        route).  The answer is remembered per group and advanced over the
        rows appended since, so a stream of appends pays for the new rows
        only; any other change to a derived row starts it over.
        """
        self.sync()
        token = (key, value, order_by)
        start, row, best = 0, -1, -math.inf
        hit = self.latest.get(token)
        if hit is not None and hit[0] == self.version:
            _, start, row, best = hit
            if start == self.n:
                return row, best
        rows, _, _ = self.select({key: value}, start, self.n, use_index=start == 0)
        assert rows is not None
        if len(rows):
            if not bool((column.state[rows] == _VALID).all()):
                self.latest.pop(token, None)
                return None
            values = column.vals[rows]
            top = float(values.max())
            if top >= best:  # ties go to the later row
                row, best = int(rows[values == top].max()), top
        elif row < 0:
            return None
        if len(self.latest) >= _LATEST_GROUPS_MAX:
            self.latest.clear()
        self.latest[token] = (self.version, self.n, row, best)
        return row, best

    # -- filtering -----------------------------------------------------

    def select(
        self,
        filters: dict | None,
        start: int = 0,
        stop: int | None = None,
        *,
        use_index: bool = True,
    ) -> tuple[np.ndarray | None, int, str]:
        """Rows in ``[start, stop)`` whose payload matches *filters*.

        Returns ``(rows, scanned, index_name)``.  ``rows`` is ``None`` when
        every row of the range matches (no filter, no dead rows); otherwise
        an int64 array, ascending unless an index supplied the candidates.
        """
        self.sync()
        if stop is None:
            stop = self.n
        span = stop - start
        plans: list[_NumPlan | _StrPlan] = []
        python_all = False
        if filters:
            for key, condition in filters.items():
                column = self.columns.get(key)
                if column is None:
                    python_all = True
                    continue
                plan = column.plan(key, condition)
                if plan is _UNPLANNABLE:
                    python_all = True
                elif plan is not None:
                    plans.append(plan)
            plans.sort(key=lambda plan: plan.priority)
            # A range that already covers every stored value cannot drop a row.
            # Full-height axes (z in [0, 1]) are the common case on spatial queries.
            plans = [
                plan for plan in plans if not (type(plan) is _NumPlan and plan.tautological(self.n))
            ]
        if not plans and not python_all:
            if not self.dead:
                return None, span, "none"
            return np.flatnonzero(self.live[start:stop]) + start, span, "none"

        rows: np.ndarray | None = None
        needs_python: np.ndarray | None = None
        index_name = "none"
        scanned = span
        if use_index and plans and start == 0 and stop == self.n:
            rows, index_name = self._index_candidates(plans)
        if rows is not None:
            scanned = len(rows)
            if self.dead:
                rows = rows[self.live[rows]]
        else:
            # Contiguous column scans until the survivors are few enough to gather.
            sel = slice(start, stop)
            mask: np.ndarray | None = self.live[start:stop].copy() if self.dead else None
            done = 0
            for plan in plans:
                part, other = plan.mask(sel)
                done += 1
                if mask is None:
                    mask = part
                else:
                    mask &= part
                if other is not None:
                    needs_python = other if needs_python is None else needs_python | other
                if done < len(plans) and np.count_nonzero(mask) * 8 < span:
                    break
            plans = plans[done:]
            if mask is None:
                rows = np.arange(start, stop, dtype=np.int64)
            else:
                picked = np.flatnonzero(mask)
                if needs_python is not None:
                    needs_python = needs_python[picked]
                rows = picked + start if start else picked
        for plan in plans:
            if not len(rows):
                break
            part, other = plan.mask(rows)
            if other is not None:
                needs_python = other if needs_python is None else needs_python | other
            rows = rows[part]
            if needs_python is not None:
                needs_python = needs_python[part]
        if python_all or (needs_python is not None and needs_python.any()):
            assert filters is not None
            payloads = self.payloads
            if python_all or needs_python is None:
                keep = [_matches(payloads[row], filters) for row in rows.tolist()]
                rows = rows[np.array(keep, dtype=bool)]
            else:
                keep_mask = np.ones(len(rows), dtype=bool)
                for at in np.flatnonzero(needs_python).tolist():
                    keep_mask[at] = _matches(payloads[int(rows[at])], filters)
                rows = rows[keep_mask]
        return rows, scanned, index_name

    def _index_candidates(self, plans: list[_NumPlan | _StrPlan]) -> tuple[np.ndarray | None, str]:
        """Smallest candidate set an index can offer for *plans* (or None)."""
        best: np.ndarray | None = None
        name = "none"
        spatial = self.spatial
        if spatial is not None and spatial.run.built_n:
            box: list[tuple[float, float] | None] = [None, None, None]
            for plan in plans:
                if type(plan) is _NumPlan:
                    for axis, key in enumerate(_SPATIAL_AXES):
                        if plan.column is self.columns[key]:
                            box[axis] = plan.bounds()
            if any(bounds is not None for bounds in box):
                best = spatial.candidates(self, box)
                if best is not None:
                    name = spatial.strategy
        for key, run in self.eq_runs.items():
            if not run.built_n:
                continue
            column = self.columns[key]
            for plan in plans:
                if type(plan) is _StrPlan and plan.column is column:
                    wanted = [-2, *plan.codes]
                    if plan.null_ok:
                        wanted.append(-1)
                    keys = np.array(wanted, dtype=np.int64)
                    rows = run.candidates(keys, keys, self.n)
                    if rows is not None and (best is None or len(rows) < len(best)):
                        best, name = rows, f"eq:{key}"
        return best, name

    # -- scoring -------------------------------------------------------

    def _score_block(self, block: np.ndarray, query: np.ndarray, query_norm: float) -> np.ndarray:
        if self.distance == "euclidean":
            diff = block - query
            return np.asarray(-np.sqrt(np.einsum("ij,ij->i", diff, diff)))
        part = block @ query
        if self.distance == "cosine":
            norms = np.sqrt(np.einsum("ij,ij->i", block, block))
            norms[norms == 0] = 1.0
            part /= norms * query_norm
        return np.asarray(part)

    def _score_exact(
        self, rows: np.ndarray | None, query: np.ndarray, query_norm: float
    ) -> np.ndarray:
        """float64 scores of *rows* (``None``: every row in use) from the
        vectors exactly as written."""
        used = self.n
        count = used if rows is None else len(rows)
        self.rescored += count
        scores = np.empty(count, dtype=np.float64)
        if rows is None or count > used * _FULL_SCORE_FRACTION:
            # Sequential passes over the matrix beat a gather of that size.
            full = scores if rows is None else np.empty(used, dtype=np.float64)
            for at in range(0, used, _SCORE_CHUNK):
                stop = min(at + _SCORE_CHUNK, used)
                full[at:stop] = self._score_block(self.exact[at:stop], query, query_norm)
            return full if rows is None else np.asarray(full[rows])
        for at in range(0, count, _SCORE_CHUNK):
            block = self.exact[rows[at : at + _SCORE_CHUNK]]
            scores[at : at + _SCORE_CHUNK] = self._score_block(block, query, query_norm)
        return scores

    def _score_fast(self, rows: np.ndarray | None, query: np.ndarray) -> np.ndarray:
        """float32 ranking scores (same order as the exact ones up to rounding).

        Cosine scores omit the constant query norm; euclidean scores are
        negated squared distances.
        """
        used = self.n
        count = used if rows is None else len(rows)
        if self.distance != "euclidean":
            if rows is None:
                scores = self.vecs[:used] @ query
                norms = self.norms[:used]
            elif count > used * _FULL_SCORE_FRACTION:
                scores = (self.vecs[:used] @ query)[rows]
                norms = self.norms[rows]
            else:
                scores = np.empty(count, dtype=np.float32)
                for at in range(0, count, _SCORE_CHUNK):
                    scores[at : at + _SCORE_CHUNK] = self.vecs[rows[at : at + _SCORE_CHUNK]] @ query
                norms = self.norms[rows]
            if self.distance == "cosine":
                scores = scores / norms
            return np.asarray(scores)
        scores = np.empty(count, dtype=np.float32)
        for at in range(0, count, _SCORE_CHUNK):
            if rows is None:
                chunk = self.vecs[at : min(at + _SCORE_CHUNK, used)] - query
            else:
                chunk = self.vecs[rows[at : at + _SCORE_CHUNK]] - query
            scores[at : at + _SCORE_CHUNK] = -np.einsum("ij,ij->i", chunk, chunk)
        return scores

    def _fast_floor(self, kth: float, query_norm: float) -> float:
        """The float32 ranking score below which no row can have an exact
        score of *kth* or more.

        Worst-case rounding of the float32 pass (conversion of both vectors,
        *dim* products and additions, the norm division), valid while the
        norms are inside ``_FAST_NORM_MIN.._FAST_NORM_MAX``:

        * dot: ``|fast - exact| <= (dim + 4) u |v| |q|``
        * cosine: ``|fast / |q| - exact| <= (dim + 6) u``
        * euclidean, with ``fast = -d32**2`` and ``exact = -d``:
          ``d32 <= d (1 + (dim + 4) u) + 3 u (|v| + |q|)``
        """
        u = _FLOAT32_EPS
        dim = self.vector_size
        if self.distance == "dot":
            return kth - (dim + 4) * u * self.norm_hi * query_norm
        if self.distance == "cosine":
            return (kth - (dim + 6) * u) * query_norm
        reach = -kth * (1.0 + (dim + 4) * u) + 3 * u * (self.norm_hi + query_norm)
        return -(reach * reach) * (1.0 + 8 * u)

    def _shortlist(
        self,
        rows: np.ndarray | None,
        query: np.ndarray,
        query_norm: float,
        top_k: int,
        shortlist: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rank in float32, re-score in float64: ``(rows, exact scores)`` of
        a subset guaranteed to hold the exact top *top_k*.

        The float32 pass alone cannot promise that (near-equal scores, tight
        euclidean clusters far from the origin), so the cut is checked: when
        a row left out could still reach the k-th exact score of the
        shortlist, every row that could is re-scored as well.
        """
        fast = self._score_fast(rows, query.astype(np.float32))
        at = _largest(fast, shortlist)
        short = at if rows is None else rows[at]
        scores = self._score_exact(short, query, query_norm)
        if top_k < 1:
            return short, scores
        kth = float(np.partition(scores, shortlist - top_k)[shortlist - top_k])
        floor = self._fast_floor(kth, query_norm)
        if float(fast[at].min()) < floor:
            return short, scores  # every row left out is provably worse
        floor32 = np.nextafter(np.float32(floor), np.float32(-np.inf))
        at = np.flatnonzero(fast >= floor32)
        short = at if rows is None else rows[at]
        return short, self._score_exact(short, query, query_norm)

    def top(
        self, rows: np.ndarray | None, query_vector: Any, limit: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The best *limit* of *rows*: ``(rows, float64 scores)``, best first.

        The result is the top-k by the exact float64 scores, equal scores in
        insertion order.  Large candidate sets are first ranked in float32
        (see :meth:`_shortlist`); collections or queries whose norms are
        outside the range float32 handles are scored in float64 throughout.
        """
        count = self.n if rows is None else len(rows)
        # limit < 1 is not part of the contract (0 has always meant "everything").
        top_k = min(limit, count) if limit >= 1 else max(count + limit, 0)
        query = np.asarray(query_vector, dtype=np.float64)
        query_norm = float(np.linalg.norm(query))
        self.rescored = 0
        if self.distance == "cosine" and query_norm == 0:
            picked = np.arange(top_k, dtype=np.int64) if rows is None else np.sort(rows)[:top_k]
            return picked, np.zeros(len(picked), dtype=np.float64)
        shortlist = top_k + max(top_k, 32)
        if (
            shortlist < count
            and self.norm_lo >= _FAST_NORM_MIN
            and self.norm_hi <= _FAST_NORM_MAX
            and _FAST_NORM_MIN <= query_norm <= _FAST_NORM_MAX
        ):
            short, scores = self._shortlist(rows, query, query_norm, top_k, shortlist)
        else:
            scores = self._score_exact(rows, query, query_norm)
            short = np.arange(count, dtype=np.int64) if rows is None else rows
        if top_k >= 1 and 4 * top_k + 256 < len(short):
            # Reduce to the rows that can make the cut before the full sort.
            edge = scores[np.argpartition(scores, len(scores) - top_k)[len(scores) - top_k]]
            above = np.flatnonzero(scores > edge)
            ties = np.flatnonzero(scores == edge)
            need = top_k - len(above)
            if 0 < need <= len(ties):  # otherwise NaN scores: sort everything
                if need < len(ties):  # the earliest rows among the ties
                    ties = ties[np.argpartition(short[ties], need - 1)[:need]]
                keep = np.concatenate([above, ties])
                short, scores = short[keep], scores[keep]
        order = np.lexsort((short, -scores))[:top_k]
        return short[order], scores[order]

    # -- results -------------------------------------------------------

    def to_dicts(self, rows: np.ndarray, scores: np.ndarray | None = None) -> list[dict]:
        """Defensive copies of the stored points of *rows* (plain Python types)."""
        row_list = rows.tolist()
        vectors = self.exact[rows].tolist()
        ids, payloads = self.ids, self.payloads
        results: list[dict] = [
            {"id": ids[row], "vector": vector, "payload": _copy_payload(payloads[row])}
            for row, vector in zip(row_list, vectors, strict=True)
        ]
        if scores is not None:
            for result, score in zip(results, scores.tolist(), strict=True):
                result["score"] = score
        return results


class MemoryStore:
    """In-memory vector store with the same semantics as Qdrant.

    Thread-safe: every public method runs under one re-entrant lock, so
    concurrent readers and writers on different threads never observe a
    half-applied write, a reallocated array or a compaction in progress.
    For async usage, wrap calls in ``asyncio.to_thread``.

    ``last_search_stats`` describes the most recent :meth:`search`:
    ``rows_scanned`` (rows examined after index selection), ``rows_total``
    (live rows), ``index`` (``"morton"``, ``"grid"``, ``"eq:<field>"`` or
    ``"none"``), ``matched`` (rows that passed the filter) and
    ``rescored`` (rows scored in float64; above twice the limit when the
    float32 ranking could not settle the top-k by itself).

    Payload values are compared exactly as Python compares them.  Plain
    ``int``/``float``/``bool``/``str`` values and ``np.float64``/
    ``np.int64``/``np.str_`` scalars are answered from typed columns;
    anything else (other numpy scalar types included) is evaluated per
    point and makes filters on that field slower, never different.
    """

    def __init__(self) -> None:
        self._collections: dict[str, _Collection] = {}
        self._lock = threading.RLock()
        self.last_search_stats: dict[str, Any] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # The lock cannot be copied or pickled; a copy gets its own.
        with self._lock:
            state = self.__dict__.copy()
            state["_collections"] = dict(self._collections)
        del state["_lock"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()
        for col in self._collections.values():
            col.lock = self._lock

    # ------------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------------

    def create_collection(self, name: str, vector_size: int, distance: str = "cosine") -> None:
        with self._lock:
            if name not in self._collections:
                self._collections[name] = _Collection(name, vector_size, distance, self._lock)

    def collection_exists(self, name: str) -> bool:
        return name in self._collections

    def delete_collection(self, name: str) -> None:
        """Remove a collection and all its points."""
        with self._lock:
            self._collections.pop(name, None)

    def create_payload_index(self, collection: str, field_name: str) -> None:
        with self._lock:
            col = self._collections.get(collection)
            if col is not None:
                col.payload_indices.add(field_name)
                col.note_keys({field_name: None})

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
        with self._lock:
            col = self._collections[collection]
            size = col.vector_size
            # Validate the whole batch before any row is written, so a bad
            # vector cannot leave a partial upsert behind.
            checked: list[tuple[Any, Any, Any]] = []
            for p in points:
                vector = p["vector"]
                if type(vector) is not list and not isinstance(vector, (tuple, np.ndarray)):
                    vector = list(vector)
                if len(vector) != size:
                    raise ValueError(
                        f"vector for point {p['id']!r} has dimension {len(vector)}, "
                        f"expected {size} for collection {collection!r}"
                    )
                checked.append((p["id"], vector, _copy_payload(p["payload"])))
            id_to_row = col.id_to_row
            new_ids: list[Any] = []
            new_vectors: list[Any] = []
            new_payloads: list[Any] = []
            pending: dict[Any, int] = {}
            repeated = False
            try:
                for point_id, vector, payload in checked:
                    row = id_to_row.get(point_id)
                    if row is not None:
                        col.overwrite(row, point_id, vector, payload)
                        continue
                    at = pending.get(point_id)
                    if at is None:
                        pending[point_id] = len(new_ids)
                        new_ids.append(point_id)
                        new_vectors.append(vector)
                        new_payloads.append(payload)
                    else:  # the same new id twice in one call: last write wins
                        repeated = True
                        new_ids[at] = point_id
                        new_vectors[at] = vector
                        new_payloads[at] = payload
            finally:
                if new_ids:
                    keys = list(pending) if repeated else None
                    col.append(new_ids, new_vectors, new_payloads, keys)
                col.after_write()

    def set_payload(self, collection: str, point_id: str, payload: dict) -> None:
        with self._lock:
            col = self._collections[collection]
            row = col.id_to_row.get(point_id)
            if row is not None and col.update_payload(row, _copy_payload(payload)):
                col.after_write()  # a column entry changed: index upkeep

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_points(self, collection: str, ids: list[str]) -> int:
        """Delete points by id.  Returns the number actually removed."""
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return 0
            removed = 0
            col.sync()
            for point_id in ids:
                row = col.id_to_row.get(point_id)
                if row is not None:
                    col.remove(row)
                    removed += 1
            if removed:
                col.after_write()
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
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return 0
            col.sync()
            column = col.columns.get(field)
            low, high = _bound_as_float(start_ms), _bound_as_float(end_ms_exclusive)
            payloads = col.payloads
            if type(column) is _NumColumn and low is not None and high is not None:
                values = column.vals[: col.n]
                mask = (values >= low) & (values < high)
                mask &= col.live[: col.n]
                doomed = np.flatnonzero(mask).tolist()
                if column.n_other:
                    opaque = np.flatnonzero((column.state[: col.n] == _OTHER) & col.live[: col.n])
                    doomed.extend(
                        row
                        for row in opaque.tolist()
                        if start_ms <= payloads[row].get(field) < end_ms_exclusive
                    )
            else:
                doomed = [
                    row
                    for row in col.id_to_row.values()
                    if (value := payloads[row].get(field)) is not None
                    and start_ms <= value < end_ms_exclusive
                ]
            for row in doomed:
                col.remove(row)
            if doomed:
                col.after_write()
            return len(doomed)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def retrieve(self, collection: str, ids: list[str]) -> list[dict]:
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return []
            id_to_row = col.id_to_row
            rows = [id_to_row[point_id] for point_id in ids if point_id in id_to_row]
            if not rows:
                return []
            return col.to_dicts(np.array(rows, dtype=np.int64))

    def search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int = 10,
        payload_filter: dict | None = None,
    ) -> list[dict]:
        """Exact (brute-force over the filter survivors) vector search.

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
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return []
            rows, scanned, index_name = col.select(payload_filter)
            matched = col.n if rows is None else len(rows)
            self.last_search_stats = {
                "rows_scanned": scanned,
                "rows_total": col.live_count,
                "index": index_name,
                "matched": matched,
                "rescored": 0,
            }
            if not matched:
                return []
            picked, scores = col.top(rows, query_vector, limit)
            self.last_search_stats["rescored"] = col.rescored
            return col.to_dicts(picked, scores)

    def scroll(
        self,
        collection: str,
        payload_filter: dict | None = None,
        limit: int = 10,
        order_by: str | None = None,
    ) -> list[dict]:
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return []
            if order_by is None:
                return col.to_dicts(self._first_rows(col, payload_filter, limit))
            rows = self._ordered_rows(col, payload_filter, order_by)
            return col.to_dicts(rows[:limit])

    def fetch_window_columnar(
        self,
        collection: str,
        payload_filter: dict | None = None,
    ) -> dict[str, Any] | None:
        """Fetch matching rows as columnar numpy arrays without copying payloads.

        Returns ``None`` if *collection* does not exist.  Otherwise returns a
        dict with keys ``x``, ``y``, ``z`` (float64), ``timestamp_ms`` (int64),
        ``vectors`` (float64 copy of shape ``(n, dim)``), ``ids`` (list), and
        ``payloads`` (list of stored payload dicts — callers must copy before
        exposing any metadata).
        """
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return None
            rows, _, _ = col.select(payload_filter)
            dim = col.vector_size
            if rows is None:
                count = col.n
                if count == 0:
                    return {
                        "x": np.empty(0, dtype=np.float64),
                        "y": np.empty(0, dtype=np.float64),
                        "z": np.empty(0, dtype=np.float64),
                        "timestamp_ms": np.empty(0, dtype=np.int64),
                        "vectors": np.empty((0, dim), dtype=np.float64),
                        "ids": [],
                        "payloads": [],
                    }
                sel: slice | np.ndarray = slice(0, count)
                row_list: list[int] | None = None
                ids = col.ids[:count]
                payloads = col.payloads[:count]
                vectors = col.exact[:count].copy()
            else:
                count = len(rows)
                if count == 0:
                    return {
                        "x": np.empty(0, dtype=np.float64),
                        "y": np.empty(0, dtype=np.float64),
                        "z": np.empty(0, dtype=np.float64),
                        "timestamp_ms": np.empty(0, dtype=np.int64),
                        "vectors": np.empty((0, dim), dtype=np.float64),
                        "ids": [],
                        "payloads": [],
                    }
                sel = rows
                row_list = rows.tolist()
                ids = [col.ids[r] for r in row_list]
                payloads = [col.payloads[r] for r in row_list]
                vectors = col.exact[rows].copy()

            def _float_col(key: str) -> np.ndarray:
                column = col.columns.get(key)
                if type(column) is _NumColumn and not column.n_other:
                    arr = column.vals[sel]
                    return arr.copy() if isinstance(sel, slice) else np.asarray(arr)
                indices = range(count) if row_list is None else row_list
                col_payloads = col.payloads
                return np.array(
                    [
                        math.nan if (v := col_payloads[r].get(key)) is None else float(v)
                        for r in indices
                    ],
                    dtype=np.float64,
                )

            ts_column = col.columns.get("timestamp_ms")
            if (
                type(ts_column) is _NumColumn
                and not ts_column.n_other
                and bool((ts_column.state[sel] == _VALID).all())
            ):
                timestamp_ms = ts_column.vals[sel].astype(np.int64, copy=True)
            else:
                indices = range(count) if row_list is None else row_list
                col_payloads = col.payloads
                timestamp_ms = np.array(
                    [
                        0 if (v := col_payloads[r].get("timestamp_ms")) is None else int(v)
                        for r in indices
                    ],
                    dtype=np.int64,
                )

            return {
                "x": _float_col("x"),
                "y": _float_col("y"),
                "z": _float_col("z"),
                "timestamp_ms": timestamp_ms,
                "vectors": vectors,
                "ids": ids,
                "payloads": payloads,
            }

    def latest_point_id(
        self,
        collection: str,
        payload_filter: dict | None = None,
        order_by: str = "timestamp_ms",
    ) -> Any | None:
        """Id of the LAST point of an ascending ordered scroll, or ``None``.

        Exactly ``scroll(collection, payload_filter, limit=<everything>,
        order_by=order_by)[-1]["id"]`` without materialising the scroll:
        the match with the greatest *order_by* value (a missing key sorts
        as 0), ties resolved to the most recently inserted row, since the
        ordered scroll is a stable sort over insertion order.
        """
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return None
            known = self._latest_in_group(col, payload_filter, order_by)
            if known is not None:
                return col.ids[known]
            rows, _, _ = col.select(payload_filter)
            if rows is None:
                rows = np.arange(col.n, dtype=np.int64)
            if not len(rows):
                return None
            column = col.columns.get(order_by)
            if type(column) is _NumColumn and bool((column.state[rows] == _VALID).all()):
                values = column.vals[rows]
                row = int(rows[values == values.max()].max())
            else:
                row = int(self._ordered_rows(col, payload_filter, order_by)[-1])
            return col.ids[row]

    @staticmethod
    def _latest_in_group(col: _Collection, payload_filter: Any, order_by: str) -> int | None:
        """Row answering :meth:`latest_point_id` for the predecessor-lookup
        shape ``{<string field>: <str>[, order_by: {"lt": <number>}]}`` from
        the remembered latest row of that group; ``None`` when the filter
        has another shape or the remembered row does not settle it."""
        if type(payload_filter) is not dict or not 1 <= len(payload_filter) <= 2:
            return None
        column = col.columns.get(order_by)
        if type(column) is not _NumColumn:
            return None
        key: str | None = None
        value = ""
        bound: Any = None
        for name, condition in payload_filter.items():
            if key is None and type(condition) is str and type(col.columns.get(name)) is _StrColumn:
                key, value = name, condition
            elif (
                bound is None
                and name == order_by
                and type(condition) is dict
                and len(condition) == 1
                and type(condition.get("lt")) in (int, float)
                and -_EXACT_INT < condition["lt"] < _EXACT_INT
            ):
                bound = condition["lt"]
            else:
                return None
        if key is None:
            return None
        found = col.latest_of(key, value, order_by, column)
        # With every row of the group below the bound, the bounded scroll
        # is the whole group's.
        if found is None or (bound is not None and not found[1] < bound):
            return None
        return found[0]

    @staticmethod
    def _first_rows(col: _Collection, payload_filter: dict | None, limit: int) -> np.ndarray:
        """First ``limit`` matches in insertion order (at least one, as the
        scan has always appended a match before checking the limit)."""
        want = max(limit, 1)
        try:
            return MemoryStore._first_rows_columnar(col, payload_filter, want)
        except Exception:
            # The columnar scan evaluates whole blocks, so it can trip over a
            # row past the last one needed.  The reference scan stops at the
            # limit, and raises only if it really reaches such a row.
            col.sync()
            found: list[int] = []
            payloads = col.payloads
            for row in np.flatnonzero(col.live[: col.n]).tolist():
                if payload_filter and not _matches(payloads[row], payload_filter):
                    continue
                found.append(row)
                if len(found) >= want:
                    break
            return np.array(found, dtype=np.int64)

    @staticmethod
    def _first_rows_columnar(
        col: _Collection, payload_filter: dict | None, want: int
    ) -> np.ndarray:
        if want * 4 >= col.n:
            rows, _, _ = col.select(payload_filter)
            if rows is None:
                rows = np.arange(col.n, dtype=np.int64)
            return np.sort(rows)[:want]
        # Small limits scan growing chunks so limit-1 probes stay cheap.
        found: list[np.ndarray] = []
        have = 0
        start, width = 0, max(_SCROLL_CHUNK, want)
        while start < col.n and have < want:
            stop = min(start + width, col.n)
            rows, _, _ = col.select(payload_filter, start, stop, use_index=False)
            if rows is None:
                rows = np.arange(start, stop, dtype=np.int64)
            found.append(rows)
            have += len(rows)
            start, width = stop, width * 4
        if not found:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(found)[:want]

    @staticmethod
    def _ordered_rows(col: _Collection, payload_filter: dict | None, order_by: str) -> np.ndarray:
        """Matching rows in stable ascending *order_by* order (missing -> 0)."""
        rows, _, _ = col.select(payload_filter)
        rows = np.arange(col.n, dtype=np.int64) if rows is None else np.sort(rows)
        column = col.columns.get(order_by)
        if type(column) is _NumColumn and bool((column.state[rows] == _VALID).all()):
            return np.asarray(rows[np.argsort(column.vals[rows], kind="stable")])
        payloads = col.payloads
        ordered = sorted(rows.tolist(), key=lambda row: payloads[row].get(order_by, 0))
        return np.array(ordered, dtype=np.int64)

    @property
    def total_points(self) -> int:
        with self._lock:
            return sum(c.live_count for c in self._collections.values())

    def collection_count(self, name: str) -> int:
        with self._lock:
            col = self._collections.get(name)
            return col.live_count if col else 0

    def payload_value_range(self, collection: str, field: str) -> tuple[Any, Any] | None:
        """Return ``(min, max)`` of a payload field across a collection.

        Points missing *field* are skipped; returns ``None`` when nothing
        carries the field (or the collection does not exist).  Cheap stats
        helper — no point copies are made.
        """
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return None
            col.sync()
            payloads = col.payloads
            column = col.columns.get(field)
            if type(column) is _NumColumn and not column.n_other:
                rows = np.flatnonzero((column.state[: col.n] == _VALID) & col.live[: col.n])
                if not len(rows):
                    return None
                values = column.vals[rows]
                # argmin/argmax return the first occurrence, like min()/max().
                first_min = int(rows[np.argmin(values)])
                first_max = int(rows[np.argmax(values)])
                return payloads[first_min][field], payloads[first_max][field]
            found = [
                v for row in col.id_to_row.values() if (v := payloads[row].get(field)) is not None
            ]
            if not found:
                return None
            return min(found), max(found)


# ------------------------------------------------------------------
# Filter matching (reference semantics; also the fallback for anything the
# typed columns cannot answer exactly)
# ------------------------------------------------------------------


def _matches(payload: dict, filters: dict) -> bool:
    """Check if a payload matches all filter conditions."""
    for key, condition in filters.items():
        value = payload.get(key)
        if isinstance(condition, dict):
            if "any" in condition and value not in condition["any"]:
                return False
            # ``not (value >= bound)`` rejects NaN, which compares false to every bound.
            if "gte" in condition and (value is None or not (value >= condition["gte"])):
                return False
            if "lte" in condition and (value is None or not (value <= condition["lte"])):
                return False
            if "lt" in condition and (value is None or not (value < condition["lt"])):
                return False
            if "gt" in condition and (value is None or not (value > condition["gt"])):
                return False
        else:
            if value != condition:
                return False
    return True
