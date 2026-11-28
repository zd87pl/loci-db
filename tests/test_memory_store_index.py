"""Differential tests: MemoryStore's columnar index vs the brute-force reference.

The reference below is the pre-index algorithm (filter every point with
``_matches`` in dict order, score the survivors in one matrix).  Random
interleavings of writes, deletes and filtered reads must give identical ids,
scores and order on both paths, including the awkward payloads the
vectorised path has to get exactly right: missing keys, explicit ``None``,
NaN, bools, mixed numeric/string fields and integers beyond 2**53.
"""

from __future__ import annotations

import contextlib
import copy
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from loci.backends import memory as memory_mod
from loci.backends.memory import MemoryStore, _matches, _score_matrix

DIM = 4
COLL = "c"


class _Reference:
    """The original dict-scan semantics, kept here as the oracle."""

    def __init__(self, distance: str) -> None:
        self.distance = distance
        self.points: dict[str, tuple[list[float], dict]] = {}

    def upsert(self, pid: str, vector: list[float], payload: dict) -> None:
        self.points[pid] = (list(vector), copy.deepcopy(payload))

    def set_payload(self, pid: str, payload: dict) -> None:
        if pid in self.points:
            self.points[pid][1].update(copy.deepcopy(payload))

    def delete(self, pid: str) -> int:
        return 1 if self.points.pop(pid, None) is not None else 0

    def delete_range(self, start: int, end: int, field: str) -> int:
        doomed = [
            pid
            for pid, (_, pl) in self.points.items()
            if (v := pl.get(field)) is not None and start <= v < end
        ]
        for pid in doomed:
            del self.points[pid]
        return len(doomed)

    def search(self, q: list[float], limit: int, flt: dict | None) -> list[tuple[str, float]]:
        cands = [(pid, v) for pid, (v, pl) in self.points.items() if not flt or _matches(pl, flt)]
        if not cands:
            return []
        scores = _score_matrix(self.distance, q, np.array([v for _, v in cands], dtype=np.float64))
        k = min(limit, len(cands))
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]
        return [(cands[i][0], float(scores[i])) for i in top]

    def scroll(self, flt: dict | None, limit: int, order_by: str | None) -> list[str]:
        if order_by is None:
            out = []
            for pid, (_, pl) in self.points.items():
                if flt and not _matches(pl, flt):
                    continue
                out.append(pid)
                if len(out) >= limit:
                    break
            return out
        cands = [(pid, pl) for pid, (_, pl) in self.points.items() if not flt or _matches(pl, flt)]
        cands.sort(key=lambda c: c[1].get(order_by, 0))
        return [pid for pid, _ in cands[:limit]]


# -- strategies -------------------------------------------------------------

_IDS = [f"p{i}" for i in range(24)]
_FIELDS = ["t", "h", "s", "mix", "flag"]

_num = st.one_of(
    st.integers(-5, 5),
    st.floats(-5, 5, allow_nan=False, width=32),
    st.just(float("nan")),
    st.just(2**60 + 1),  # does not fit float64 exactly
)
_value = st.one_of(_num, st.booleans(), st.none(), st.sampled_from(["a", "b", "1"]))


@st.composite
def _payload(draw: st.DrawFn) -> dict:
    out: dict = {}
    for f in _FIELDS:
        if draw(st.booleans()):
            if f == "s":
                out[f] = draw(st.one_of(st.sampled_from(["a", "b", "c"]), st.none()))
            elif f == "mix":
                out[f] = draw(_value)
            elif f == "flag":
                out[f] = draw(st.booleans())
            else:
                out[f] = draw(st.one_of(st.integers(-5, 5), st.floats(-5, 5, width=32)))
    return out


_vector = st.lists(st.floats(-3, 3, allow_nan=False, width=32), min_size=DIM, max_size=DIM)


@st.composite
def _condition(draw: st.DrawFn):  # noqa: ANN202
    kind = draw(st.sampled_from(["eq", "any", "range", "unknown"]))
    if kind == "eq":
        return draw(_value)
    if kind == "any":
        return {"any": draw(st.lists(_value, max_size=4))}
    if kind == "unknown":
        return {"near": 1}  # unrecognised operators are ignored by _matches
    ops = draw(st.lists(st.sampled_from(["gte", "lte", "lt", "gt"]), min_size=1, unique=True))
    return {op: draw(st.one_of(st.integers(-5, 5), st.floats(-5, 5, width=32))) for op in ops}


_filter = st.one_of(
    st.none(),
    st.dictionaries(st.sampled_from(_FIELDS + ["absent"]), _condition(), max_size=3),
)

_op = st.one_of(
    st.tuples(st.just("upsert"), st.sampled_from(_IDS), _vector, _payload()),
    st.tuples(st.just("set"), st.sampled_from(_IDS), _payload()),
    st.tuples(st.just("delete"), st.lists(st.sampled_from(_IDS), max_size=3)),
    st.tuples(st.just("range"), st.integers(-5, 5), st.integers(-5, 6)),
    st.tuples(st.just("search"), _vector, st.integers(1, 30), _filter),
    st.tuples(st.just("scroll"), _filter, st.integers(0, 30), st.sampled_from([None, "t", "h"])),
)


def _same_scores(a: list[tuple[str, float]], b: list[tuple[str, float]]) -> bool:
    if [pid for pid, _ in a] != [pid for pid, _ in b]:
        return False
    return all(
        x == y or (math.isnan(x) and math.isnan(y)) for (_, x), (_, y) in zip(a, b, strict=True)
    )


@pytest.mark.parametrize("distance", ["cosine", "dot", "euclidean"])
@settings(
    max_examples=400,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(ops=st.lists(_op, min_size=1, max_size=60))
def test_index_matches_reference(distance: str, ops: list, monkeypatch_compaction) -> None:
    store = MemoryStore()
    store.create_collection(COLL, DIM, distance)
    ref = _Reference(distance)

    for op in ops:
        kind = op[0]
        if kind == "upsert":
            _, pid, vec, pl = op
            store.upsert(COLL, [{"id": pid, "vector": vec, "payload": pl}])
            ref.upsert(pid, vec, pl)
        elif kind == "set":
            _, pid, pl = op
            store.set_payload(COLL, pid, pl)
            ref.set_payload(pid, pl)
        elif kind == "delete":
            assert store.delete_points(COLL, op[1]) == sum(ref.delete(p) for p in op[1])
        elif kind == "range":
            _, lo, hi = op
            try:
                expected: int | type = ref.delete_range(lo, hi, "t")
            except TypeError:
                expected = TypeError
            if expected is TypeError:
                with pytest.raises(TypeError):
                    store.delete_points_in_time_range(COLL, lo, hi, field="t")
            else:
                assert store.delete_points_in_time_range(COLL, lo, hi, field="t") == expected
        elif kind == "search":
            _, q, limit, flt = op
            try:
                expected_hits = ref.search(q, limit, flt)
            except TypeError:
                with pytest.raises(TypeError):
                    store.search(COLL, q, limit=limit, payload_filter=flt)
                continue
            got = [(h["id"], h["score"]) for h in store.search(COLL, q, limit, flt)]
            assert _same_scores(got, expected_hits), (flt, got, expected_hits)
        else:
            _, flt, limit, order_by = op
            try:
                expected_ids = ref.scroll(flt, limit, order_by)
            except TypeError:
                # The reference may stop scanning once `limit` rows match, so
                # whether an ill-typed comparison is ever reached depends on
                # row order; the index evaluates the whole filter, so either
                # raising or returning is acceptable here.
                with contextlib.suppress(TypeError):
                    store.scroll(COLL, flt, limit=limit, order_by=order_by)
                continue
            got_ids = [p["id"] for p in store.scroll(COLL, flt, limit=limit, order_by=order_by)]
            assert got_ids == expected_ids

    assert store.collection_count(COLL) == len(ref.points)


@pytest.fixture
def monkeypatch_compaction():
    """Compact after very few deletes so the compaction path is exercised."""
    original = memory_mod._ColumnIndex._COMPACT_MIN_DEAD
    memory_mod._ColumnIndex._COMPACT_MIN_DEAD = 2
    yield
    memory_mod._ColumnIndex._COMPACT_MIN_DEAD = original


def test_hilbert_any_filter_at_scale() -> None:
    """A realistic LOCI query (MatchAny over many bucket ids + ranges) at N=5k."""
    rng = np.random.default_rng(0)
    store = MemoryStore()
    store.create_collection(COLL, 8, "cosine")
    ref = _Reference("cosine")
    for i in range(5000):
        vec = rng.normal(size=8).tolist()
        pl = {
            "hilbert_r4": int(rng.integers(0, 4096)),
            "x": float(rng.random()),
            "timestamp_ms": 1_700_000_000_000 + i * 50,
            "scene_id": f"object_{i % 10}",
        }
        store.upsert(COLL, [{"id": f"p{i}", "vector": vec, "payload": pl}])
        ref.upsert(f"p{i}", vec, pl)
    flt = {
        "hilbert_r4": {"any": list(range(0, 4096, 3))},
        "x": {"gte": 0.2, "lte": 0.8},
        "timestamp_ms": {"gte": 1_700_000_050_000, "lte": 1_700_000_200_000},
        "scene_id": "object_3",
    }
    q = rng.normal(size=8).tolist()
    got = [(h["id"], h["score"]) for h in store.search(COLL, q, 25, flt)]
    assert got and _same_scores(got, ref.search(q, 25, flt))


def test_returned_points_are_copies() -> None:
    store = MemoryStore()
    store.create_collection(COLL, 2)
    store.upsert(COLL, [{"id": "a", "vector": [1.0, 0.0], "payload": {"k": [1]}}])
    hit = store.search(COLL, [1.0, 0.0], payload_filter={"k": {"near": 0}})[0]
    hit["payload"]["k"].append(2)
    hit["vector"][0] = 9.0
    again = store.search(COLL, [1.0, 0.0])[0]
    assert again["payload"] == {"k": [1]} and again["vector"] == [1.0, 0.0]
