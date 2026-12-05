"""Model-based correctness oracle for ``MemoryStore``.

A deliberately naive reference store (a dict of points per collection, a
plain-Python filter matcher, brute-force scoring) is driven through the same
random sequence of writes as the real store, and every read is compared.
Only the public surface is used and only observable behaviour is pinned, so
the tests hold for any internal representation (dict of points, columnar
arrays, float32 matrices, tombstones and compaction, ...).

Scores may be computed in float32, so search results are compared with a
tolerant definition of "exact top-k":

* every returned score equals the reference score for that id within ``TOL``;
* returned scores are non-increasing within ``TOL``;
* the result length is ``min(limit, matches)``;
* no match that was left out scores more than ``TOL`` above the lowest
  returned score (equal-score ties may come back in any order).

Vectors are compared within 1e-6 relative (a float32 round trip); payloads,
ids, counts and scroll order are compared exactly.

Deliberately NOT pinned (see the report that came with this module): a
``limit`` of zero or less, a bare ``None`` as a scalar filter value, range
filters or ``order_by`` over values of mixed or ``None`` type, whether a
multi-point ``upsert`` that fails on a bad dimension applies the points
before the bad one, the return value of ``upsert``, ``retrieve`` with one id
listed twice, ``payload_value_range`` over non-numeric fields, whether
``create_collection`` on an existing name with a *different* shape is ignored
or rejected (either way the collection must be left untouched), and the
container type of returned vectors (any float sequence; the clients turn it
into the ``list[float]`` that ``WorldState`` promises).
"""

from __future__ import annotations

import contextlib
import copy
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from loci.backends.memory import MemoryStore

TOL = 1e-4
DISTANCES = ["cosine", "dot", "euclidean"]


# ---------------------------------------------------------------------------
# Reference implementation (independent of loci.backends.memory)
# ---------------------------------------------------------------------------


def ref_matches(payload: dict[str, Any], payload_filter: dict[str, Any] | None) -> bool:
    """Filter grammar: per key a scalar (equality) or a dict of ``any`` /
    ``gte`` / ``lte`` / ``gt`` / ``lt``; everything is ANDed.  A missing key
    reads as ``None``; ``None`` fails every bound and is a member of an
    ``any`` list only when the list contains ``None``."""
    if not payload_filter:
        return True
    for key, condition in payload_filter.items():
        value = payload.get(key)
        if not isinstance(condition, dict):
            if value != condition:
                return False
            continue
        if "any" in condition and not any(value == option for option in condition["any"]):
            return False
        for op in ("gte", "lte", "gt", "lt"):
            if op not in condition:
                continue
            bound = condition[op]
            if value is None:
                return False
            ok = {
                "gte": value >= bound,
                "lte": value <= bound,
                "gt": value > bound,
                "lt": value < bound,
            }[op]
            if not ok:
                return False
    return True


def ref_score(distance: str, query: list[float], vector: list[float]) -> float:
    """Higher is better for every metric (euclidean distance is negated)."""
    if distance == "euclidean":
        return -math.sqrt(sum((a - b) ** 2 for a, b in zip(query, vector, strict=True)))
    dot = sum(a * b for a, b in zip(query, vector, strict=True))
    if distance == "dot":
        return dot
    q_norm = math.sqrt(sum(a * a for a in query))
    v_norm = math.sqrt(sum(b * b for b in vector))
    if q_norm == 0.0:
        return 0.0
    return dot / (q_norm * (v_norm if v_norm else 1.0))


class RefCollection:
    def __init__(self, vector_size: int, distance: str) -> None:
        self.vector_size = vector_size
        self.distance = distance
        # Insertion-ordered; overwriting a key keeps its position.
        self.points: dict[str, tuple[list[float], dict[str, Any]]] = {}

    def upsert(self, points: list[dict]) -> None:
        for point in points:
            self.points[point["id"]] = (list(point["vector"]), copy.deepcopy(point["payload"]))

    def set_payload(self, point_id: str, payload: dict) -> None:
        if point_id in self.points:
            self.points[point_id][1].update(copy.deepcopy(payload))

    def delete(self, ids: list[str]) -> int:
        removed = 0
        for point_id in ids:
            if point_id in self.points:
                del self.points[point_id]
                removed += 1
        return removed

    def delete_range(self, start: float, end_exclusive: float, field: str) -> int:
        doomed = [
            point_id
            for point_id, (_, payload) in self.points.items()
            if payload.get(field) is not None and start <= payload[field] < end_exclusive
        ]
        return self.delete(doomed)

    def matching(self, payload_filter: dict | None) -> list[str]:
        return [
            point_id
            for point_id, (_, payload) in self.points.items()
            if ref_matches(payload, payload_filter)
        ]

    def scroll(self, payload_filter: dict | None, limit: int, order_by: str | None) -> list[str]:
        ids = self.matching(payload_filter)
        if order_by is not None:
            # Stable ascending sort; a missing key sorts as 0.
            ids.sort(key=lambda point_id: self.points[point_id][1].get(order_by, 0))
        return ids[:limit]

    def value_range(self, field: str) -> tuple[Any, Any] | None:
        values = [
            payload[field] for _, payload in self.points.values() if payload.get(field) is not None
        ]
        return (min(values), max(values)) if values else None


def approx_vector(expected: list[float]) -> Any:
    return pytest.approx([float(v) for v in expected], rel=1e-6, abs=1e-9)


def assert_same_ids(actual: list[str], expected: list[str]) -> None:
    """Exact sequence equality with a cheap failure message (pytest's own
    diff of two lists of several thousand ids takes minutes to render)."""
    if actual == expected:
        return
    first = next(
        (i for i, (a, b) in enumerate(zip(actual, expected, strict=False)) if a != b),
        min(len(actual), len(expected)),
    )
    pytest.fail(
        f"id sequences differ at index {first}: got {actual[first : first + 3]} "
        f"(len {len(actual)}), expected {expected[first : first + 3]} (len {len(expected)})"
    )


def assert_non_increasing(scores: list[float]) -> None:
    """Best first, allowing float32-sized wobble between neighbours."""
    assert all(a >= b - TOL for a, b in zip(scores, scores[1:], strict=False)), scores


def typed(value: Any) -> Any:
    """*value* with every leaf tagged by its exact type, so that ``5`` and
    ``5.0`` (or ``True`` and ``1``) no longer compare equal."""
    if isinstance(value, dict):
        return {key: typed(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [typed(item) for item in value]
    return (type(value).__name__, value)


def assert_point(hit: dict, ref: RefCollection) -> None:
    vector, payload = ref.points[hit["id"]]
    assert hit["payload"] == payload
    if typed(hit["payload"]) != typed(payload):  # ints stay ints, bools stay bools
        pytest.fail(f"payload value types changed: {hit['payload']!r} != {payload!r}")
    assert list(hit["vector"]) == approx_vector(vector)


def assert_search(
    hits: list[dict],
    ref: RefCollection,
    query: list[float],
    limit: int,
    payload_filter: dict | None,
    scores: dict[str, float] | None = None,
) -> None:
    matching = ref.matching(payload_filter)
    if scores is None:
        scores = {
            point_id: ref_score(ref.distance, query, ref.points[point_id][0])
            for point_id in matching
        }
    ids = [hit["id"] for hit in hits]
    assert len(set(ids)) == len(ids)
    expected_len = min(limit, len(matching))
    assert len(hits) == expected_len
    wanted = set(matching)
    for hit in hits:
        if hit["id"] not in wanted:
            pytest.fail(f"search returned {hit['id']!r}, which does not match {payload_filter!r}")
        assert hit["score"] == pytest.approx(scores[hit["id"]], abs=TOL)
        assert isinstance(hit["score"], float)  # not a float32 scalar
        assert_point(hit, ref)
    assert_non_increasing([hit["score"] for hit in hits])
    if hits:
        floor = min(scores[point_id] for point_id in ids)
        returned_ids = set(ids)
        better = [p for p in matching if p not in returned_ids and scores[p] > floor + TOL]
        assert not better[:5], f"left out although they outscore the worst hit ({floor})"


def assert_scroll(
    hits: list[dict],
    ref: RefCollection,
    payload_filter: dict | None,
    limit: int,
    order_by: str | None,
) -> None:
    assert_same_ids([hit["id"] for hit in hits], ref.scroll(payload_filter, limit, order_by))
    for hit in hits:
        assert_point(hit, ref)


def assert_same_contents(store: MemoryStore, name: str, ref: RefCollection) -> None:
    """Counts, full insertion-ordered dump and by-id reads all agree."""
    assert store.collection_count(name) == len(ref.points)
    dump = store.scroll(name, None, limit=len(ref.points) + 1)
    assert_same_ids([hit["id"] for hit in dump], list(ref.points))
    for hit in dump:
        assert_point(hit, ref)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
# Numbers that hit each other exactly, including int-valued floats.
_NUMBERS = st.one_of(
    st.sampled_from(_GRID),
    st.integers(0, 3),
    st.integers(0, 3).map(float),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
# Realistic epoch milliseconds: far beyond what float32 or int32 can hold, so a
# store that narrows its timestamp column cannot tell neighbours apart.
EPOCH_MS = 1_700_000_000_000
_TIMES = st.one_of(
    st.integers(0, 40),
    st.integers(0, 8).map(lambda i: float(5 * i)),
    st.integers(0, 80).map(lambda i: i / 2),  # non-integral: 19.5 is not 19
    st.integers(0, 3).map(lambda i: EPOCH_MS + i),
)
_SMALL_INTS = st.one_of(st.integers(-2, 4), st.integers(-2, 4).map(float))
_STRINGS = st.sampled_from(["", "a", "b", "kitchen"])
_SCALES = st.sampled_from(["patch", "frame", "sequence"])

# Typed payload fields: a field is either missing, None, or of its own type,
# so range comparisons never mix strings and numbers.
_NUMERIC_FIELDS: dict[str, st.SearchStrategy] = {
    "x": _NUMBERS,
    "y": _NUMBERS,
    "z": _NUMBERS,
    "confidence": _NUMBERS,
    "timestamp_ms": _TIMES,
    "hilbert_r4": st.integers(0, 6),
    "n": _SMALL_INTS,
}
_STRING_FIELDS: dict[str, st.SearchStrategy] = {
    "scene_id": _STRINGS,
    "scale_level": _SCALES,
    "tag": _STRINGS,
}
_OPAQUE_FIELDS: dict[str, st.SearchStrategy] = {
    "metadata": st.dictionaries(
        st.sampled_from(["k", "nested"]),
        st.one_of(st.integers(0, 3), st.lists(st.integers(0, 3), max_size=2), st.none()),
        max_size=2,
    ),
    "prev_state_id": st.one_of(st.none(), st.sampled_from(["p0", "p1"])),
    "flag": st.booleans(),
}
# Keys that no point ever carries.
_GHOST_NUMERIC = "ghost_number"
_GHOST_STRING = "ghost_label"


def _maybe_none(strategy: st.SearchStrategy) -> st.SearchStrategy:
    return st.one_of(strategy, strategy, strategy, st.none())


@st.composite
def payloads(draw, keep: float = 0.75) -> dict[str, Any]:
    """A data-point-like payload with missing keys, None values and extras."""
    payload: dict[str, Any] = {}
    threshold = int(keep * 100)
    for name, values in {**_NUMERIC_FIELDS, **_STRING_FIELDS}.items():
        if draw(st.integers(0, 99)) < threshold:
            payload[name] = draw(_maybe_none(values))
    for name, values in _OPAQUE_FIELDS.items():
        if draw(st.integers(0, 99)) < 30:
            payload[name] = draw(values)
    return payload


@st.composite
def _numeric_condition(draw, values: st.SearchStrategy) -> Any:
    kind = draw(st.sampled_from(["range", "range", "any", "scalar", "mixed", "empty"]))
    if kind == "scalar":
        return draw(values)
    if kind == "empty":
        return {}
    condition: dict[str, Any] = {}
    if kind in ("any", "mixed"):
        condition["any"] = draw(st.lists(_maybe_none(values), max_size=4))
    if kind in ("range", "mixed"):
        ops = draw(st.sets(st.sampled_from(["gte", "lte", "gt", "lt"]), min_size=1, max_size=3))
        for op in sorted(ops):
            condition[op] = draw(values)
    return condition


@st.composite
def _string_condition(draw, values: st.SearchStrategy) -> Any:
    if draw(st.booleans()):
        return draw(values)
    return {"any": draw(st.lists(_maybe_none(values), max_size=3))}


@st.composite
def filters(draw) -> dict[str, Any] | None:
    """A random conjunction from the filter grammar (or no filter)."""
    if draw(st.integers(0, 7)) == 0:
        return draw(st.sampled_from([None, {}]))
    payload_filter: dict[str, Any] = {}
    numeric = {**_NUMERIC_FIELDS, _GHOST_NUMERIC: _SMALL_INTS}
    strings = {**_STRING_FIELDS, _GHOST_STRING: _STRINGS}
    keys = draw(
        st.lists(st.sampled_from([*numeric, *strings]), min_size=1, max_size=3, unique=True)
    )
    for key in keys:
        if key in numeric:
            payload_filter[key] = draw(_numeric_condition(numeric[key]))
        else:
            payload_filter[key] = draw(_string_condition(strings[key]))
    return payload_filter


# Components are exactly zero or at least 1e-3 in magnitude, so float32
# scoring stays far inside the tolerance; zero vectors are common.
_component = st.one_of(
    st.integers(-4, 4).map(lambda i: i / 2),
    st.integers(-1000, 1000).map(lambda i: i / 1000),
    st.just(0.0),
)
_vector4 = st.lists(_component, min_size=4, max_size=4)
_point_ids = st.sampled_from([f"p{i}" for i in range(12)])


# ---------------------------------------------------------------------------
# B.  Stateful model-based test
# ---------------------------------------------------------------------------

_COLLECTIONS = {"cos2": (2, "cosine"), "dot3": (3, "dot"), "euc4": (4, "euclidean")}
_names = st.sampled_from(sorted(_COLLECTIONS))


class StoreMachine(RuleBasedStateMachine):
    """Three collections with different sizes and metrics, mutated at random."""

    def __init__(self) -> None:
        super().__init__()
        self.store = MemoryStore()
        self.refs: dict[str, RefCollection] = {}

    @initialize()
    def create(self) -> None:
        for name, (size, distance) in _COLLECTIONS.items():
            self.store.create_collection(name, size, distance)
            self.store.create_payload_index(name, "timestamp_ms")
            self.refs[name] = RefCollection(size, distance)

    # -- writes -----------------------------------------------------------

    @rule(
        name=_names,
        batch=st.lists(st.tuples(_point_ids, _vector4, payloads()), min_size=1, max_size=5),
    )
    def upsert(self, name, batch):
        size = _COLLECTIONS[name][0]
        points = [
            {"id": point_id, "vector": vector[:size], "payload": payload}
            for point_id, vector, payload in batch
        ]
        pristine = copy.deepcopy(points)
        self.store.upsert(name, points)
        self.refs[name].upsert(pristine)
        # Copy-on-write: scribbling over the inputs must not reach the store.
        for point in points:
            point["vector"][0] = 99.0
            point["payload"]["x"] = "scribble"
            point["payload"].setdefault("metadata", {})["k"] = "scribble"

    @rule(name=_names, point_id=_point_ids, patch=payloads(keep=0.25))
    def set_payload(self, name, point_id, patch):
        pristine = copy.deepcopy(patch)
        self.store.set_payload(name, point_id, patch)
        ref = self.refs[name]
        ref.set_payload(point_id, pristine)
        patch["scene_id"] = "scribble"
        patch.setdefault("metadata", {})["k"] = "scribble"
        # Every changed (or newly added) filterable key is visible to filters
        # straight away, whatever the point carried when it was first written.
        for key, value in pristine.items():
            if key in _OPAQUE_FIELDS:
                continue
            conditions: list[Any] = [{"any": [value]}]
            if value is not None:
                conditions.append(value)
                if key in _NUMERIC_FIELDS:
                    conditions += [{"gte": value, "lte": value}, {"gt": value}, {"lt": value}]
            for condition in conditions:
                payload_filter = {key: condition}
                hits = self.store.scroll(name, payload_filter, limit=20)
                assert_scroll(hits, ref, payload_filter, 20, None)
                query = [1.0, 0.5, -0.5, 0.25][: ref.vector_size]
                hits = self.store.search(name, query, limit=20, payload_filter=payload_filter)
                assert_search(hits, ref, query, 20, payload_filter)

    @rule(name=_names, ids=st.lists(_point_ids, max_size=6))
    def delete_points(self, name, ids):
        assert self.store.delete_points(name, list(ids)) == self.refs[name].delete(ids)

    @rule(
        name=_names,
        start=st.one_of(
            st.integers(-1, 30),
            st.integers(0, 60).map(lambda i: i / 2),
            st.integers(-1, 3).map(lambda i: EPOCH_MS + i),
        ),
        span=st.one_of(st.integers(0, 25), st.sampled_from([0.5, 1.5])),
        field=st.sampled_from(["timestamp_ms", "n", _GHOST_NUMERIC]),
    )
    def delete_time_range(self, name, start, span, field):
        end = start + span
        if field == "timestamp_ms":
            removed = self.store.delete_points_in_time_range(name, start, end)
        else:
            removed = self.store.delete_points_in_time_range(name, start, end, field=field)
        assert removed == self.refs[name].delete_range(start, end, field)

    # -- reads ------------------------------------------------------------

    @rule(name=_names, query=_vector4, limit=st.integers(1, 9), payload_filter=filters())
    def search(self, name, query, limit, payload_filter):
        ref = self.refs[name]
        query = query[: ref.vector_size]
        hits = self.store.search(name, list(query), limit=limit, payload_filter=payload_filter)
        assert_search(hits, ref, query, limit, payload_filter)
        for hit in hits:  # copy-on-read
            hit["vector"][0] = 77.0
            hit["payload"]["x"] = "scribble"
            hit["payload"].setdefault("metadata", {})["k"] = "scribble"

    @rule(
        name=_names,
        payload_filter=filters(),
        limit=st.integers(1, 14),
        order_by=st.sampled_from([None, None, "timestamp_ms", "n", "hilbert_r4", _GHOST_NUMERIC]),
    )
    def scroll(self, name, payload_filter, limit, order_by):
        ref = self.refs[name]
        if order_by is not None and any(
            order_by in ref.points[p][1] and ref.points[p][1][order_by] is None
            for p in ref.matching(payload_filter)
        ):
            # Ordering over explicit None values is unspecified.
            order_by = None
        hits = self.store.scroll(name, payload_filter, limit=limit, order_by=order_by)
        assert_scroll(hits, ref, payload_filter, limit, order_by)
        for hit in hits:  # copy-on-read
            hit["vector"][0] = 77.0
            hit["payload"]["scene_id"] = "scribble"
            hit["payload"].setdefault("metadata", {})["k"] = "scribble"

    @rule(name=_names, ids=st.lists(_point_ids, max_size=6, unique=True))
    def retrieve(self, name, ids):
        ref = self.refs[name]
        hits = self.store.retrieve(name, list(ids))
        # One result per requested id that exists, in request order.
        assert [hit["id"] for hit in hits] == [p for p in ids if p in ref.points]
        for hit in hits:
            assert_point(hit, ref)
        for hit in hits:
            hit["vector"][0] = 77.0
            hit["payload"]["tag"] = "scribble"

    @rule(
        name=_names,
        field=st.sampled_from([*_NUMERIC_FIELDS, _GHOST_NUMERIC]),
    )
    def value_range(self, name, field):
        got = self.store.payload_value_range(name, field)
        assert got == self.refs[name].value_range(field)
        assert typed(got) == typed(self.refs[name].value_range(field))

    @invariant()
    def contents_agree(self):
        if not self.refs:
            return
        for name, ref in self.refs.items():
            assert_same_contents(self.store, name, ref)
        assert self.store.total_points == sum(len(ref.points) for ref in self.refs.values())


StoreMachine.TestCase.settings = settings(
    max_examples=300, stateful_step_count=30, deadline=None, print_blob=True
)
TestStoreMachine = StoreMachine.TestCase


@pytest.mark.parametrize("distance", DISTANCES)
@settings(max_examples=100, deadline=None, print_blob=True)
@given(data=st.data())
def test_search_and_scroll_match_reference_on_random_collections(distance, data):
    """A one-shot variant with more points and many reads per collection."""
    size = data.draw(st.integers(1, 4))
    batch = data.draw(st.lists(st.tuples(_vector4, payloads()), min_size=1, max_size=25))
    points = [
        {"id": f"q{i}", "vector": vector[:size], "payload": payload}
        for i, (vector, payload) in enumerate(batch)
    ]
    store = MemoryStore()
    store.create_collection("c", size, distance)
    ref = RefCollection(size, distance)
    store.upsert("c", copy.deepcopy(points))
    ref.upsert(points)
    for _ in range(4):
        payload_filter = data.draw(filters())
        query = data.draw(_vector4)[:size]
        limit = data.draw(st.integers(1, len(points) + 2))
        assert_search(
            store.search("c", query, limit=limit, payload_filter=payload_filter),
            ref,
            query,
            limit,
            payload_filter,
        )
        assert_scroll(
            store.scroll("c", payload_filter, limit=limit), ref, payload_filter, limit, None
        )
    assert_same_contents(store, "c", ref)


# ---------------------------------------------------------------------------
# B.  Deterministic edge cases
# ---------------------------------------------------------------------------


def _store_with(points: list[dict], size: int = 2, distance: str = "cosine") -> MemoryStore:
    store = MemoryStore()
    store.create_collection("c", size, distance)
    store.upsert("c", points)
    return store


_FILTER_POINTS = [
    {"id": "a", "vector": [1.0, 0.0], "payload": {"x": 0.25, "t": 10, "s": "kitchen", "h": 3}},
    {"id": "b", "vector": [0.9, 0.1], "payload": {"x": 0.5, "t": 20, "s": "hall", "h": 4}},
    {"id": "c", "vector": [0.8, 0.2], "payload": {"x": 0.75, "t": 30, "s": "", "h": 3.0}},
    {"id": "d", "vector": [0.7, 0.3], "payload": {"x": None, "t": 40, "s": None, "h": 5}},
    {"id": "e", "vector": [0.6, 0.4], "payload": {"t": 50.0}},
    {"id": "f", "vector": [0.5, 0.5], "payload": {"x": 1, "t": 20, "s": "kitchen", "h": 0}},
]


@pytest.mark.parametrize(
    ("payload_filter", "expected"),
    [
        (None, "abcdef"),
        ({}, "abcdef"),
        ({"x": {}}, "abcdef"),
        # an empty condition constrains nothing, and does not switch the rest off
        ({"x": {}, "s": "kitchen"}, "af"),
        ({"s": "kitchen", "x": {}}, "af"),
        ({"ghost": {}, "t": {"gte": 30}}, "cde"),
        # scalars
        ({"s": "kitchen"}, "af"),
        ({"s": ""}, "c"),
        ({"t": 20}, "bf"),
        ({"t": 50}, "e"),  # 50 == 50.0
        ({"h": 3}, "ac"),  # 3 == 3.0
        ({"x": 1.0}, "f"),
        ({"s": "nowhere"}, ""),
        ({"ghost": "anything"}, ""),
        # inclusive and exclusive bounds; None and missing fail every bound
        ({"x": {"gte": 0.25}}, "abcf"),
        ({"x": {"gt": 0.25}}, "bcf"),
        ({"x": {"lte": 0.75}}, "abc"),
        ({"x": {"lt": 0.75}}, "ab"),
        ({"x": {"gte": 0.25, "lte": 0.25}}, "a"),
        ({"x": {"gte": 0.5, "lte": 0.75}}, "bc"),
        ({"x": {"gt": 0.25, "lt": 0.75}}, "b"),
        ({"x": {"gte": 0.75, "lte": 0.25}}, ""),  # inverted range
        ({"x": {"gt": 0.5, "lte": 0.5}}, ""),
        ({"x": {"gte": 0.0}}, "abcf"),
        ({"x": {"lte": 100}}, "abcf"),
        ({"t": {"lt": 20}}, "a"),
        ({"t": {"gte": 20, "lt": 50}}, "bcdf"),
        ({"t": {"gte": 50}}, "e"),
        ({"ghost": {"gte": 0}}, ""),
        ({"ghost": {"lt": 10**9}}, ""),
        # any-of; None is a member only when listed
        ({"s": {"any": ["kitchen", "hall"]}}, "abf"),
        ({"s": {"any": ["nowhere"]}}, ""),
        ({"s": {"any": []}}, ""),
        ({"s": {"any": [None]}}, "de"),
        ({"s": {"any": [None, ""]}}, "cde"),
        ({"h": {"any": [3, 5]}}, "acd"),
        ({"h": {"any": [3.0, 4.0]}}, "abc"),
        ({"x": {"any": [None]}}, "de"),
        ({"ghost": {"any": [1, 2]}}, ""),
        ({"ghost": {"any": [None]}}, "abcdef"),
        # any and bounds on one key are ANDed
        ({"h": {"any": [3, 4, 5], "gte": 4}}, "bd"),
        ({"h": {"any": [0, 3], "gt": 0, "lte": 3}}, "ac"),
        ({"t": {"any": [10, 20, 30], "gt": 10, "lt": 30}}, "bf"),
        # several keys are ANDed
        ({"s": "kitchen", "x": {"gte": 0.5}}, "f"),
        ({"s": {"any": ["kitchen", "hall", ""]}, "t": {"gte": 20, "lte": 30}}, "bcf"),
        ({"x": {"gte": 0.0, "lte": 1.0}, "h": {"any": [3]}, "t": {"lt": 30}}, "a"),
        ({"s": "kitchen", "ghost": {"gte": 0}}, ""),
    ],
    ids=repr,
)
def test_filter_grammar(payload_filter, expected):
    store = _store_with(copy.deepcopy(_FILTER_POINTS))
    hits = store.search("c", [1.0, 0.0], limit=10, payload_filter=payload_filter)
    assert sorted(hit["id"] for hit in hits) == sorted(expected)
    # The vectors fan away from the query in id order: best match first.
    assert [hit["id"] for hit in hits] == sorted(expected)
    assert [hit["id"] for hit in store.scroll("c", payload_filter, limit=10)] == sorted(expected)
    top = store.search("c", [1.0, 0.0], limit=1, payload_filter=payload_filter)
    assert [hit["id"] for hit in top] == sorted(expected)[:1]
    # The hand-written table and the reference matcher agree.
    for point in _FILTER_POINTS:
        assert ref_matches(point["payload"], payload_filter) == (point["id"] in expected)


@pytest.mark.parametrize("distance", DISTANCES)
def test_scores_follow_the_higher_is_better_convention(distance):
    points = [
        {"id": "same", "vector": [3.0, 4.0], "payload": {}},
        {"id": "scaled", "vector": [6.0, 8.0], "payload": {}},
        {"id": "orthogonal", "vector": [-4.0, 3.0], "payload": {}},
        {"id": "opposite", "vector": [-3.0, -4.0], "payload": {}},
        {"id": "zero", "vector": [0.0, 0.0], "payload": {}},
    ]
    store = _store_with(points, distance=distance)
    hits = store.search("c", [3.0, 4.0], limit=10)
    scores = {hit["id"]: hit["score"] for hit in hits}
    expected = {
        "cosine": {"same": 1.0, "scaled": 1.0, "orthogonal": 0.0, "opposite": -1.0, "zero": 0.0},
        "dot": {"same": 25.0, "scaled": 50.0, "orthogonal": 0.0, "opposite": -25.0, "zero": 0.0},
        "euclidean": {
            "same": 0.0,
            "scaled": -5.0,
            "orthogonal": -math.sqrt(50),
            "opposite": -10.0,
            "zero": -5.0,
        },
    }[distance]
    assert scores == pytest.approx(expected, abs=TOL)
    assert_non_increasing([hit["score"] for hit in hits])
    assert hits[-1]["id"] == "opposite"
    assert set(hits[0]) == {"id", "vector", "payload", "score"}

    # A zero query vector: cosine scores everything 0.0, the others still rank.
    zero_hits = store.search("c", [0.0, 0.0], limit=10)
    assert len(zero_hits) == 5
    if distance in ("cosine", "dot"):
        assert [hit["score"] for hit in zero_hits] == [0.0] * 5
    else:
        assert zero_hits[0]["id"] == "zero"
        assert zero_hits[-1]["id"] == "scaled"


def test_search_limit_and_ties():
    points = [{"id": f"t{i}", "vector": [1.0, 0.0], "payload": {"i": i}} for i in range(6)]
    points.append({"id": "best", "vector": [2.0, 0.0], "payload": {"i": 99}})
    store = _store_with(points, distance="dot")
    assert [hit["id"] for hit in store.search("c", [1.0, 0.0], limit=1)] == ["best"]
    three = store.search("c", [1.0, 0.0], limit=3)
    assert three[0]["id"] == "best"
    assert len({hit["id"] for hit in three}) == 3
    assert [hit["score"] for hit in three] == [2.0, 1.0, 1.0]
    assert len(store.search("c", [1.0, 0.0], limit=7)) == 7
    assert len(store.search("c", [1.0, 0.0], limit=1000)) == 7
    assert len(store.search("c", [1.0, 0.0])) == 7  # default limit is 10
    filtered = store.search("c", [1.0, 0.0], limit=4, payload_filter={"i": {"lt": 3}})
    assert sorted(hit["id"] for hit in filtered) == ["t0", "t1", "t2"]


def test_missing_collection_reads_are_empty_and_writes_raise():
    store = MemoryStore()
    assert store.collection_exists("nope") is False
    assert store.search("nope", [1.0, 0.0]) == []
    assert store.search("nope", [1.0, 0.0], limit=3, payload_filter={"x": 1}) == []
    assert store.scroll("nope") == []
    assert store.scroll("nope", {"x": 1}, limit=5, order_by="x") == []
    assert store.retrieve("nope", ["a"]) == []
    assert store.collection_count("nope") == 0
    assert store.total_points == 0
    assert store.payload_value_range("nope", "x") is None
    assert store.delete_points("nope", ["a"]) == 0
    assert store.delete_points_in_time_range("nope", 0, 10) == 0
    store.delete_collection("nope")  # no error
    with contextlib.suppress(KeyError):  # ignored or rejected, but never creates it
        store.create_payload_index("nope", "x")
    assert store.collection_exists("nope") is False
    with pytest.raises(KeyError):
        store.upsert("nope", [{"id": "a", "vector": [1.0, 0.0], "payload": {}}])
    with pytest.raises(KeyError):
        store.set_payload("nope", "a", {"x": 1})


def test_empty_collection_reads():
    store = MemoryStore()
    store.create_collection("c", 2, "euclidean")
    assert store.collection_exists("c") is True
    assert store.search("c", [1.0, 0.0]) == []
    assert store.scroll("c") == []
    assert store.scroll("c", order_by="x") == []
    assert store.retrieve("c", ["a"]) == []
    assert store.collection_count("c") == 0
    assert store.payload_value_range("c", "x") is None
    assert store.delete_points("c", ["a"]) == 0
    assert store.delete_points_in_time_range("c", 0, 10) == 0
    store.upsert("c", [])
    store.set_payload("c", "missing", {"x": 1})  # no-op for a missing id
    assert store.collection_count("c") == 0


@pytest.mark.parametrize("size", [1, 3, 8])
@pytest.mark.parametrize("wrong", [-1, 1])
def test_upsert_rejects_wrong_dimension(size, wrong):
    store = MemoryStore()
    store.create_collection("c", size, "cosine")
    good = {"id": "good", "vector": [0.5] * size, "payload": {"x": 1}}
    store.upsert("c", [good])
    with pytest.raises(ValueError):
        store.upsert("c", [{"id": "bad", "vector": [0.5] * (size + wrong), "payload": {}}])
    with pytest.raises(ValueError):
        store.upsert("c", [{"id": "good", "vector": [0.5] * (size + wrong), "payload": {}}])
    assert store.collection_count("c") == 1
    assert store.retrieve("c", ["bad"]) == []
    (kept,) = store.retrieve("c", ["good"])
    assert kept["payload"] == {"x": 1}
    assert list(kept["vector"]) == approx_vector([0.5] * size)
    assert [hit["id"] for hit in store.search("c", [1.0] * size, limit=5)] == ["good"]


def test_collection_lifecycle_and_isolation():
    store = MemoryStore()
    store.create_collection("two", 2, "cosine")
    store.create_collection("five", 5, "euclidean")
    store.create_collection("dot", 3, "dot")
    store.upsert("two", [{"id": "shared", "vector": [1.0, 0.0], "payload": {"where": "two"}}])
    store.upsert(
        "five",
        [
            {"id": "shared", "vector": [1.0, 0.0, 0.0, 0.0, 2.0], "payload": {"where": "five"}},
            {"id": "other", "vector": [0.0] * 5, "payload": {}},
        ],
    )
    store.upsert("dot", [{"id": "d", "vector": [1.0, 2.0, 3.0], "payload": {}}])
    assert store.total_points == 4
    assert (store.collection_count("two"), store.collection_count("five")) == (1, 2)
    assert store.retrieve("two", ["shared"])[0]["payload"] == {"where": "two"}
    assert store.retrieve("five", ["shared"])[0]["payload"] == {"where": "five"}
    assert store.search("five", [0.0] * 5, limit=1)[0]["id"] == "other"
    assert store.search("dot", [1.0, 1.0, 1.0], limit=1)[0]["score"] == pytest.approx(6.0)

    # Creating an existing collection again is a no-op that keeps its points.
    store.create_collection("two", 2, "cosine")
    assert store.collection_count("two") == 1

    assert store.delete_points("two", ["shared"]) == 1
    assert store.collection_count("five") == 2
    store.delete_collection("five")
    assert store.collection_exists("five") is False
    assert store.search("five", [0.0] * 5) == []
    assert store.total_points == 1
    store.delete_collection("five")  # idempotent
    # A deleted collection can be recreated empty, even with another shape.
    store.create_collection("five", 2, "dot")
    assert store.collection_count("five") == 0
    store.upsert("five", [{"id": "n", "vector": [1.0, 1.0], "payload": {}}])
    assert store.search("five", [2.0, 0.0])[0]["score"] == pytest.approx(2.0)


@pytest.mark.parametrize("distance", DISTANCES)
def test_recreated_collection_of_the_same_shape_starts_empty(distance):
    store = MemoryStore()
    point = {"id": "a", "vector": [1.0, 0.0], "payload": {"x": 0.5, "timestamp_ms": 7}}
    for _ in range(2):
        store.create_collection("c", 2, distance)
        assert store.collection_count("c") == 0
        assert store.total_points == 0
        assert store.scroll("c") == []
        assert store.scroll("c", {"x": 0.5}, order_by="timestamp_ms") == []
        assert store.retrieve("c", ["a"]) == []
        assert store.search("c", [1.0, 0.0]) == []
        assert store.search("c", [1.0, 0.0], payload_filter={"x": {"gte": 0.0}}) == []
        assert store.payload_value_range("c", "timestamp_ms") is None
        assert store.delete_points("c", ["a"]) == 0
        assert store.delete_points_in_time_range("c", 0, 100) == 0
        store.set_payload("c", "a", {"x": 0.1})  # still a no-op: nothing came back
        assert store.collection_count("c") == 0
        store.upsert("c", [copy.deepcopy(point)])
        assert [hit["id"] for hit in store.scroll("c", {"x": 0.5})] == ["a"]
        store.delete_collection("c")
        assert store.collection_exists("c") is False
        assert store.total_points == 0


def test_create_collection_on_an_existing_name_changes_nothing():
    """Creating a collection again with the same shape is a no-op.  Asking
    for another size or metric is ignored today; a store may also reject it,
    but either way the collection keeps its points, dimension and scoring."""
    store = MemoryStore()
    store.create_collection("c", 2, "dot")
    store.upsert("c", [{"id": "a", "vector": [3.0, 4.0], "payload": {"x": 1}}])
    store.create_collection("c", 2, "dot")
    for conflicting in ((3, "euclidean"), (2, "cosine"), (3, "dot")):
        with contextlib.suppress(ValueError):
            store.create_collection("c", *conflicting)
    assert store.collection_count("c") == 1
    (hit,) = store.search("c", [3.0, 4.0], payload_filter={"x": 1})
    assert hit["score"] == pytest.approx(25.0)  # still dot, not cosine or euclidean
    with pytest.raises(ValueError):
        store.upsert("c", [{"id": "b", "vector": [1.0, 2.0, 3.0], "payload": {}}])
    store.upsert("c", [{"id": "b", "vector": [1.0, 2.0], "payload": {}}])
    assert [h["id"] for h in store.scroll("c")] == ["a", "b"]


def test_iteration_order_overwrite_keeps_position_and_reinsert_appends():
    points = [{"id": f"p{i}", "vector": [1.0, float(i)], "payload": {"i": i}} for i in range(6)]
    store = _store_with(points)
    order = lambda: [hit["id"] for hit in store.scroll("c", limit=100)]  # noqa: E731
    assert order() == ["p0", "p1", "p2", "p3", "p4", "p5"]

    store.upsert("c", [{"id": "p2", "vector": [5.0, 5.0], "payload": {"i": 22}}])
    assert order() == ["p0", "p1", "p2", "p3", "p4", "p5"]
    (p2,) = store.retrieve("c", ["p2"])
    assert p2["payload"] == {"i": 22}  # replaced, not merged
    assert list(p2["vector"]) == approx_vector([5.0, 5.0])

    assert store.delete_points("c", ["p1", "p4", "p4", "missing"]) == 2
    assert order() == ["p0", "p2", "p3", "p5"]
    store.upsert("c", [{"id": "p1", "vector": [1.0, 1.0], "payload": {"i": 1}}])
    assert order() == ["p0", "p2", "p3", "p5", "p1"]

    # A batch that names one id twice: the last write wins, the first position stays.
    store.upsert(
        "c",
        [
            {"id": "new", "vector": [1.0, 0.0], "payload": {"v": 1}},
            {"id": "p0", "vector": [1.0, 0.0], "payload": {"v": 1}},
            {"id": "new", "vector": [0.0, 1.0], "payload": {"v": 2}},
        ],
    )
    assert order() == ["p0", "p2", "p3", "p5", "p1", "new"]
    assert store.retrieve("c", ["new"])[0]["payload"] == {"v": 2}

    # Unordered scrolls stop at the limit, filtered or not.
    assert [h["id"] for h in store.scroll("c", limit=2)] == ["p0", "p2"]
    assert [h["id"] for h in store.scroll("c")] == order()  # default limit is 10
    assert [h["id"] for h in store.scroll("c", {"i": {"gte": 3}}, limit=1)] == ["p2"]
    assert [h["id"] for h in store.scroll("c", {"i": {"gte": 3}}, limit=5)] == ["p2", "p3", "p5"]
    # retrieve follows the request order and skips unknown ids.
    assert [h["id"] for h in store.retrieve("c", ["p5", "zz", "p0", "new"])] == ["p5", "p0", "new"]


def test_scroll_order_by_is_a_stable_ascending_sort():
    payloads_in_order = [
        ("a", {"t": 30}),
        ("b", {"t": 10}),
        ("c", {"t": 20, "k": 1}),
        ("d", {"t": 10}),
        ("e", {}),  # missing: sorts as 0
        ("f", {"t": -5}),
        ("g", {"t": 10.0}),
        ("h", {"t": 20, "k": 1}),
        ("i", {"t": 0}),
    ]
    store = _store_with(
        [{"id": i, "vector": [1.0, 0.0], "payload": payload} for i, payload in payloads_in_order]
    )
    ordered = [hit["id"] for hit in store.scroll("c", limit=100, order_by="t")]
    assert ordered == ["f", "e", "i", "b", "d", "g", "c", "h", "a"]
    assert [hit["id"] for hit in store.scroll("c", limit=4, order_by="t")] == ordered[:4]
    assert [hit["id"] for hit in store.scroll("c", {"k": 1}, limit=5, order_by="t")] == ["c", "h"]
    assert [h["id"] for h in store.scroll("c", {"t": {"gte": 10}}, limit=3, order_by="t")] == [
        "b",
        "d",
        "g",
    ]
    # Ordering by a key nobody has keeps insertion order.
    assert [hit["id"] for hit in store.scroll("c", limit=100, order_by="ghost")] == list(
        "abcdefghi"
    )
    # The order follows later payload changes.
    store.set_payload("c", "a", {"t": -100})
    assert [hit["id"] for hit in store.scroll("c", limit=2, order_by="t")] == ["a", "f"]


@pytest.mark.parametrize("field", ["timestamp_ms", "hilbert_r4", "x", "serial"])
def test_scroll_order_by_treats_a_missing_key_as_zero(field):
    """Pinned for the data-point fields as well as an arbitrary key: points
    without the key sort between the negative and the positive values, in
    insertion order among themselves and among explicit zeros."""
    rows = [("pos", 3), ("gone1", None), ("neg", -2), ("zero", 0), ("gone2", None), ("half", 0.5)]
    store = _store_with(
        [
            {
                "id": point_id,
                "vector": [1.0, 0.0],
                "payload": {"keep": 1} if value is None else {"keep": 1, field: value},
            }
            for point_id, value in rows
        ]
    )
    expected = ["neg", "gone1", "zero", "gone2", "half", "pos"]
    assert [h["id"] for h in store.scroll("c", limit=10, order_by=field)] == expected
    assert [h["id"] for h in store.scroll("c", {"keep": 1}, limit=10, order_by=field)] == expected
    assert [h["id"] for h in store.scroll("c", limit=3, order_by=field)] == expected[:3]
    # A key that appears later (set_payload) or disappears (overwrite) is followed.
    store.set_payload("c", "gone1", {field: 9})
    store.upsert("c", [{"id": "pos", "vector": [1.0, 0.0], "payload": {"keep": 1}}])
    assert [h["id"] for h in store.scroll("c", limit=10, order_by=field)] == [
        "neg",
        "pos",
        "zero",
        "gone2",
        "half",
        "gone1",
    ]


def test_set_payload_merges_in_place():
    store = _store_with(
        [
            {
                "id": "p",
                "vector": [1.0, 2.0],
                "payload": {"x": 0.1, "scene_id": "a", "timestamp_ms": 5, "metadata": {"k": 1}},
            },
            {"id": "q", "vector": [2.0, 1.0], "payload": {"x": 0.9, "timestamp_ms": 7}},
        ]
    )
    store.set_payload("c", "p", {"x": 0.8, "next_state_id": "q", "metadata": {"other": 2}})
    (p,) = store.retrieve("c", ["p"])
    assert p["payload"] == {
        "x": 0.8,
        "scene_id": "a",
        "timestamp_ms": 5,
        "metadata": {"other": 2},  # top-level merge: nested dicts are replaced
        "next_state_id": "q",
    }
    assert list(p["vector"]) == approx_vector([1.0, 2.0])
    # Filters, ordering and stats see the new values immediately.
    assert [h["id"] for h in store.search("c", [1.0, 1.0], payload_filter={"x": {"gte": 0.5}})] in (
        ["p", "q"],
        ["q", "p"],
    )
    assert store.search("c", [1.0, 1.0], payload_filter={"x": {"lt": 0.5}}) == []
    assert store.payload_value_range("c", "x") == (0.8, 0.9)
    store.set_payload("c", "p", {"timestamp_ms": 9, "scene_id": "b", "x": None})
    assert [h["id"] for h in store.scroll("c", limit=5, order_by="timestamp_ms")] == ["q", "p"]
    assert [h["id"] for h in store.scroll("c", {"scene_id": "b"}, limit=5)] == ["p"]
    assert store.scroll("c", {"scene_id": "a"}, limit=5) == []
    assert [h["id"] for h in store.scroll("c", {"x": {"gte": 0.0}}, limit=5)] == ["q"]
    assert store.payload_value_range("c", "x") == (0.9, 0.9)
    assert store.delete_points_in_time_range("c", 8, 10) == 1
    assert [h["id"] for h in store.scroll("c", limit=5)] == ["q"]
    # Setting a payload on an unknown id is a silent no-op.
    store.set_payload("c", "p", {"x": 1})
    assert store.collection_count("c") == 1
    # Position is unchanged by set_payload.
    store.upsert("c", [{"id": "r", "vector": [0.0, 1.0], "payload": {}}])
    store.set_payload("c", "q", {"x": 0.0})
    assert [h["id"] for h in store.scroll("c", limit=5)] == ["q", "r"]


def test_delete_points_in_time_range_semantics():
    def fresh() -> MemoryStore:
        return _store_with(
            [
                {"id": "t0", "vector": [1.0, 0.0], "payload": {"timestamp_ms": 0}},
                {"id": "t10", "vector": [1.0, 0.0], "payload": {"timestamp_ms": 10}},
                {"id": "t19", "vector": [1.0, 0.0], "payload": {"timestamp_ms": 19}},
                {"id": "t20", "vector": [1.0, 0.0], "payload": {"timestamp_ms": 20}},
                {"id": "t20f", "vector": [1.0, 0.0], "payload": {"timestamp_ms": 19.5}},
                {"id": "none", "vector": [1.0, 0.0], "payload": {"timestamp_ms": None}},
                {"id": "missing", "vector": [1.0, 0.0], "payload": {"other": 15}},
            ]
        )

    ids = lambda s: [hit["id"] for hit in s.scroll("c", limit=100)]  # noqa: E731

    store = fresh()
    assert store.delete_points_in_time_range("c", 10, 20) == 3  # start inclusive, end exclusive
    assert ids(store) == ["t0", "t20", "none", "missing"]
    assert store.delete_points_in_time_range("c", 10, 20) == 0
    assert store.delete_points_in_time_range("c", 0, 10**15) == 2
    assert ids(store) == ["none", "missing"]  # points without the field are kept
    assert store.collection_count("c") == 2 == store.total_points

    store = fresh()
    assert store.delete_points_in_time_range("c", 20, 20) == 0  # empty range
    assert store.delete_points_in_time_range("c", 30, 10) == 0  # inverted range
    assert store.delete_points_in_time_range("c", 0, 1) == 1
    assert store.delete_points_in_time_range("c", 10, 21, field="other") == 1
    assert ids(store) == ["t10", "t19", "t20", "t20f", "none"]
    # Deleted points are gone from every read path.
    assert store.retrieve("c", ["t0", "missing"]) == []
    assert {h["id"] for h in store.search("c", [1.0, 0.0], limit=100)} == set(ids(store))
    assert store.payload_value_range("c", "timestamp_ms") == (10, 20)
    assert store.payload_value_range("c", "other") is None


def test_payload_value_range():
    store = _store_with(
        [
            {"id": "a", "vector": [1.0, 0.0], "payload": {"t": 30, "s": "m", "x": 0.5}},
            {"id": "b", "vector": [1.0, 0.0], "payload": {"t": 10, "s": "b", "x": None}},
            {"id": "c", "vector": [1.0, 0.0], "payload": {"t": 20.5, "s": "z"}},
            {"id": "d", "vector": [1.0, 0.0], "payload": {"t": None}},
        ]
    )
    assert store.payload_value_range("c", "t") == (10, 30)
    assert store.payload_value_range("c", "x") == (0.5, 0.5)
    assert store.payload_value_range("c", "ghost") is None
    store.delete_points("c", ["a"])
    assert store.payload_value_range("c", "t") == (10, 20.5)
    assert store.payload_value_range("c", "x") is None
    store.set_payload("c", "d", {"t": -4})
    assert store.payload_value_range("c", "t") == (-4, 20.5)
    store.upsert("c", [{"id": "b", "vector": [1.0, 0.0], "payload": {"t": 99}}])
    assert store.payload_value_range("c", "t") == (-4, 99)


def test_copy_on_write_and_copy_on_read():
    vector = [1.0, 2.0]
    payload = {"x": 0.5, "scene_id": "a", "metadata": {"tags": ["cup"], "n": 1}}
    point = {"id": "p", "vector": vector, "payload": payload}
    store = _store_with([point, {"id": "q", "vector": [2.0, 1.0], "payload": {"x": 0.1}}])
    snapshot = {"x": 0.5, "scene_id": "a", "metadata": {"tags": ["cup"], "n": 1}}

    def assert_untouched() -> None:
        (stored,) = store.retrieve("c", ["p"])
        assert stored["payload"] == snapshot
        assert list(stored["vector"]) == approx_vector([1.0, 2.0])
        best = store.search("c", [1.0, 2.0], limit=1, payload_filter={"scene_id": "a"})
        assert [hit["id"] for hit in best] == ["p"]
        assert best[0]["score"] == pytest.approx(1.0)

    # Mutating what was passed in.
    vector[0] = -9.0
    vector.append(3.0)
    payload["x"] = 99
    payload["scene_id"] = "changed"
    payload["metadata"]["tags"].append("door")
    payload["metadata"]["n"] = 2
    point["payload"] = {}
    assert_untouched()

    # Mutating what comes back, from every read path.
    readers = [
        lambda: store.retrieve("c", ["p"]),
        lambda: store.search("c", [1.0, 2.0], limit=2),
        lambda: store.search("c", [1.0, 2.0], limit=1, payload_filter={"scene_id": "a"}),
        lambda: store.scroll("c", limit=2),
        lambda: store.scroll("c", {"scene_id": "a"}, limit=2, order_by="x"),
    ]
    for read in readers:
        for hit in read():
            hit["vector"][0] = 123.0
            hit["payload"]["x"] = "scribble"
            hit["payload"]["scene_id"] = "changed"
            hit["payload"]["new"] = 1
            if "metadata" in hit["payload"]:
                hit["payload"]["metadata"]["tags"].append("scribble")
                hit["payload"]["metadata"]["n"] = -1
            hit["id"] = "renamed"
        assert_untouched()
        assert store.collection_count("c") == 2

    # set_payload copies its argument too.
    patch = {"metadata": {"tags": ["cup"], "n": 1}, "extra": [1, 2]}
    store.set_payload("c", "p", patch)
    patch["metadata"]["tags"].append("later")
    patch["extra"].append(3)
    snapshot["extra"] = [1, 2]
    assert_untouched()

    # Two reads never share objects.
    first, second = store.retrieve("c", ["p"]), store.retrieve("c", ["p"])
    first[0]["payload"]["metadata"]["tags"].clear()
    assert second[0]["payload"] == snapshot


def test_upsert_accepts_any_float_sequence():
    store = MemoryStore()
    store.create_collection("c", 3, "dot")
    store.upsert(
        "c",
        [
            {"id": "tuple", "vector": (1.0, 2.0, 3.0), "payload": {}},
            {"id": "array", "vector": np.array([3.0, 2.0, 1.0], dtype=np.float32), "payload": {}},
            {"id": "ints", "vector": [1, 0, 0], "payload": {}},
        ],
    )
    hits = store.search("c", np.array([1.0, 0.0, 0.0]), limit=3)
    assert hits[0]["id"] == "array"
    assert [hit["score"] for hit in hits] == pytest.approx([3.0, 1.0, 1.0])
    stored = {hit["id"]: list(hit["vector"]) for hit in store.retrieve("c", ["tuple", "ints"])}
    assert stored["tuple"] == approx_vector([1.0, 2.0, 3.0])
    assert stored["ints"] == approx_vector([1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ("key", "value", "below", "above"),
    [
        ("x", 0.5, 0.25, 0.75),
        ("y", 0.5, 0.25, 0.75),
        ("z", 0.5, 0.25, 0.75),
        ("confidence", 0.5, 0.25, 0.75),
        ("timestamp_ms", 7, 6, 8),
        ("timestamp_ms", EPOCH_MS + 1, EPOCH_MS, EPOCH_MS + 2),
        ("hilbert_r4", 3, 2, 4),
        ("serial", 3, 2, 4),
        ("scene_id", "kitchen", None, None),
        ("scale_level", "frame", None, None),
    ],
)
def test_set_payload_makes_a_key_filterable_that_the_point_never_had(key, value, below, above):
    """The key is absent (or None) when the point is first written and only
    arrives through ``set_payload``; every read path must see it at once."""
    store = _store_with(
        [
            {"id": "bare", "vector": [1.0, 0.0], "payload": {}},
            {"id": "other", "vector": [0.9, 0.1], "payload": {"unrelated": 1}},
            {"id": "nulled", "vector": [0.8, 0.2], "payload": {key: None}},
        ]
    )
    conditions: list[Any] = [value, {"any": [value]}, {"any": [value, "zz"]}]
    if below is not None:
        conditions += [
            {"gte": value, "lte": value},
            {"gt": below, "lt": above},
            {"gte": below},
            {"lte": above},
        ]

    def ids(condition: Any) -> tuple[list[str], list[str]]:
        found = store.search("c", [1.0, 0.0], payload_filter={key: condition})
        return [h["id"] for h in found], [h["id"] for h in store.scroll("c", {key: condition})]

    for condition in conditions:
        assert ids(condition) == ([], [])
    assert store.payload_value_range("c", key) is None
    store.set_payload("c", "bare", {key: value})
    store.set_payload("c", "nulled", {key: value})
    for condition in conditions:
        assert ids(condition) == (["bare", "nulled"], ["bare", "nulled"])
    assert ids({"any": [None]}) == (["other"], ["other"])
    if below is not None:
        assert store.payload_value_range("c", key) == (value, value)
        # "other" still lacks the key and sorts as 0, ahead of the positive value.
        assert [h["id"] for h in store.scroll("c", order_by=key)] == ["other", "bare", "nulled"]
        assert store.delete_points_in_time_range("c", value, above, field=key) == 2
        assert [h["id"] for h in store.scroll("c")] == ["other"]
    else:
        # Taking the value away again is seen too.
        store.set_payload("c", "bare", {key: None})
        assert ids(value) == (["nulled"], ["nulled"])
        assert ids({"any": [None]}) == (["bare", "other"], ["bare", "other"])


@pytest.mark.parametrize("field", ["x", "y", "z", "confidence", "n"])
def test_float_filters_compare_in_double_precision(field):
    """Neighbouring doubles collapse into one float32; filters must still
    tell them apart (Qdrant keeps payload numbers as float64)."""
    below, above = math.nextafter(0.25, 0.0), math.nextafter(0.25, 1.0)
    assert np.float32(below) == np.float32(0.25) == np.float32(above)
    store = _store_with(
        [
            {"id": "a", "vector": [1.0, 0.0], "payload": {field: below}},
            {"id": "b", "vector": [0.9, 0.1], "payload": {field: 0.25}},
            {"id": "c", "vector": [0.8, 0.2], "payload": {field: above}},
        ]
    )
    cases = [
        ({"gte": 0.25}, "bc"),
        ({"lte": 0.25}, "ab"),
        ({"gt": 0.25}, "c"),
        ({"lt": 0.25}, "a"),
        (0.25, "b"),
        ({"any": [below, above]}, "ac"),
        ({"gte": 0.25, "lte": 0.25}, "b"),
        ({"gt": below, "lt": above}, "b"),
        ({"gte": above}, "c"),
        ({"lte": below}, "a"),
    ]
    for condition, expected in cases:
        payload_filter = {field: condition}
        hits = store.search("c", [1.0, 0.0], payload_filter=payload_filter)
        assert [h["id"] for h in hits] == list(expected), payload_filter
        assert [h["id"] for h in store.scroll("c", payload_filter)] == list(expected)
    assert store.payload_value_range("c", field) == (below, above)
    assert [h["id"] for h in store.scroll("c", order_by=field)] == ["a", "b", "c"]
    assert [h["payload"][field] for h in store.retrieve("c", ["a", "b", "c"])] == [
        below,
        0.25,
        above,
    ]
    assert store.delete_points_in_time_range("c", 0.25, above, field=field) == 1
    assert [h["id"] for h in store.scroll("c")] == ["a", "c"]


def test_epoch_millisecond_timestamps_keep_full_precision():
    """Real timestamps are ~1.7e12: far beyond float32 (24-bit mantissa) and
    int32, so a narrowed timestamp column would merge or wrap neighbours."""
    t = EPOCH_MS
    assert np.float32(t - 1) == np.float32(t + 1)
    store = _store_with(
        [
            {"id": "a", "vector": [1.0, 0.0], "payload": {"timestamp_ms": t - 1}},
            {"id": "b", "vector": [0.9, 0.1], "payload": {"timestamp_ms": t}},
            {"id": "c", "vector": [0.8, 0.2], "payload": {"timestamp_ms": t + 1}},
            {"id": "d", "vector": [0.7, 0.3], "payload": {"timestamp_ms": 5}},
        ]
    )
    cases = [
        ({"gte": t}, "bc"),
        ({"gt": t}, "c"),
        ({"lt": t}, "ad"),
        ({"lte": t - 1}, "ad"),
        (t, "b"),
        (float(t), "b"),
        ({"gte": t, "lte": t}, "b"),
        ({"gte": t - 1, "lt": t + 1}, "ab"),
        ({"any": [t - 1, t + 1]}, "ac"),
        ({"gte": 0, "lte": 2**31}, "d"),
        ({"gte": 2**31}, "abc"),
    ]
    for condition, expected in cases:
        payload_filter = {"timestamp_ms": condition}
        hits = store.search("c", [1.0, 0.0], payload_filter=payload_filter)
        assert [h["id"] for h in hits] == list(expected), payload_filter
        assert [h["id"] for h in store.scroll("c", payload_filter)] == list(expected)
    assert store.payload_value_range("c", "timestamp_ms") == (5, t + 1)
    assert typed(store.payload_value_range("c", "timestamp_ms")) == [("int", 5), ("int", t + 1)]
    assert [h["id"] for h in store.scroll("c", order_by="timestamp_ms")] == ["d", "a", "b", "c"]
    assert store.delete_points_in_time_range("c", t, t + 1) == 1  # b only: end is exclusive
    assert [h["id"] for h in store.scroll("c")] == ["a", "c", "d"]
    assert store.delete_points_in_time_range("c", t - 1, t + 2) == 2
    assert [h["id"] for h in store.scroll("c")] == ["d"]


def test_fractional_timestamps_are_not_truncated():
    store = _store_with(
        [
            {"id": "whole", "vector": [1.0, 0.0], "payload": {"timestamp_ms": 19}},
            {"id": "half", "vector": [0.9, 0.1], "payload": {"timestamp_ms": 19.5}},
            {"id": "next", "vector": [0.8, 0.2], "payload": {"timestamp_ms": 20}},
        ]
    )
    cases = [
        ({"gt": 19}, ["half", "next"]),
        ({"lte": 19}, ["whole"]),
        ({"lt": 19.5}, ["whole"]),
        ({"gte": 19.5}, ["half", "next"]),
        ({"gte": 19.5, "lt": 20}, ["half"]),
        (19, ["whole"]),
        (19.5, ["half"]),
        ({"any": [19.5]}, ["half"]),
        ({"any": [19, 20]}, ["whole", "next"]),
    ]
    for condition, expected in cases:
        payload_filter = {"timestamp_ms": condition}
        hits = store.search("c", [1.0, 0.0], payload_filter=payload_filter)
        assert [h["id"] for h in hits] == expected, payload_filter
        assert [h["id"] for h in store.scroll("c", payload_filter)] == expected
    assert store.payload_value_range("c", "timestamp_ms") == (19, 20)
    assert [h["payload"]["timestamp_ms"] for h in store.scroll("c")] == [19, 19.5, 20]
    assert store.delete_points_in_time_range("c", 19.6, 20) == 0
    assert store.delete_points_in_time_range("c", 19.25, 19.5) == 0  # end is exclusive
    assert store.delete_points_in_time_range("c", 19.5, 20) == 1
    assert [h["id"] for h in store.scroll("c")] == ["whole", "next"]


def test_payload_value_types_round_trip():
    """A typed column must not leak its type: ints stay ints (hilbert ids,
    timestamps), bools stay bools, int-valued floats stay floats."""
    payload = {
        "timestamp_ms": 5,
        "x": 1,
        "y": 1.0,
        "z": 0.5,
        "confidence": 0,
        "flag": True,
        "hilbert_r4": 3,
        "scene_id": "a",
        "none": None,
        "metadata": {"i": 2, "ok": False, "f": 2.0, "list": [1, 2.0, True, None]},
    }
    store = _store_with([{"id": "p", "vector": [1.0, 0.0], "payload": copy.deepcopy(payload)}])
    store.set_payload("c", "p", {"n": 7, "m": 7.0, "b": False, "x": 1})
    expected = typed({**payload, "n": 7, "m": 7.0, "b": False})
    reads = [
        *store.retrieve("c", ["p"]),
        *store.scroll("c"),
        *store.scroll("c", {"x": 1}, order_by="timestamp_ms"),
        *store.search("c", [1.0, 0.0]),
        *store.search("c", [1.0, 0.0], payload_filter={"timestamp_ms": {"gte": 5}}),
    ]
    assert len(reads) == 5
    for hit in reads:
        assert typed(hit["payload"]) == expected
        assert type(hit["id"]) is str
    for hit in reads[3:]:
        assert isinstance(hit["score"], float)
    assert typed(store.payload_value_range("c", "timestamp_ms")) == [("int", 5), ("int", 5)]
    assert typed(store.payload_value_range("c", "y")) == [("float", 1.0), ("float", 1.0)]
    assert type(store.collection_count("c")) is int
    assert type(store.delete_points("c", ["p"])) is int


@pytest.mark.parametrize("distance", DISTANCES)
def test_overwritten_vector_is_scored_with_its_new_value(distance):
    """Nothing derived from the old vector (a cached norm, a matrix row) may
    survive an overwrite, including to and from the zero vector."""
    store = MemoryStore()
    store.create_collection("c", 2, distance)
    ref = RefCollection(2, distance)
    queries = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [0.0, 0.0]]

    def write(points: list[dict]) -> None:
        store.upsert("c", copy.deepcopy(points))
        ref.upsert(points)
        for query in queries:
            assert_search(store.search("c", query, limit=5), ref, query, 5, None)
            top = store.search("c", query, limit=1, payload_filter={"k": 1})
            assert_search(top, ref, query, 1, {"k": 1})

    write(
        [
            {"id": "a", "vector": [1.0, 0.0], "payload": {"k": 1}},
            {"id": "b", "vector": [0.0, 2.0], "payload": {"k": 1}},
            {"id": "c", "vector": [0.0, 0.0], "payload": {"k": 1}},
        ]
    )
    write([{"id": "a", "vector": [10.0, 0.0], "payload": {"k": 1}}])
    if distance == "cosine":
        assert store.search("c", [1.0, 0.0], limit=1)[0]["score"] == pytest.approx(1.0, abs=TOL)
    write([{"id": "b", "vector": [0.0, 0.0], "payload": {"k": 1}}])
    write([{"id": "c", "vector": [0.0, 0.25], "payload": {"k": 1}}])
    write([{"id": "a", "vector": [-0.5, 0.5], "payload": {"k": 2}}])
    write([{"id": "b", "vector": [300.0, 400.0], "payload": {"k": 1}}])
    if distance == "cosine":
        assert store.search("c", [0.6, 0.8], limit=1)[0]["score"] == pytest.approx(1.0, abs=TOL)


# ---------------------------------------------------------------------------
# B.  Churn: many deletes followed by inserts (tombstones / compaction)
# ---------------------------------------------------------------------------


class _Churned:
    """One collection and its reference, mutated through the same calls."""

    def __init__(self, store: MemoryStore, name: str, size: int, distance: str, seed: int):
        self.store = store
        self.name = name
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.ref = RefCollection(size, distance)
        self.serial = 0
        store.create_collection(name, size, distance)

    def _point(self, point_id: str) -> dict:
        rng = self.rng
        x, y, z = (round(float(v), 3) for v in rng.uniform(0, 1, size=3))
        self.serial += 1
        return {
            "id": point_id,
            "vector": [round(float(v), 3) for v in rng.uniform(-1, 1, size=self.size)],
            "payload": {
                "timestamp_ms": int(rng.integers(0, 10_000)),
                "x": x,
                "y": y,
                "z": z,
                "scene_id": f"s{self.serial % 7}",
                "serial": self.serial,
            },
        }

    def add(self, ids: list[str], singles: int = 5) -> None:
        """Mixed batch sizes: one big batch and a tail of single upserts."""
        points = [self._point(point_id) for point_id in ids]
        split = max(0, len(points) - singles)
        if split:
            self.store.upsert(self.name, copy.deepcopy(points[:split]))
        for point in points[split:]:
            self.store.upsert(self.name, [copy.deepcopy(point)])
        self.ref.upsert(points)

    def drop(self, ids: list[str]) -> None:
        assert self.store.delete_points(self.name, list(ids)) == self.ref.delete(list(ids))

    def drop_range(self, start: int, end: int) -> None:
        removed = self.store.delete_points_in_time_range(self.name, start, end)
        assert removed == self.ref.delete_range(start, end, "timestamp_ms")

    def patch(self, point_id: str) -> None:
        """Move a point in space and time (and so between index cells)."""
        rng = self.rng
        patch = {
            "x": round(float(rng.uniform(0, 1)), 3),
            "y": round(float(rng.uniform(0, 1)), 3),
            "z": round(float(rng.uniform(0, 1)), 3),
            "timestamp_ms": int(rng.integers(0, 10_000)),
            "scene_id": f"s{int(rng.integers(0, 7))}",
        }
        self.store.set_payload(self.name, point_id, dict(patch))
        self.ref.set_payload(point_id, patch)

    def check(self) -> None:
        store, ref, rng, name = self.store, self.ref, self.rng, self.name
        all_ids = list(ref.points)
        for round_no in range(4):
            # A 3D box that is narrow on one axis, a time slice and labels.
            payload_filter: dict[str, Any] = {}
            for i, axis in enumerate("xyz"):
                width = 0.2 if i == round_no % 3 else 0.6
                low = float(rng.uniform(0, 1 - width))
                payload_filter[axis] = {"gte": low, "lte": low + width}
            start = int(rng.integers(0, 6000))
            payload_filter["timestamp_ms"] = {"gte": start, "lt": start + 4000}
            if round_no:
                picks = rng.integers(0, 7, size=4)
                payload_filter["scene_id"] = {"any": [f"s{int(i)}" for i in picks]}
            query = [float(v) for v in rng.uniform(-1, 1, size=self.size)]
            limit = int(rng.integers(1, 20))
            hits = store.search(name, query, limit=limit, payload_filter=payload_filter)
            assert_search(hits, ref, query, limit, payload_filter)
            scrolled = store.scroll(name, payload_filter, limit=limit)
            assert_scroll(scrolled, ref, payload_filter, limit, None)
            assert_scroll(
                store.scroll(name, payload_filter, limit=limit, order_by="timestamp_ms"),
                ref,
                payload_filter,
                limit,
                "timestamp_ms",
            )
            for hit in [*hits, *scrolled]:  # copy-on-read still holds after churn
                hit["vector"][0] = 55.0
                hit["payload"]["x"] = "scribble"
        query = [0.3, -0.7, 0.2, 0.5][: self.size]
        assert_search(store.search(name, query, limit=15), ref, query, 15, None)
        probe = [all_ids[int(i)] for i in rng.integers(0, len(all_ids), size=20)] if all_ids else []
        probe = [*dict.fromkeys(probe), "never-existed"]
        hits = store.retrieve(name, probe)
        assert [hit["id"] for hit in hits] == [p for p in probe if p in ref.points]
        for hit in hits:
            assert_point(hit, ref)
        for field in ("timestamp_ms", "x", "z", "serial"):
            assert store.payload_value_range(name, field) == ref.value_range(field)
        assert_same_contents(store, name, ref)


@pytest.mark.parametrize("distance", DISTANCES)
def test_heavy_delete_then_insert_churn(distance):
    """A few thousand tiny points pushed through waves of deletes, re-inserts
    and overwrites: dead rows reach well past half of everything ever
    written, several times over, and the live set is checked after each wave.
    A second collection of another dimension and metric is churned alongside."""
    store = MemoryStore()
    side_distance = DISTANCES[(DISTANCES.index(distance) + 1) % 3]
    cols = [_Churned(store, "c", 2, distance, 1234), _Churned(store, "side", 3, side_distance, 99)]

    def check_all() -> None:
        for col in cols:
            col.check()
        assert store.total_points == sum(len(col.ref.points) for col in cols)

    for col in cols:
        col.add([f"a{i}" for i in range(4000)])
    check_all()

    # 1. Delete 60 % at random in a few large calls.
    victims = {}
    for col in cols:
        victims[col.name] = [f"a{int(i)}" for i in col.rng.permutation(4000)[:2400]]
        for chunk in range(0, 2400, 800):
            col.drop(victims[col.name][chunk : chunk + 800])
        assert len(col.ref.points) == 1600
    check_all()

    # 2. Re-insert half of the deleted ids (they append) plus new ids.
    for col in cols:
        col.add(victims[col.name][:1200] + [f"b{i}" for i in range(1500)])
    check_all()

    # 3. Time-range deletes carve out most of what is left.
    for start in (0, 2000, 4000, 6000):
        for col in cols:
            col.drop_range(start, start + 1700)
    check_all()

    # 4. Overwrite a third of the survivors in place and patch some payloads.
    for col in cols:
        survivors = list(col.ref.points)
        col.add(survivors[::3])
        for point_id in survivors[1::5]:
            col.patch(point_id)
        assert list(col.ref.points) == survivors  # overwrites and patches keep positions
    check_all()

    # 5. One-at-a-time deletes interleaved with inserts, alternating collections.
    doomed = [list(col.ref.points)[::2] for col in cols]
    for i in range(max(len(ids) for ids in doomed)):
        for col, ids in zip(cols, doomed, strict=True):
            if i >= len(ids):
                continue
            col.drop([ids[i]])
            if i % 3 == 0:
                col.add([f"c{i}", f"c{i}x", f"c{i}y", f"c{i}z", f"c{i}w", f"c{i}v"])
    check_all()

    # 6. Delete everything, then start over in the same collection.
    for col in cols:
        col.drop(list(col.ref.points))
        assert store.collection_count(col.name) == 0
        assert store.search(col.name, [1.0, 0.0, 0.0][: col.size], limit=5) == []
        assert store.scroll(col.name, limit=5) == []
        assert store.scroll(col.name, {"x": {"gte": 0.0}}, limit=5, order_by="timestamp_ms") == []
        assert store.payload_value_range(col.name, "x") is None
    assert store.total_points == 0
    for col in cols:
        col.add([f"d{i}" for i in range(3000)])
        col.drop([f"d{i}" for i in range(0, 3000, 2)])
        col.add([f"d{i}" for i in range(0, 3000, 4)])
        assert store.collection_count(col.name) == 1500 + 750
    check_all()

    # 7. Dropping one collection leaves the other intact.
    store.delete_collection("side")
    cols.pop()
    check_all()


def test_one_huge_delete_call_then_reads_by_id():
    """More than 4,096 rows and more than half of the collection die in a
    single call, by id and then by time range: whatever compaction threshold
    a store uses, every survivor must still be found under its own id."""
    store = MemoryStore()
    col = _Churned(store, "c", 2, "dot", 4321)
    col.add([f"p{i}" for i in range(9000)], singles=0)
    doomed = [f"p{i}" for i in range(0, 9000, 2)] + [f"p{i}" for i in range(1, 1200, 2)]
    assert store.delete_points("c", doomed) == 5100 == col.ref.delete(doomed)
    live = [f"p{i}" for i in range(1201, 9000, 2)]
    got = store.retrieve("c", live)
    assert_same_ids([hit["id"] for hit in got], live)
    for hit in got:
        assert_point(hit, col.ref)
    col.check()
    # Survivors can still be patched and overwritten under their own ids.
    for point_id in live[::40]:
        col.patch(point_id)
    col.add(live[1::40], singles=0)
    col.check()

    col.add([f"q{i}" for i in range(3000)], singles=0)
    before = len(col.ref.points)
    col.drop_range(0, 7500)
    assert before - len(col.ref.points) > 4096
    assert len(col.ref.points) < before / 2
    col.check()
    col.add([f"p{i}" for i in range(0, 2000)], singles=0)  # old ids come back as new rows
    col.check()


def test_long_random_operation_sequence():
    """Twelve thousand random single writes over a pool of 3,000 ids: about
    half of the pool is live at any time, so dead rows pile up to several
    times the live count while filters, order and by-id reads keep being
    compared with the reference."""
    store = MemoryStore()
    col = _Churned(store, "c", 3, "cosine", 77)
    rng = np.random.default_rng(78)
    pool = [f"k{i}" for i in range(3000)]

    def pick(count: int) -> list[str]:
        return [pool[int(i)] for i in rng.integers(0, len(pool), size=count)]

    seen_live = []
    for step in range(12_000):
        op = rng.random()
        if op < 0.45:
            # New ids, overwrites, and now and then one id twice in a batch.
            col.add(pick(int(rng.integers(1, 5))), singles=int(op * 100) % 2)
        elif op < 0.60:
            col.patch(pick(1)[0])  # a no-op when the id is not live
        elif op < 0.97:
            col.drop(pick(int(rng.integers(1, 7))))
        else:
            start = int(rng.integers(0, 9800))
            col.drop_range(start, start + 200)
        if step % 1000 == 999:
            col.check()
            seen_live.append(len(col.ref.points))
    assert min(seen_live) > 500
    assert col.serial > 3 * max(seen_live)  # far more rows written than are alive


# ---------------------------------------------------------------------------
# B.  Larger randomised cross-check
# ---------------------------------------------------------------------------

_N = 5000
_DIM = 8
_SCENE_NAMES = ["", "kitchen", "hall", "lab", "garage"]
_SCALE_NAMES = ["patch", "frame", "sequence"]


def _big_point(rng: np.random.Generator, i: int, vector: Any, point_id: str | None = None) -> dict:
    # A third of the points share positions drawn from a coarse grid.
    if i % 3 == 0:
        x, y, z = (float(v) / 8 for v in rng.integers(0, 9, size=3))
    else:
        x, y, z = (round(float(v), 4) for v in rng.uniform(0, 1, size=3))
    payload: dict[str, Any] = {
        "x": x,
        "y": y,
        "z": z,
        "timestamp_ms": int(rng.integers(0, 60_000)),
        "scene_id": _SCENE_NAMES[int(rng.integers(0, 5))],
        "scale_level": _SCALE_NAMES[int(rng.integers(0, 3))],
        "confidence": float(rng.integers(0, 11)) / 10,
        "hilbert_r4": int(rng.integers(0, 400)),
        "metadata": {"i": i},
    }
    if i % 97 == 0:
        del payload["confidence"]
    if i % 101 == 0:
        payload["scene_id"] = None
    return {"id": point_id or f"id{i}", "vector": [float(v) for v in vector], "payload": payload}


def _big_points(rng: np.random.Generator, count: int = _N) -> list[dict]:
    vectors = np.round(rng.uniform(-1, 1, size=(count, _DIM)), 3)
    return [_big_point(rng, i, vectors[i]) for i in range(count)]


def _big_filter(rng: np.random.Generator, points: list[dict]) -> dict[str, Any] | None:
    """Random box / time / label / Hilbert conjunction, as the client builds them."""
    payload_filter: dict[str, Any] = {}
    parts = rng.random(6)
    if parts[0] < 0.7:
        for axis in ("x", "y", "z"):
            if rng.random() < 0.4:
                # Faces on a grid value or on an existing point's coordinate.
                a = float(rng.integers(0, 9)) / 8
                b = points[int(rng.integers(0, _N))]["payload"][axis]
            else:
                a, b = (float(v) for v in rng.uniform(0, 1, size=2))
            low, high = min(a, b), max(a, b)
            if high - low < 0.3:
                high = min(1.0, low + 0.3)
            payload_filter[axis] = {"gte": low, "lte": high}
    if parts[1] < 0.5:
        start = int(rng.integers(0, 50_000))
        payload_filter["timestamp_ms"] = {"gte": start, "lte": start + int(rng.integers(0, 30_000))}
    if parts[2] < 0.3:
        payload_filter["confidence"] = {"gte": float(rng.integers(0, 12)) / 10}
    if parts[3] < 0.4:
        if rng.random() < 0.5:
            payload_filter["scene_id"] = _SCENE_NAMES[int(rng.integers(0, 5))]
        else:
            picks = rng.integers(0, 5, size=int(rng.integers(1, 4)))
            payload_filter["scene_id"] = {"any": [_SCENE_NAMES[int(i)] for i in picks]}
    if parts[4] < 0.3:
        payload_filter["scale_level"] = _SCALE_NAMES[int(rng.integers(0, 3))]
    if parts[5] < 0.4:
        count = int(rng.integers(1, 300))
        payload_filter["hilbert_r4"] = {"any": [int(v) for v in rng.integers(0, 400, size=count)]}
    return payload_filter or None


@pytest.mark.parametrize("distance", DISTANCES)
def test_large_randomised_cross_check(distance):
    rng = np.random.default_rng(20240607 + DISTANCES.index(distance))
    points = _big_points(rng)
    store = MemoryStore()
    store.create_collection("big", _DIM, distance)
    for start in range(0, _N, 1000):
        store.upsert("big", copy.deepcopy(points[start : start + 1000]))
    ref = RefCollection(_DIM, distance)
    ref.upsert(points)
    assert store.collection_count("big") == _N

    # The collection is not a pure append: some points are deleted, some come
    # back, some are overwritten in place and some have their payload patched.
    order = [int(i) for i in rng.permutation(_N)]
    gone = [f"id{i}" for i in order[:600]]
    assert store.delete_points("big", gone) == ref.delete(gone) == 600
    extra = np.round(rng.uniform(-1, 1, size=(600, _DIM)), 3)
    rewritten = [
        _big_point(rng, i, extra[n]) for n, i in enumerate([*order[400:600], *order[600:1000]])
    ]
    store.upsert("big", copy.deepcopy(rewritten))
    ref.upsert(rewritten)
    for i in order[1000:1400]:
        donor = points[order[i % 400]]["payload"]
        patch = {key: donor[key] for key in ("x", "y", "z", "timestamp_ms", "scene_id")}
        store.set_payload("big", f"id{i}", dict(patch))
        ref.set_payload(f"id{i}", patch)
    assert store.collection_count("big") == len(ref.points) == _N - 400

    ids = list(ref.points)
    count = len(ids)
    matrix = np.array([ref.points[p][0] for p in ids], dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    non_empty = 0
    for round_no in range(70):
        payload_filter = _big_filter(rng, points)
        query = np.round(rng.uniform(-1, 1, size=_DIM), 3)
        if round_no == 0:
            query = np.zeros(_DIM)
        if distance == "cosine":
            q_norm = float(np.linalg.norm(query))
            all_scores = (matrix @ query) / (norms * q_norm) if q_norm else np.zeros(count)
        elif distance == "dot":
            all_scores = matrix @ query
        else:
            all_scores = -np.linalg.norm(matrix - query, axis=1)
        scores = dict(zip(ids, (float(s) for s in all_scores), strict=True))
        limit = int(rng.choice([1, 3, 10, 30, 100]))
        hits = store.search(
            "big", [float(v) for v in query], limit=limit, payload_filter=payload_filter
        )
        assert_search(hits, ref, list(query), limit, payload_filter, scores=scores)
        non_empty += bool(hits)
        if round_no % 10 == 0:
            assert_scroll(
                store.scroll("big", payload_filter, limit=limit), ref, payload_filter, limit, None
            )
            assert_scroll(
                store.scroll("big", payload_filter, limit=limit, order_by="timestamp_ms"),
                ref,
                payload_filter,
                limit,
                "timestamp_ms",
            )
    assert non_empty >= 40  # the random filters are not vacuous
    assert_same_contents(store, "big", ref)
    assert store.payload_value_range("big", "timestamp_ms") == ref.value_range("timestamp_ms")
    assert store.payload_value_range("big", "confidence") == ref.value_range("confidence")


@pytest.mark.parametrize("shape", ["zero-width", "narrow", "inverted", "exclusive"])
def test_degenerate_boxes_at_scale(shape):
    """Boxes a spatial index tends to get wrong, on a collection big enough
    for an index to be in use: a single point, a thin sliver, an inverted
    range and strict (gt / lt) faces, each anchored on a stored coordinate."""
    rng = np.random.default_rng(99)
    points = _big_points(rng)
    store = MemoryStore()
    store.create_collection("big", _DIM, "dot")
    store.upsert("big", copy.deepcopy(points))
    ref = RefCollection(_DIM, "dot")
    ref.upsert(points)
    anchored = 0
    for _ in range(40):
        anchor = points[int(rng.integers(0, _N))]
        payload_filter: dict[str, Any] = {}
        for axis in "xyz":
            v = anchor["payload"][axis]
            if shape == "zero-width":
                payload_filter[axis] = {"gte": v, "lte": v}
            elif shape == "narrow":
                low = max(0.0, v - float(rng.uniform(0.001, 0.04)))
                payload_filter[axis] = {"gte": low, "lte": v}
            elif shape == "inverted":
                payload_filter[axis] = {"gte": v, "lte": v - 0.1}
            else:
                payload_filter[axis] = {"gt": v - 0.125, "lt": v}
        query = [float(q) for q in np.round(rng.uniform(-1, 1, size=_DIM), 3)]
        hits = store.search("big", query, limit=50, payload_filter=payload_filter)
        assert_search(hits, ref, query, 50, payload_filter)
        scrolled = store.scroll("big", payload_filter, limit=_N)
        assert_scroll(scrolled, ref, payload_filter, _N, None)
        anchored += anchor["id"] in {hit["id"] for hit in scrolled}
        if shape == "inverted":
            assert hits == [] == scrolled
    assert anchored == (40 if shape in ("zero-width", "narrow") else 0)
