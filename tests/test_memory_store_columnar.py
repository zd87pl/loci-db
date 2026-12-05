"""Regression tests for the columnar ``MemoryStore``: cases where the typed
columns, the float32 ranking pass, the indexes or the row bookkeeping once
diverged from the reference behaviour (one ``_matches`` call per stored
point, float64 scores, points kept in an insertion-ordered dict).
"""

from __future__ import annotations

import copy
import math
import pickle
import warnings
from typing import Any

import numpy as np
import pytest

from loci.backends import memory
from loci.backends.memory import MemoryStore, _matches


def _store(dim: int = 2, distance: str = "cosine") -> MemoryStore:
    store = MemoryStore()
    store.create_collection("c", dim, distance)
    return store


def _ids(hits: list[dict]) -> list[Any]:
    return [hit["id"] for hit in hits]


def _expected(points: list[dict], payload_filter: dict) -> list[Any]:
    return [p["id"] for p in points if _matches(p["payload"], payload_filter)]


def _reference_scores(
    distance: str, vectors: np.ndarray, query: np.ndarray, limit: int
) -> np.ndarray:
    if distance == "cosine":
        norms = np.linalg.norm(vectors, axis=1)
        norms[norms == 0] = 1.0
        scores = (vectors @ query) / (norms * np.linalg.norm(query))
    elif distance == "dot":
        scores = vectors @ query
    else:
        scores = -np.linalg.norm(vectors - query, axis=1)
    return np.sort(scores)[::-1][:limit]


# ------------------------------------------------------------------
# Filter planning
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload_filter",
    [
        {"confidence": {"any": [0.1, 0.2, 0.3, 0.4, 0.5]}},
        {"x": {"any": [0.25, 0.5, 0.75, 1.5, 2.5]}},
        {"x": {"any": [0.25, 1.0, 2.0, 3.0, 4.0, 5.5]}},  # integral and fractional mixed
        {"x": {"any": [1, 2.0, 3, 4, 5, 6.5, True]}},
    ],
)
def test_any_of_fractional_numbers_matches_like_the_reference(payload_filter):
    store = _store()
    points = [
        {
            "id": i,
            "vector": [1.0, 0.0],
            "payload": {"confidence": (i % 10) / 10, "x": i / 4},
        }
        for i in range(100)
    ]
    store.upsert("c", points)
    expected = _expected(points, payload_filter)
    assert expected
    found = store.search("c", [1.0, 0.0], limit=1000, payload_filter=payload_filter)
    assert sorted(_ids(found)) == expected
    assert _ids(store.scroll("c", payload_filter, limit=1000)) == expected


_HUGE = [
    ("a", 1e300),
    ("b", float(2**60)),
    ("c", math.inf),
    ("d", 5),
    ("e", -math.inf),
    ("f", float(2**53)),
    ("g", 2**53 - 1),
    ("h", -1e300),
]


@pytest.mark.parametrize(
    "condition",
    [
        {"gte": 2**60},
        {"lt": 2**53},
        {"gt": 2**60},
        2**60,
        {"any": [2**60]},
        {"any": [2**60, 7, 5.0, 1, 2, 3]},
        {"lte": 10**30},
        {"gte": -(10**30)},
        {"lte": 2**53},
        {"gt": 2**53 - 1},
        math.inf,
        {"any": [math.inf, 1e300, 1.5, 2.5, 3.5]},
        {"gte": 1e300},
        {"lt": 9007199254740993},
    ],
)
def test_numbers_beyond_exact_float_range_compare_like_python(condition):
    store = _store()
    points = [
        {"id": pid, "vector": [1.0, 0.0], "payload": {"timestamp_ms": value, "x": value}}
        for pid, value in _HUGE
    ]
    store.upsert("c", points)
    for key in ("timestamp_ms", "x"):
        payload_filter = {key: condition}
        expected = _expected(points, payload_filter)
        assert _ids(store.scroll("c", payload_filter, limit=100)) == expected
        found = store.search("c", [1.0, 0.0], limit=100, payload_filter=payload_filter)
        assert sorted(_ids(found)) == sorted(expected)
        ordered = sorted(
            (p for p in points if p["id"] in expected), key=lambda p: p["payload"]["timestamp_ms"]
        )
        latest = store.latest_point_id("c", payload_filter)
        assert latest == (ordered[-1]["id"] if ordered else None)


@pytest.mark.parametrize(
    ("low", "high"), [(2**60, 2**70), (0, 10**17), (10**17, 10**19), (-(10**400), 6)]
)
def test_time_range_delete_with_huge_bounds(low, high):
    store = _store()
    values = {"a": 1e300, "b": float(2**60), "c": math.inf, "d": 5, "e": 1e18, "f": None}
    store.upsert(
        "c",
        [
            {"id": pid, "vector": [1.0, 0.0], "payload": {"timestamp_ms": value}}
            for pid, value in values.items()
        ],
    )
    doomed = {pid for pid, value in values.items() if value is not None and low <= value < high}
    assert store.delete_points_in_time_range("c", low, high) == len(doomed)
    assert set(_ids(store.scroll("c", limit=100))) == set(values) - doomed


def test_coordinate_span_beyond_float_range_keeps_range_queries_working():
    rng = np.random.default_rng(3)
    store = _store()
    points = [
        {"id": i, "vector": [1.0, 0.5], "payload": {"x": float(rng.random()), "y": 0.5, "z": 0.5}}
        for i in range(5000)
    ]
    points[17]["payload"]["x"] = -1e308
    points[4000]["payload"]["x"] = 1e308
    points[4001]["payload"]["y"] = 1.7e308
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store.upsert("c", points)
        for payload_filter in (
            {"x": {"gte": 0.1, "lte": 0.2}},
            {"x": {"gte": 0.5}},
            {"x": {"lte": -1e300}},
            {"y": {"gte": 0.4}, "x": {"gte": 0.99}},
        ):
            expected = _expected(points, payload_filter)
            assert expected
            found = store.search("c", [1.0, 0.0], limit=6000, payload_filter=payload_filter)
            assert sorted(_ids(found)) == expected


def test_numpy_scalars_use_the_columns_and_the_index(monkeypatch):
    monkeypatch.setattr(memory, "_INDEX_TAIL_MIN", 64)
    rng = np.random.default_rng(11)
    positions = rng.random((2000, 3))
    stamps = rng.integers(0, 10_000, size=2000)
    points = [
        {
            "id": i,
            "vector": [1.0, float(i % 7)],
            "payload": {
                "x": positions[i, 0],
                "y": positions[i, 1],
                "z": positions[i, 2],
                "timestamp_ms": stamps[i],
                "scene_id": np.str_(f"s{i % 5}"),
            },
        }
        for i in range(2000)
    ]
    assert type(points[0]["payload"]["x"]) is np.float64
    assert type(points[0]["payload"]["timestamp_ms"]) is np.int64
    store = _store()
    for at in range(0, 2000, 100):
        store.upsert("c", points[at : at + 100])
    plain = {axis: {"gte": 0.25, "lte": 0.5} for axis in "xyz"}
    numpy_bounds = {axis: {"gte": np.float64(0.25), "lte": np.float64(0.5)} for axis in "xyz"} | {
        "timestamp_ms": {"gte": np.int64(100), "lt": np.int64(9000)}
    }
    for payload_filter in (plain, numpy_bounds, {"scene_id": "s3"}, {"scene_id": np.str_("s3")}):
        expected = _expected(points, payload_filter)
        assert expected
        found = store.search("c", [1.0, 0.0], limit=3000, payload_filter=payload_filter)
        assert sorted(_ids(found)) == expected
        stats = store.last_search_stats
        assert stats is not None
        assert stats["index"] != "none" and stats["rows_scanned"] < 1000, payload_filter
    for scene in ("s0", "s4"):
        ordered = sorted(
            (p for p in points if p["payload"]["scene_id"] == scene),
            key=lambda p: p["payload"]["timestamp_ms"],
        )
        assert store.latest_point_id("c", {"scene_id": scene}) == ordered[-1]["id"]
    low, high = store.payload_value_range("c", "timestamp_ms")
    assert (low, high) == (stamps.min(), stamps.max())


def test_float32_payload_values_keep_numpy_comparison_semantics():
    # A float32 payload value compares in float32 against Python numbers, which
    # a float64 column cannot reproduce: such rows must go to the reference matcher.
    store = _store()
    points = [
        {"id": i, "vector": [1.0, 0.0], "payload": {"x": np.float32(i / 10)}} for i in range(200)
    ]
    store.upsert("c", points)
    for payload_filter in ({"x": {"lte": 0.1}}, {"x": {"gt": 0.3, "lt": 0.7}}, {"x": 0.3}):
        expected = _expected(points, payload_filter)
        assert _ids(store.scroll("c", payload_filter, limit=1000)) == expected


# ------------------------------------------------------------------
# Payloads that are not dicts, ids that change type
# ------------------------------------------------------------------


@pytest.mark.parametrize("bad_payload", [None, [1, 2]])
def test_non_dict_payload_is_stored_without_corrupting_the_collection(bad_payload):
    store = _store()
    store.upsert("c", [{"id": "a", "vector": [1.0, 0.0], "payload": {"k": "a", "x": 0.1}}])
    store.upsert("c", [{"id": "bad", "vector": [0.0, 1.0], "payload": bad_payload}])
    store.upsert("c", [{"id": "b", "vector": [0.5, 0.5], "payload": {"k": "b", "x": 0.9}}])
    assert store.collection_count("c") == 3
    assert store.retrieve("c", ["a", "bad", "b"]) == [
        {"id": "a", "vector": [1.0, 0.0], "payload": {"k": "a", "x": 0.1}},
        {"id": "bad", "vector": [0.0, 1.0], "payload": bad_payload},
        {"id": "b", "vector": [0.5, 0.5], "payload": {"k": "b", "x": 0.9}},
    ]
    assert _ids(store.scroll("c", limit=10)) == ["a", "bad", "b"]
    assert _ids(store.search("c", [0.0, 1.0], limit=10)) == ["bad", "b", "a"]
    # A filter reaches the odd payload exactly as the reference matcher does.
    for payload_filter in ({"k": "a"}, {"x": {"gte": 0.0}}):
        with pytest.raises(AttributeError):
            store.search("c", [1.0, 0.0], limit=10, payload_filter=payload_filter)
    assert _ids(store.scroll("c", {"x": {"gte": 0.0}}, limit=1)) == ["a"]
    with pytest.raises(AttributeError):
        store.set_payload("c", "bad", {"x": 0.5})
    # Overwriting with a dict, and back, keeps every structure in step.
    store.upsert("c", [{"id": "bad", "vector": [0.0, 1.0], "payload": {"k": "c", "x": 0.5}}])
    assert _ids(store.scroll("c", {"x": {"gte": 0.4}}, limit=10)) == ["bad", "b"]
    store.upsert("c", [{"id": "a", "vector": [1.0, 0.0], "payload": bad_payload}])
    assert store.delete_points("c", ["a"]) == 1
    assert _ids(store.search("c", [1.0, 0.0], limit=10, payload_filter={"x": {"lte": 0.6}})) == [
        "bad"
    ]


def test_non_dict_payloads_in_a_bulk_upsert():
    store = _store()
    points = [
        {"id": i, "vector": [1.0, float(i)], "payload": None if i % 5 == 0 else {"x": i / 40}}
        for i in range(40)
    ]
    store.upsert("c", points)
    assert [hit["payload"] for hit in store.scroll("c", limit=100)] == [
        p["payload"] for p in points
    ]
    assert store.delete_points("c", [i for i in range(40) if i % 5 == 0]) == 8
    assert _ids(store.scroll("c", {"x": {"gte": 0.5}}, limit=100)) == [
        i for i in range(40) if i % 5 and i / 40 >= 0.5
    ]


def test_set_payload_accepts_pairs_like_dict_update():
    store = _store()
    store.upsert("c", [{"id": "a", "vector": [1.0, 0.0], "payload": {"x": 0.1, "scene_id": "s"}}])
    store.search("c", [1.0, 0.0], payload_filter={"x": {"gte": 0.0}})  # columns derived
    store.set_payload("c", "a", [("x", 0.9), ("scene_id", "t")])
    assert _ids(store.scroll("c", {"x": {"gte": 0.5}}, limit=10)) == ["a"]
    assert _ids(store.scroll("c", {"scene_id": "t"}, limit=10)) == ["a"]
    # dict.update applies the pairs before a malformed one, then raises.
    with pytest.raises(TypeError):
        store.set_payload("c", "a", [("x", 0.2), 5])
    assert store.retrieve("c", ["a"])[0]["payload"]["x"] == 0.2
    assert _ids(store.scroll("c", {"x": {"lte": 0.3}}, limit=10)) == ["a"]


def test_overwrite_returns_the_id_object_written_last():
    store = _store()
    store.upsert("c", [{"id": 1, "vector": [1.0, 0.0], "payload": {}}])
    store.upsert("c", [{"id": 1.0, "vector": [1.0, 0.0], "payload": {}}])
    store.upsert(
        "c",
        [
            {"id": 2, "vector": [1.0, 0.0], "payload": {"v": 1}},
            {"id": 2.0, "vector": [1.0, 0.0], "payload": {"v": 2}},
        ],
    )
    hits = store.scroll("c", limit=10)
    assert [(type(hit["id"]), hit["id"]) for hit in hits] == [(float, 1.0), (float, 2.0)]
    assert hits[1]["payload"] == {"v": 2}
    (col,) = store._collections.values()
    assert [(type(key), key) for key in col.points] == [(int, 1), (int, 2)]


# ------------------------------------------------------------------
# Scroll
# ------------------------------------------------------------------


@pytest.mark.parametrize("key", ["x", "serial"])
@pytest.mark.parametrize("count", [2, 100, 9000])
def test_unordered_scroll_stops_at_the_limit(key, count):
    store = _store()
    points = [{"id": i, "vector": [1.0, 0.0], "payload": {key: 0.5}} for i in range(count)]
    points[count // 2]["payload"][key] = "oops"  # not comparable with a number
    store.upsert("c", points)
    payload_filter = {key: {"gte": 0.1}}
    assert _ids(store.scroll("c", payload_filter, limit=1)) == [0]
    assert _ids(store.scroll("c", payload_filter, limit=0)) == [0]
    assert _ids(store.scroll("c", payload_filter, limit=count // 2)) == list(range(count // 2))
    # Reaching the row raises, as one reference matcher call per point does.
    with pytest.raises(TypeError):
        store.scroll("c", payload_filter, limit=count // 2 + 1)


# ------------------------------------------------------------------
# Ranking
# ------------------------------------------------------------------


@pytest.mark.parametrize("distance", ["cosine", "dot", "euclidean"])
@pytest.mark.parametrize("scale", [1e-30, 1e-25, 1e-23, 1.0, 1e19, 1e20, 1e30])
def test_top_k_is_exact_at_any_vector_magnitude(distance, scale):
    rng = np.random.default_rng(7)
    vectors = rng.standard_normal((500, 8)) * scale
    query = vectors[7] * 1.0001
    store = _store(8, distance)
    store.upsert("c", [{"id": i, "vector": vectors[i].tolist(), "payload": {}} for i in range(500)])
    hits = store.search("c", query.tolist(), limit=5)
    want = _reference_scores(distance, vectors, query, 5)
    assert [hit["score"] for hit in hits] == pytest.approx(want.tolist(), rel=1e-6, abs=0.0)


@pytest.mark.parametrize(("offset", "spread"), [(1.0, 1e-9), (1000.0, 1e-5), (1.0, 1e-4)])
@pytest.mark.parametrize("distance", ["euclidean", "cosine", "dot"])
def test_top_k_is_exact_in_tight_clusters(distance, offset, spread):
    rng = np.random.default_rng(9)
    base = rng.standard_normal(8) + offset
    vectors = base + spread * rng.standard_normal((2000, 8))
    query = base + spread * rng.standard_normal(8)
    store = _store(8, distance)
    store.upsert(
        "c", [{"id": i, "vector": vectors[i].tolist(), "payload": {}} for i in range(2000)]
    )
    hits = store.search("c", query.tolist(), limit=10)
    want = _reference_scores(distance, vectors, query, 10)
    assert [hit["score"] for hit in hits] == pytest.approx(want.tolist(), rel=1e-6, abs=0.0)


@pytest.mark.parametrize("distance", ["cosine", "dot", "euclidean"])
def test_equal_scores_come_back_in_insertion_order(distance):
    store = _store(4, distance)
    store.upsert(
        "c",
        [
            {"id": i, "vector": [0.3, 0.1, 0.2, 0.4], "payload": {"x": (i % 10) / 10}}
            for i in range(5000)
        ],
    )
    query = [0.1, 0.9, 0.3, 0.2]
    assert _ids(store.search("c", query, limit=5)) == [0, 1, 2, 3, 4]
    flt = {"x": {"gte": 0.25}}
    assert _ids(store.search("c", query, limit=4, payload_filter=flt)) == [3, 4, 5, 6]


@pytest.mark.parametrize("distance", ["cosine", "dot", "euclidean"])
def test_top_k_over_a_large_unfiltered_scan(distance):
    rng = np.random.default_rng(21)
    vectors = rng.standard_normal((70_000, 4))
    vectors[100] = 0.0
    store = _store(4, distance)
    store.upsert(
        "c",
        [
            {"id": i, "vector": row, "payload": {"x": i % 3}}
            for i, row in enumerate(vectors.tolist())
        ],
    )
    for limit in (1, 10, 300):
        query = rng.standard_normal(4)
        hits = store.search("c", query.tolist(), limit=limit)
        want = _reference_scores(distance, vectors, query, limit)
        assert [hit["score"] for hit in hits] == pytest.approx(want.tolist(), rel=1e-9, abs=1e-12)
        some = store.search("c", query.tolist(), limit=limit, payload_filter={"x": 1})
        want = _reference_scores(distance, vectors[1::3], query, limit)
        assert [hit["score"] for hit in some] == pytest.approx(want.tolist(), rel=1e-9, abs=1e-12)


# ------------------------------------------------------------------
# Upkeep: compaction, index folding, growth, copies
# ------------------------------------------------------------------


@pytest.mark.parametrize("spatial", ["morton", "grid", "mask"])
def test_compaction_moves_rows_in_place_and_keeps_indexes_exact(monkeypatch, spatial):
    monkeypatch.setattr(memory, "_SPATIAL_INDEX", spatial)
    monkeypatch.setattr(memory, "_INDEX_TAIL_MIN", 32)
    monkeypatch.setattr(memory, "_COMPACT_MIN_DEAD", 8)
    monkeypatch.setattr(memory, "_COMPACT_CHUNK_BYTES", 1, raising=False)  # one row per step
    rng = np.random.default_rng(4)
    store = _store(3, "dot")
    ref: dict[int, dict] = {}
    serial = 0
    box = {"x": {"gte": 0.2, "lte": 0.6}, "y": {"gte": 0.1, "lte": 0.8}}
    for step in range(60):
        batch = []
        for _ in range(40):
            point = {
                "id": serial,
                "vector": [float(v) for v in rng.integers(-5, 6, size=3)],
                "payload": {
                    "x": float(rng.random()),
                    "y": float(rng.random()),
                    "z": 0.5,
                    "scene_id": f"s{serial % 6}",
                    "timestamp_ms": int(rng.integers(0, 1000)),
                },
            }
            serial += 1
            batch.append(point)
            ref[point["id"]] = point
        store.upsert("c", copy.deepcopy(batch))
        if step % 3 == 0:  # move a few rows, so dirty rows cross a compaction
            for pid in rng.choice(list(ref), size=5, replace=False).tolist():
                ref[pid]["payload"]["x"] = float(rng.random())
                store.set_payload("c", pid, {"x": ref[pid]["payload"]["x"]})
        doomed = rng.choice(list(ref), size=min(len(ref) - 1, 25), replace=False).tolist()
        assert store.delete_points("c", doomed) == len(doomed)
        for pid in doomed:
            del ref[pid]
        live = list(ref.values())
        assert _ids(store.scroll("c", limit=10**6)) == [p["id"] for p in live]
        assert store.retrieve("c", list(ref)) == live
        for payload_filter in (box, {"scene_id": "s2"}, box | {"scene_id": "s4"}):
            expected = _expected(live, payload_filter)
            found = store.search("c", [1.0, 2.0, 3.0], limit=10**6, payload_filter=payload_filter)
            assert sorted(_ids(found)) == expected
            ordered = sorted(
                (p for p in live if p["id"] in set(expected)),
                key=lambda p: p["payload"]["timestamp_ms"],
            )
            latest = store.latest_point_id("c", payload_filter)
            assert latest == (ordered[-1]["id"] if ordered else None)


def test_compaction_that_shrinks_the_string_dictionary_keeps_equality_lookups(monkeypatch):
    monkeypatch.setattr(memory, "_INDEX_TAIL_MIN", 64)
    store = _store()
    points = [
        {
            "id": i,
            "vector": [1.0, float(i % 9)],
            "payload": {"scene_id": f"keep{i % 3}" if i % 4 == 0 else f"once{i}"},
        }
        for i in range(6000)
    ]
    for at in range(0, 6000, 500):
        store.upsert("c", points[at : at + 500])
    (col,) = store._collections.values()
    assert col.eq_runs["scene_id"].built_n and len(col.columns["scene_id"].code_of) > 4000
    assert store.delete_points("c", [p["id"] for p in points if p["id"] % 4]) == 4500
    assert col.dead == 0 and len(col.columns["scene_id"].code_of) == 3  # compacted, re-coded
    store.upsert("c", [{"id": 6000 + i, "vector": [1.0, 0.0], "payload": {}} for i in range(200)])
    for scene in ("keep0", "keep1", "keep2", "once5"):
        expected = [
            p["id"] for p in points if p["id"] % 4 == 0 and p["payload"]["scene_id"] == scene
        ]
        found = store.search("c", [1.0, 1.0], limit=6000, payload_filter={"scene_id": scene})
        assert sorted(_ids(found)) == expected
        assert store.latest_point_id("c", {"scene_id": scene}, order_by="ghost") == (
            expected[-1] if expected else None
        )
    stats = store.last_search_stats
    assert stats is not None and stats["index"] == "eq:scene_id"


def test_set_payload_folds_moved_rows_into_the_index(monkeypatch):
    monkeypatch.setattr(memory, "_INDEX_TAIL_MIN", 64)
    rng = np.random.default_rng(2)
    store = _store()
    points = [
        {
            "id": i,
            "vector": [1.0, 0.0],
            "payload": {"x": float(rng.random()), "y": 0.5, "z": 0.5, "scene_id": f"s{i % 50}"},
        }
        for i in range(4000)
    ]
    store.upsert("c", points)
    for point in points[:1500]:
        point["payload"]["x"] = float(rng.random())
        point["payload"]["scene_id"] = f"s{int(rng.integers(0, 50))}"
        store.set_payload(
            "c", point["id"], {"x": point["payload"]["x"], "scene_id": point["payload"]["scene_id"]}
        )
    (col,) = store._collections.values()
    assert len(col.spatial.run.dirty) <= 65
    assert len(col.eq_runs["scene_id"].dirty) <= 65
    for payload_filter in ({"x": {"gte": 0.30, "lte": 0.32}}, {"scene_id": "s7"}):
        expected = _expected(points, payload_filter)
        found = store.search("c", [1.0, 0.0], limit=5000, payload_filter=payload_filter)
        assert sorted(_ids(found)) == expected
        stats = store.last_search_stats
        assert stats is not None and stats["index"] != "none"
        assert stats["rows_scanned"] < 1000


def test_latest_point_id_tracks_every_kind_of_write(monkeypatch):
    monkeypatch.setattr(memory, "_COMPACT_MIN_DEAD", 8)
    monkeypatch.setattr(memory, "_INDEX_TAIL_MIN", 16)
    rng = np.random.default_rng(6)
    store = _store()
    ref: dict[int, dict] = {}
    serial = 0
    scenes = ["s0", "s1", "s2"]
    odd = [None, "late", 2**60, 3.5]

    def check() -> None:
        for scene in [*scenes, "nowhere"]:
            for payload_filter in (
                {"scene_id": scene},
                {"scene_id": scene, "timestamp_ms": {"lt": int(rng.integers(0, 120))}},
                {"scene_id": scene, "timestamp_ms": {"lt": 50.5}},
                {"scene_id": scene, "timestamp_ms": {"lte": 50}},
            ):
                try:  # the ordered scroll: filter every point, then a stable sort
                    rows = [p for p in ref.values() if _matches(p, payload_filter)]
                    rows.sort(key=lambda p: p.get("timestamp_ms", 0))
                except TypeError:
                    with pytest.raises(TypeError):
                        store.latest_point_id("c", payload_filter)
                    continue
                expected = rows[-1]["id"] if rows else None
                assert store.latest_point_id("c", payload_filter) == expected, payload_filter

    for step in range(400):
        roll = rng.random()
        if roll < 0.55 or len(ref) < 5:
            batch = []
            for _ in range(int(rng.integers(1, 4))):
                payload = {
                    "id": serial,
                    "scene_id": scenes[int(rng.integers(0, 3))],
                    "timestamp_ms": int(rng.integers(0, 100)),
                }
                if step > 250 and rng.random() < 0.03:
                    payload["timestamp_ms"] = odd[int(rng.integers(0, len(odd)))]
                elif rng.random() < 0.03:
                    del payload["timestamp_ms"]
                ref[serial] = payload
                batch.append({"id": serial, "vector": [1.0, 0.0], "payload": dict(payload)})
                serial += 1
            store.upsert("c", batch)
        elif roll < 0.7:
            pid = list(ref)[int(rng.integers(0, len(ref)))]
            patch: dict[str, Any] = (
                {"timestamp_ms": int(rng.integers(0, 120))}
                if rng.random() < 0.6
                else {"scene_id": scenes[int(rng.integers(0, 3))], "note": step}
            )
            ref[pid].update(patch)
            store.set_payload("c", pid, patch)
        elif roll < 0.8:
            pid = list(ref)[int(rng.integers(0, len(ref)))]
            payload = {
                "id": pid,
                "scene_id": scenes[int(rng.integers(0, 3))],
                "timestamp_ms": int(rng.integers(0, 120)),
            }
            ref[pid] = payload
            store.upsert("c", [{"id": pid, "vector": [0.0, 1.0], "payload": dict(payload)}])
        else:
            doomed = [list(ref)[int(i)] for i in rng.integers(0, len(ref), size=3)]
            store.delete_points("c", doomed)
            for pid in doomed:
                ref.pop(pid, None)
        check()


def test_small_collections_do_not_reserve_many_rows():
    store = MemoryStore()
    for name in ("a", "b"):
        store.create_collection(name, 1408)
    store.upsert("a", [{"id": 1, "vector": [0.5] * 1408, "payload": {}}])
    col = store._collections["a"]
    assert col.exact.nbytes + col.vecs.nbytes <= 4 * 1408 * 12
    for i in range(2, 300):
        store.upsert("a", [{"id": i, "vector": [float(i)] * 1408, "payload": {}}])
    assert col.capacity < 2 * 300
    assert store.retrieve("a", [299])[0]["vector"] == [299.0] * 1408


def test_store_can_be_deep_copied_and_pickled():
    store = _store()
    store.upsert(
        "c",
        [
            {"id": i, "vector": [1.0, float(i)], "payload": {"x": i / 10, "scene_id": "s"}}
            for i in range(10)
        ],
    )
    flt = {"x": {"gte": 0.35}}
    before = store.search("c", [1.0, 1.0], limit=5, payload_filter=flt)
    for clone in (copy.deepcopy(store), pickle.loads(pickle.dumps(store))):
        assert clone.search("c", [1.0, 1.0], limit=5, payload_filter=flt) == before
        clone.upsert("c", [{"id": 99, "vector": [1.0, 1.0], "payload": {"x": 0.99}}])
        clone.delete_points("c", [9])
        assert clone.collection_count("c") == 10
        (col,) = clone._collections.values()
        assert col.points[99].vector == [1.0, 1.0]
    assert store.collection_count("c") == 10
    assert store.search("c", [1.0, 1.0], limit=5, payload_filter=flt) == before
