"""Index, deferred-derivation and concurrency paths of the columnar ``MemoryStore``.

The oracle in ``test_memory_store_oracle.py`` pins the observable behaviour;
this module lowers the internal thresholds so that small random workloads
cross every internal path (sorted-run merges, dirty rows, domain rebuilds,
compaction, pending rows) under each spatial index option, and pins the new
``latest_point_id`` helper against the ordered scroll it replaces.
"""

from __future__ import annotations

import copy
import math
import threading
from typing import Any

import numpy as np
import pytest

from loci.backends import memory
from loci.backends.memory import MemoryStore, _matches

SCENES = ["", "kitchen", "hall", "lab", None, 7]
# Values a numeric column cannot hold as a plain float64, none of which makes
# a comparison raise.
ODD = [None, True, 2**60, -(2**70), math.nan, math.inf]


@pytest.fixture(params=["morton", "grid", "mask"])
def small_thresholds(request, monkeypatch):
    monkeypatch.setattr(memory, "_SPATIAL_INDEX", request.param)
    monkeypatch.setattr(memory, "_INDEX_TAIL_MIN", 16)
    monkeypatch.setattr(memory, "_INDEX_MAX_FRACTION", 1.0)
    monkeypatch.setattr(memory, "_COMPACT_MIN_DEAD", 8)
    monkeypatch.setattr(memory, "_SYNC_MAX_PENDING", 5)
    monkeypatch.setattr(memory, "_SCROLL_CHUNK", 8)
    return request.param


def _payload(rng: np.random.Generator, wide: bool) -> dict[str, Any]:
    span = 40.0 if wide else 1.0
    payload: dict[str, Any] = {
        "x": float(rng.integers(0, 17)) / 16 * span,
        "y": float(rng.random()) * span - (span - 1.0) / 2,
        "z": float(rng.integers(0, 5)) / 4,
        "timestamp_ms": int(rng.integers(0, 50)),
        "scene_id": SCENES[int(rng.integers(0, len(SCENES)))],
        "hilbert_r4": int(rng.integers(0, 30)),
        "metadata": {"k": int(rng.integers(0, 3))},
    }
    for key in ("x", "y", "z", "timestamp_ms", "hilbert_r4"):
        roll = rng.random()
        if roll < 0.04:
            del payload[key]
        elif roll < 0.08:
            payload[key] = ODD[int(rng.integers(0, len(ODD)))]
    return payload


def _filter(rng: np.random.Generator) -> dict[str, Any] | None:
    payload_filter: dict[str, Any] = {}
    if rng.random() < 0.8:
        for axis in ("x", "y", "z"):
            if rng.random() < 0.7:
                a, b = sorted(float(v) for v in rng.integers(-2, 19, size=2) / 16)
                op_lo = "gte" if rng.random() < 0.8 else "gt"
                op_hi = "lte" if rng.random() < 0.8 else "lt"
                payload_filter[axis] = {op_lo: a, op_hi: b}
    if rng.random() < 0.3:
        low = int(rng.integers(0, 50))
        payload_filter["timestamp_ms"] = {"gte": low, "lte": low + int(rng.integers(0, 30))}
    if rng.random() < 0.3:
        payload_filter["scene_id"] = (
            SCENES[int(rng.integers(0, 4))]
            if rng.random() < 0.5
            else {"any": [SCENES[int(i)] for i in rng.integers(0, len(SCENES), size=3)]}
        )
    if rng.random() < 0.3:
        payload_filter["hilbert_r4"] = {"any": [int(v) for v in rng.integers(0, 30, size=12)]}
    if rng.random() < 0.1:
        payload_filter["metadata"] = {"k": 1}
    return payload_filter or None


def _safe_matches(payload: dict, payload_filter: dict | None) -> bool | None:
    if not payload_filter:
        return True
    try:
        return _matches(payload, payload_filter)
    except TypeError:
        return None  # mixed-type comparison: not pinned


def _check(store: MemoryStore, ref: dict[str, tuple[list[float], dict]], rng) -> None:
    assert store.collection_count("c") == len(ref)
    dump = store.scroll("c", limit=len(ref) + 5)
    assert [hit["id"] for hit in dump] == list(ref)
    for hit in dump[:: max(1, len(dump) // 7)]:
        assert hit["payload"] == ref[hit["id"]][1]
        assert hit["vector"] == ref[hit["id"]][0]
    for _ in range(6):
        payload_filter = _filter(rng)
        verdicts = {
            pid: _safe_matches(payload, payload_filter) for pid, (_, payload) in ref.items()
        }
        if any(verdict is None for verdict in verdicts.values()):
            continue
        expected = [pid for pid, verdict in verdicts.items() if verdict]
        query = [float(v) for v in rng.integers(-3, 4, size=3)]
        hits = store.search("c", query, limit=len(ref) + 1, payload_filter=payload_filter)
        assert sorted(hit["id"] for hit in hits) == sorted(expected), payload_filter
        scores = {pid: float(np.dot(ref[pid][0], query)) for pid in expected}
        assert [hit["score"] for hit in hits] == pytest.approx(
            sorted(scores.values(), reverse=True), abs=1e-9
        )
        top = store.search("c", query, limit=3, payload_filter=payload_filter)
        assert [hit["score"] for hit in top] == pytest.approx(
            sorted(scores.values(), reverse=True)[:3], abs=1e-9
        )
        assert [h["id"] for h in store.scroll("c", payload_filter, limit=len(ref) + 1)] == expected
        assert [h["id"] for h in store.scroll("c", payload_filter, limit=2)] == expected[:2]
        try:
            ordered = sorted(expected, key=lambda pid: ref[pid][1].get("timestamp_ms", 0))
        except TypeError:
            with pytest.raises(TypeError):
                store.latest_point_id("c", payload_filter, order_by="timestamp_ms")
            continue
        got = store.scroll("c", payload_filter, limit=len(ref) + 1, order_by="timestamp_ms")
        assert [hit["id"] for hit in got] == ordered
        latest = store.latest_point_id("c", payload_filter, order_by="timestamp_ms")
        assert latest == (ordered[-1] if ordered else None)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_workload_matches_reference(small_thresholds, seed):
    rng = np.random.default_rng(seed)
    store = MemoryStore()
    store.create_collection("c", 3, "dot")
    ref: dict[str, tuple[list[float], dict]] = {}
    serial = 0
    for step in range(260):
        wide = step > 150  # later rows leave the unit cube: the index domain grows
        roll = rng.random()
        if roll < 0.45 or len(ref) < 20:
            points = []
            for _ in range(int(rng.integers(1, 14))):
                if ref and rng.random() < 0.25:
                    pid = list(ref)[int(rng.integers(0, len(ref)))]
                else:
                    pid, serial = f"p{serial}", serial + 1
                vector = [float(v) for v in rng.integers(-4, 5, size=3)]
                points.append({"id": pid, "vector": vector, "payload": _payload(rng, wide)})
            store.upsert("c", copy.deepcopy(points))
            for point in points:
                ref[point["id"]] = (point["vector"], point["payload"])
        elif roll < 0.65:
            pid = list(ref)[int(rng.integers(0, len(ref)))]
            patch = {
                key: value
                for key, value in _payload(rng, wide).items()
                if rng.random() < 0.4 and key != "metadata"
            }
            patch["next_state_id"] = f"n{step}"
            store.set_payload("c", pid, patch)
            ref[pid][1].update(copy.deepcopy(patch))
        elif roll < 0.85:
            ids = [list(ref)[int(i)] for i in rng.integers(0, len(ref), size=6)] + ["ghost"]
            assert store.delete_points("c", ids) == len(set(ids) & set(ref))
            for pid in ids:
                ref.pop(pid, None)
        else:
            low = int(rng.integers(0, 45))
            doomed = []
            try:
                for pid, (_, payload) in ref.items():
                    value = payload.get("timestamp_ms")
                    if value is not None and low <= value < low + 3:
                        doomed.append(pid)
            except TypeError:
                with pytest.raises(TypeError):
                    store.delete_points_in_time_range("c", low, low + 3)
            else:
                assert store.delete_points_in_time_range("c", low, low + 3) == len(doomed)
                for pid in doomed:
                    del ref[pid]
        if step % 4 == 0:
            _check(store, ref, rng)
    _check(store, ref, rng)
    store.search("c", [1.0, 0.0, 0.0], limit=5, payload_filter={"z": {"gte": 0.5}})
    stats = store.last_search_stats
    assert stats is not None and stats["rows_total"] == len(ref)
    assert stats["rows_scanned"] >= stats["matched"]


def test_index_is_used_and_exact_on_a_clustered_collection(small_thresholds):
    rng = np.random.default_rng(5)
    store = MemoryStore()
    store.create_collection("c", 2, "cosine")
    points = [
        {
            "id": f"p{i}",
            "vector": [float(v) for v in rng.random(2) + 0.1],
            "payload": {
                "x": float(rng.random()),
                "y": float(rng.random()),
                "z": float(rng.random()),
                "scene_id": f"s{i % 40}",
            },
        }
        for i in range(600)
    ]
    for at in range(0, 600, 50):
        store.upsert("c", points[at : at + 50])
    box = {axis: {"gte": 0.25, "lte": 0.5} for axis in "xyz"}
    expected = sorted(p["id"] for p in points if _matches(p["payload"], box))
    hits = store.search("c", [1.0, 1.0], limit=600, payload_filter=box)
    assert sorted(hit["id"] for hit in hits) == expected
    stats = store.last_search_stats
    assert stats is not None
    if small_thresholds == "mask":
        assert stats["index"] == "none" and stats["rows_scanned"] == 600
    else:
        assert stats["index"] == small_thresholds
        assert len(expected) <= stats["rows_scanned"] < 600
    by_scene = store.search("c", [1.0, 1.0], limit=600, payload_filter={"scene_id": "s7"})
    assert sorted(h["id"] for h in by_scene) == sorted(f"p{i}" for i in range(7, 600, 40))
    assert store.last_search_stats["index"] == "eq:scene_id"
    assert store.last_search_stats["rows_scanned"] < 600


def test_latest_point_id_is_the_last_row_of_the_ordered_scroll():
    store = MemoryStore()
    store.create_collection("c", 2)
    assert store.latest_point_id("nope", None) is None
    assert store.latest_point_id("c", None) is None
    rows = [
        ("a", {"scene_id": "s", "timestamp_ms": 30}),
        ("b", {"scene_id": "s", "timestamp_ms": 50}),
        ("c", {"scene_id": "t", "timestamp_ms": 99}),
        ("d", {"scene_id": "s", "timestamp_ms": 50.0}),  # tie: the later row wins
        ("e", {"scene_id": "s", "timestamp_ms": 10}),  # out of order
        ("f", {"scene_id": "s"}),  # missing: sorts as 0
    ]
    store.upsert("c", [{"id": i, "vector": [1.0, 0.0], "payload": p} for i, p in rows])

    def both(payload_filter: dict | None, order_by: str = "timestamp_ms") -> Any:
        scrolled = store.scroll("c", payload_filter, limit=100, order_by=order_by)
        latest = store.latest_point_id("c", payload_filter, order_by=order_by)
        assert latest == (scrolled[-1]["id"] if scrolled else None)
        return latest

    assert both(None) == "c"
    assert both({"scene_id": "s"}) == "d"
    assert both({"scene_id": "s", "timestamp_ms": {"lt": 50}}) == "a"
    assert both({"scene_id": "s", "timestamp_ms": {"lt": 10}}) is None
    assert both({"scene_id": "nowhere"}) is None
    assert both({"scene_id": "s"}, order_by="ghost") == "f"  # all equal: last inserted
    # An overwrite keeps its row: "b" ties with "d" again but sits before it.
    store.upsert("c", [{"id": "b", "vector": [1.0, 0.0], "payload": rows[1][1]}])
    assert both({"scene_id": "s"}) == "d"
    store.set_payload("c", "e", {"timestamp_ms": 77})
    assert both({"scene_id": "s"}) == "e"
    store.delete_points("c", ["e", "d"])
    assert both({"scene_id": "s"}) == "b"
    # Only missing keys sort as 0; an explicit None raises exactly like the scroll.
    store.set_payload("c", "a", {"timestamp_ms": None})
    with pytest.raises(TypeError):
        store.scroll("c", {"scene_id": "s"}, limit=100, order_by="timestamp_ms")
    with pytest.raises(TypeError):
        store.latest_point_id("c", {"scene_id": "s"}, order_by="timestamp_ms")


def test_points_view_is_a_read_only_mapping_in_insertion_order():
    store = MemoryStore()
    store.create_collection("c", 2)
    store.upsert(
        "c",
        [
            {"id": "a", "vector": [1.0, 2.0], "payload": {"x": 1}},
            {"id": "b", "vector": [3.0, 4.0], "payload": {"x": 2}},
        ],
    )
    store.delete_points("c", ["a"])
    store.upsert("c", [{"id": "z", "vector": [5.0, 6.0], "payload": {"x": 3}}])
    (col,) = store._collections.values()
    assert set(store._collections) == {"c"}
    assert list(col.points) == ["b", "z"] and len(col.points) == 2
    assert [(p.id, p.vector, p.payload) for p in col.points.values()] == [
        ("b", [3.0, 4.0], {"x": 2}),
        ("z", [5.0, 6.0], {"x": 3}),
    ]
    assert "a" not in col.points and col.points["z"].payload["x"] == 3


def test_concurrent_readers_and_one_writer(monkeypatch):
    monkeypatch.setattr(memory, "_INDEX_TAIL_MIN", 64)
    monkeypatch.setattr(memory, "_COMPACT_MIN_DEAD", 16)
    store = MemoryStore()
    store.create_collection("c", 8)
    rng = np.random.default_rng(0)
    stop = threading.Event()
    errors: list[BaseException] = []
    box = {"x": {"gte": 0.2, "lte": 0.7}, "y": {"gte": 0.1, "lte": 0.9}}

    def point(i: int) -> dict:
        return {
            "id": f"p{i}",
            "vector": rng.random(8).tolist(),
            "payload": {"x": (i % 97) / 97, "y": (i % 89) / 89, "z": 0.5, "timestamp_ms": i},
        }

    def reader() -> None:
        try:
            while not stop.is_set():
                for hit in store.search("c", [1.0] * 8, limit=20, payload_filter=box):
                    assert _matches(hit["payload"], box)
                    assert len(hit["vector"]) == 8
                ordered = store.scroll("c", box, limit=50, order_by="timestamp_ms")
                stamps = [hit["payload"]["timestamp_ms"] for hit in ordered]
                assert stamps == sorted(stamps)
                store.payload_value_range("c", "timestamp_ms")
        except BaseException as exc:  # noqa: BLE001 - reported by the main thread
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for thread in threads:
        thread.start()
    try:
        for at in range(0, 6000, 40):
            store.upsert("c", [point(i) for i in range(at, at + 40)])
            if at % 400 == 0 and at:
                store.delete_points_in_time_range("c", at - 400, at - 150)
            store.set_payload("c", f"p{at}", {"x": 0.5})
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    assert not errors, errors[:1]
    assert store.collection_count("c") == len(store.scroll("c", limit=10_000))
