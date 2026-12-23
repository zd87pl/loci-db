"""Regression tests for the perf/spatial-query-scale review fixes."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from loci import _insert_links as links
from loci._query_plan import box_fraction
from loci.backends.memory import MemoryStore, _matches, _morton3, _morton_cover
from loci.local_client import LocalLociClient, _conjoin_filter
from loci.retrieval.novelty import NoveltyCalibrator
from loci.retrieval.similarity import clamped_cosine as _clamped_cosine
from loci.schema import WorldState
from loci.spatial.filtering import exact_payload_match
from loci.spatial.hilbert import HilbertIndex, SpatialBounds
from loci.temporal.consolidation import ConsolidationPolicy, _clamp01
from loci.temporal.decay import apply_decay
from loci.temporal.sharding import epoch_id


def test_negative_cosine_decay_does_not_rank_older_hits_higher() -> None:
    results = [
        {"id": "fresh", "score": -0.5, "timestamp_ms": 1_000_000},
        {"id": "old", "score": -0.5, "timestamp_ms": 0},
    ]
    apply_decay(results, now_ms=1_000_000, lambda_=math.log(2) / 1_000_000, distance="cosine")
    assert [row["id"] for row in results] == ["fresh", "old"]
    assert results[0]["decayed_score"] > results[1]["decayed_score"]


def test_positive_cosine_decay_keeps_the_documented_product() -> None:
    results = [{"score": 0.8, "timestamp_ms": 0}]
    apply_decay(results, now_ms=1000, lambda_=1e-3, distance="cosine")
    assert results[0]["decayed_score"] == pytest.approx(0.8 * math.exp(-1.0))


def test_nan_helpers_do_not_expand_to_the_full_range() -> None:
    nan = float("nan")
    assert (
        box_fraction(
            SpatialBounds(x_min=nan, x_max=nan, y_min=0.0, y_max=1.0, z_min=0.0, z_max=1.0)
        )
        == 0.0
    )
    index = HilbertIndex(resolutions=[4])
    bounds = SpatialBounds(x_min=nan, x_max=0.5, y_min=0.0, y_max=1.0, z_min=0.0, z_max=1.0)
    assert index.cover_is_empty(bounds) is True
    assert index.query_buckets(bounds) == []
    assert _clamped_cosine([nan, 0.0], [1.0, 0.0]) == 0.0
    assert NoveltyCalibrator(min_samples=10).calibrated_novelty(nan) == 1.0
    assert _clamp01(nan) == 0.0


def test_nan_fails_range_predicates() -> None:
    nan = float("nan")
    assert _matches({"x": nan}, {"x": {"gte": 0.0, "lte": 1.0}}) is False
    assert (
        exact_payload_match({"confidence": nan, "x": 0.5, "y": 0.5, "z": 0.5}, min_confidence=0.2)
        is False
    )


def test_conjoin_keeps_an_explicit_none() -> None:
    payload_filter = {"x": None}
    _conjoin_filter(payload_filter, "x", 0.5)
    assert payload_filter["x"]["any"] == []


def test_epoch_id_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError, match="epoch_size_ms"):
        epoch_id(1000, 0)


def test_upsert_validation_failure_writes_nothing() -> None:
    store = MemoryStore()
    store.create_collection("c", 2)
    store.upsert("c", [{"id": "a", "vector": [1.0, 0.0], "payload": {"x": 0.1}}])
    with pytest.raises(ValueError, match="dimension"):
        store.upsert(
            "c",
            [
                {"id": "a", "vector": [0.0, 1.0], "payload": {"x": 0.9}},
                {"id": "b", "vector": [1.0, 0.0], "payload": {"x": 0.5}},
                {"id": "bad", "vector": [1.0], "payload": {"x": 0.5}},
            ],
        )
    stored = store.retrieve("c", ["a", "b"])
    assert [row["id"] for row in stored] == ["a"]
    assert stored[0]["payload"]["x"] == 0.1
    assert store.collection_count("c") == 1


def test_request_size_counts_payload_and_chunks() -> None:
    small = SimpleNamespace(vector=[0.0] * 8, payload={"metadata": {}})
    assert links.request_fits([small] * 10)
    bulky = SimpleNamespace(vector=[0.0] * 8, payload={"metadata": {"blob": "x" * 40_000}})
    points = [bulky] * 1000
    assert links.request_fits(points) is False
    chunks = links.chunk_points_for_request(points)
    assert len(chunks) > 1
    assert sum(len(chunk) for chunk in chunks) == len(points)
    assert all(links.request_fits(chunk) or len(chunk) == 1 for chunk in chunks)


def test_morton_cover_contains_every_in_box_key() -> None:
    qlo = [100, 200, 0]
    qhi = [180, 260, 400]
    lows, highs = _morton_cover(qlo, qhi)
    rng = np.random.default_rng(0)
    xs = rng.integers(qlo[0], qhi[0] + 1, size=200)
    ys = rng.integers(qlo[1], qhi[1] + 1, size=200)
    zs = rng.integers(qlo[2], qhi[2] + 1, size=200)
    keys = _morton3(xs, ys, zs)
    for key in keys.tolist():
        assert any(int(low) <= int(key) <= int(high) for low, high in zip(lows, highs, strict=True))


def test_local_spatial_query_does_not_enumerate_hilbert_ids() -> None:
    client = LocalLociClient(vector_size=4, decay_lambda=0.0)
    client.insert(
        WorldState(
            x=0.5, y=0.5, z=0.5, timestamp_ms=1000, vector=[1.0, 0.0, 0.0, 0.0], scene_id="a"
        )
    )
    hits = client.query(
        vector=[1.0, 0.0, 0.0, 0.0],
        spatial_bounds={
            "x_min": 0.4,
            "x_max": 0.6,
            "y_min": 0.4,
            "y_max": 0.6,
            "z_min": 0.0,
            "z_max": 1.0,
        },
        limit=5,
    )
    assert hits
    assert client.last_query_stats is not None
    assert client.last_query_stats.hilbert_ids_in_filter == 0


def test_local_batch_links_are_written_with_the_upsert() -> None:
    client = LocalLociClient(vector_size=4, decay_lambda=0.0)
    ids = client.insert_batch(
        [
            WorldState(
                x=0.1, y=0.1, z=0.1, timestamp_ms=1000, vector=[1.0, 0.0, 0.0, 0.0], scene_id="a"
            ),
            WorldState(
                x=0.2, y=0.2, z=0.2, timestamp_ms=2000, vector=[1.0, 0.0, 0.0, 0.0], scene_id="a"
            ),
        ]
    )
    first = client.store.retrieve("loci_data", [ids[0]])[0]
    assert first["payload"]["next_state_id"] == ids[1]


def test_failed_summary_upsert_keeps_previous_summaries() -> None:
    policy = ConsolidationPolicy(raw_window_epochs=1, summary_epoch_ratio=2, max_states_per_scene=2)
    client = LocalLociClient(
        vector_size=4,
        epoch_size_ms=1000,
        decay_lambda=0.0,
        consolidation_policy=policy,
    )
    for i in range(6):
        client.insert(
            WorldState(
                x=0.5,
                y=0.5,
                z=0.5,
                timestamp_ms=i * 10,
                vector=[1.0, 0.0, 0.0, 0.0],
                scene_id="a",
            )
        )
    # Force the raw window forward so epoch 0 is consolidated.
    client._newest_timestamp_ms = 10_000
    client._min_inserted_since_check = 0
    client._maybe_consolidate(10_000)
    before = client.store.collection_count("loci_summary")
    assert before > 0

    original = client.store.upsert

    def _boom(collection: str, points: list) -> None:
        if collection == "loci_summary":
            raise RuntimeError("upsert failed")
        original(collection, points)

    with mock.patch.object(client.store, "upsert", side_effect=_boom):
        client._min_inserted_since_check = 0
        client._consolidation_checked_cutoff = 0
        client.insert(
            WorldState(
                x=0.5,
                y=0.5,
                z=0.5,
                timestamp_ms=5,
                vector=[1.0, 0.0, 0.0, 0.0],
                scene_id="a",
            )
        )
        client._maybe_consolidate(10_000)
    assert client.store.collection_count("loci_summary") == before


def test_absent_summary_is_not_probed_on_every_query() -> None:
    from loci.client import LociClient

    with mock.patch("loci.client.QdrantClient") as cls:
        qdrant = cls.return_value
        qdrant.get_collection.side_effect = lambda name: (_ for _ in ()).throw(
            ValueError(f"Collection {name} not found")
        )
        client = LociClient(qdrant_url="http://localhost:6333", vector_size=4, decay_lambda=0.0)
        client._collection_ready[client._data_collection] = True
        client._searchable(client._summary_collection)
        client._searchable(client._summary_collection)
        probes = [
            call
            for call in qdrant.get_collection.call_args_list
            if call.args and call.args[0] == client._summary_collection
        ]
        assert len(probes) == 1
