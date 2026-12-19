"""Tests for AsyncLociClient with mocked async Qdrant backend."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from loci.async_client import AsyncLociClient
from loci.retrieval.predict import PredictRetrieveResult
from loci.schema import ScoredWorldState, WorldState

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_async_qdrant():
    """Patch AsyncQdrantClient so no real Qdrant is needed."""
    with patch("loci.async_client.AsyncQdrantClient") as MockCls:
        instance = MagicMock()
        MockCls.return_value = instance

        from qdrant_client.http.exceptions import UnexpectedResponse

        resp_404 = UnexpectedResponse(
            status_code=404,
            reason_phrase="Not Found",
            content=b"",
            headers=httpx.Headers(),
        )

        instance.get_collection = AsyncMock(side_effect=resp_404)
        instance.create_collection = AsyncMock()
        instance.create_payload_index = AsyncMock()
        instance.upsert = AsyncMock()
        _empty_qr = MagicMock()
        _empty_qr.points = []
        instance.query_points = AsyncMock(return_value=_empty_qr)
        instance.scroll = AsyncMock(return_value=([], None))
        instance.set_payload = AsyncMock()
        instance.retrieve = AsyncMock(return_value=[])
        instance.delete = AsyncMock()
        instance.close = AsyncMock()

        yield instance


@pytest.fixture()
def async_client(mock_async_qdrant):
    return AsyncLociClient(
        qdrant_url="http://fake:6333",
        epoch_size_ms=5000,
        spatial_resolution=4,
        vector_size=4,
        decay_lambda=0.0,
        distance="cosine",
    )


def _make_state(**overrides) -> WorldState:
    defaults = dict(
        x=0.5,
        y=0.5,
        z=0.5,
        timestamp_ms=10_000,
        vector=[1.0, 2.0, 3.0, 4.0],
        scene_id="test_scene",
    )
    defaults.update(overrides)
    return WorldState(**defaults)


# ---------------------------------------------------------------------------
# Collection management
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ensure_data_collection_creates_on_404(async_client, mock_async_qdrant):
    await async_client._ensure_data_collection()
    mock_async_qdrant.create_collection.assert_called_once()
    name_arg = mock_async_qdrant.create_collection.call_args.kwargs["collection_name"]
    assert name_arg == "loci_data"


@pytest.mark.asyncio
async def test_ensure_collection_idempotent(async_client, mock_async_qdrant):
    await async_client._ensure_data_collection()
    mock_async_qdrant.reset_mock()

    await async_client._ensure_data_collection()
    mock_async_qdrant.get_collection.assert_not_called()
    mock_async_qdrant.create_collection.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_collection_propagates_500(async_client, mock_async_qdrant):
    from qdrant_client.http.exceptions import UnexpectedResponse

    mock_async_qdrant.get_collection = AsyncMock(
        side_effect=UnexpectedResponse(
            status_code=500,
            reason_phrase="Internal",
            content=b"",
            headers=httpx.Headers(),
        )
    )

    with pytest.raises(UnexpectedResponse):
        await async_client._ensure_data_collection()


@pytest.mark.asyncio
async def test_summary_collection_has_no_hilbert_indexes(async_client, mock_async_qdrant):
    """Summaries carry no Hilbert payload, so no hilbert_r* indexes."""
    await async_client._ensure_summary_collection()

    created = {
        c.kwargs["collection_name"] for c in mock_async_qdrant.create_collection.call_args_list
    }
    assert created == {"loci_summary"}
    field_names = [
        c.kwargs["field_name"] for c in mock_async_qdrant.create_payload_index.call_args_list
    ]
    assert not any(name.startswith("hilbert_r") for name in field_names)
    assert sorted(field_names) == [
        "confidence",
        "scale_level",
        "scene_id",
        "timestamp_ms",
        "x",
        "y",
        "z",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["data", "summary"])
async def test_creates_exact_filter_indexes(async_client, mock_async_qdrant, which):
    """x/y/z/confidence get FLOAT indexes: they are Range-filtered before top-k."""
    from qdrant_client.models import PayloadSchemaType

    if which == "data":
        await async_client._ensure_data_collection()
    else:
        await async_client._ensure_summary_collection()
    indexed_fields = {
        call.kwargs["field_name"]: call.kwargs["field_schema"]
        for call in mock_async_qdrant.create_payload_index.call_args_list
    }
    for field in ("x", "y", "z", "confidence"):
        assert indexed_fields[field] == PayloadSchemaType.FLOAT


# ---------------------------------------------------------------------------
# Insert
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_insert_returns_id(async_client, mock_async_qdrant):
    import uuid

    result = await async_client.insert(_make_state())
    assert isinstance(result, str)
    # Canonical hyphenated UUID so IDs round-trip through real Qdrant servers.
    assert len(result) == 36
    assert str(uuid.UUID(result)) == result


@pytest.mark.asyncio
async def test_insert_rejects_wrong_vector_dimension(async_client, mock_async_qdrant):
    with pytest.raises(ValueError, match="dimension"):
        await async_client.insert(_make_state(vector=[1.0, 2.0]))
    mock_async_qdrant.upsert.assert_not_called()


@pytest.mark.asyncio
async def test_insert_batch_rejects_wrong_vector_dimension(async_client, mock_async_qdrant):
    with pytest.raises(ValueError, match="dimension"):
        await async_client.insert_batch([_make_state(), _make_state(vector=[1.0])])
    mock_async_qdrant.upsert.assert_not_called()


@pytest.mark.asyncio
async def test_insert_does_not_mutate(async_client, mock_async_qdrant):
    state = _make_state()
    original_id = state.id
    await async_client.insert(state)
    assert state.id == original_id


@pytest.mark.asyncio
async def test_insert_routes_to_data_collection(async_client, mock_async_qdrant):
    await async_client.insert(_make_state(timestamp_ms=10_000))
    upsert_call = mock_async_qdrant.upsert.call_args
    assert upsert_call.kwargs["collection_name"] == "loci_data"


@pytest.mark.asyncio
async def test_find_latest_predecessor_paginates_scroll_results(async_client, mock_async_qdrant):
    def _point(i: int):
        point = MagicMock()
        point.id = f"p{i}"
        point.payload = {"timestamp_ms": i}
        return point

    page_1 = [_point(i) for i in range(256)]
    page_2 = [_point(i) for i in range(256, 300)]

    mock_async_qdrant.scroll.side_effect = [
        (page_1, "page-2"),
        (page_2, None),
    ]

    # The full scan is the fallback when the backend has no ordered scroll.
    async_client._ordered_predecessor_lookup = False
    predecessor = await async_client._find_latest_predecessor("scene_a", 20_000)

    assert predecessor == "p299"
    assert mock_async_qdrant.scroll.call_args_list[1].kwargs["offset"] == "page-2"
    # The scan targets the single raw data collection.
    assert mock_async_qdrant.scroll.call_args.kwargs["collection_name"] == "loci_data"


@pytest.mark.asyncio
async def test_find_latest_predecessor_unordered_pages(async_client, mock_async_qdrant):
    """The latest predecessor is chosen by timestamp, not page position."""

    def _point(pid: str, ts: int):
        point = MagicMock()
        point.id = pid
        point.payload = {"timestamp_ms": ts}
        return point

    points = [_point("a", 100), _point("latest", 900), _point("b", 500)]
    mock_async_qdrant.scroll.side_effect = [(points, None)]

    # The full scan is the fallback when the backend has no ordered scroll.
    async_client._ordered_predecessor_lookup = False
    predecessor = await async_client._find_latest_predecessor("scene_a", 20_000)

    assert predecessor == "latest"
    # Ordered scrolls break Qdrant pagination; must scroll unordered.
    assert mock_async_qdrant.scroll.call_args.kwargs.get("order_by") is None


# ---------------------------------------------------------------------------
# Insert batch with causal linking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_insert_batch_returns_correct_count(async_client, mock_async_qdrant):
    states = [_make_state(timestamp_ms=10_000 + i * 50) for i in range(5)]
    ids = await async_client.insert_batch(states)
    assert len(ids) == 5
    assert len(set(ids)) == 5


@pytest.mark.asyncio
async def test_insert_batch_single_upsert_to_data_collection(async_client, mock_async_qdrant):
    """A batch spanning several logical epochs is one upsert into loci_data."""
    states = [_make_state(timestamp_ms=3000), _make_state(timestamp_ms=8000)]
    await async_client.insert_batch(states)

    upsert_calls = mock_async_qdrant.upsert.call_args_list
    assert len(upsert_calls) == 1
    assert upsert_calls[0].kwargs["collection_name"] == "loci_data"
    assert len(upsert_calls[0].kwargs["points"]) == 2


@pytest.mark.asyncio
async def test_insert_batch_causal_links(async_client, mock_async_qdrant):
    """States in the same scene should be causally linked within a batch."""
    states = [
        _make_state(timestamp_ms=10_000, scene_id="scene_a"),
        _make_state(timestamp_ms=10_050, scene_id="scene_a"),
        _make_state(timestamp_ms=10_100, scene_id="scene_a"),
    ]
    await async_client.insert_batch(states)

    # Verify that upsert was called and points have prev_state_id set
    upsert_calls = mock_async_qdrant.upsert.call_args_list
    all_points = []
    for call in upsert_calls:
        all_points.extend(call.kwargs["points"])

    # Sort by timestamp to check linking
    all_points.sort(key=lambda p: p.payload["timestamp_ms"])
    assert all_points[0].payload.get("prev_state_id") is None
    assert all_points[1].payload.get("prev_state_id") == all_points[0].id
    assert all_points[2].payload.get("prev_state_id") == all_points[1].id


@pytest.mark.asyncio
async def test_insert_batch_separate_scenes(async_client, mock_async_qdrant):
    """States in different scenes should NOT be linked to each other."""
    states = [
        _make_state(timestamp_ms=10_000, scene_id="scene_a"),
        _make_state(timestamp_ms=10_050, scene_id="scene_b"),
    ]
    await async_client.insert_batch(states)

    upsert_calls = mock_async_qdrant.upsert.call_args_list
    all_points = []
    for call in upsert_calls:
        all_points.extend(call.kwargs["points"])

    # Neither should have a prev_state_id
    for point in all_points:
        assert point.payload.get("prev_state_id") is None


# ---------------------------------------------------------------------------
# Query — concurrent fan-out
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_query_returns_empty_when_no_collections(async_client, mock_async_qdrant):
    results = await async_client.query(vector=[1.0, 2.0, 3.0, 4.0])
    assert results == []
    mock_async_qdrant.query_points.assert_not_called()


@pytest.mark.asyncio
async def test_query_with_vectors(async_client, mock_async_qdrant):
    await async_client.insert(_make_state())

    hit = MagicMock()
    hit.score = 0.95
    hit.id = "abc123"
    hit.vector = [1.0, 2.0, 3.0, 4.0]
    hit.payload = {
        "x": 0.5,
        "y": 0.5,
        "z": 0.5,
        "timestamp_ms": 10_000,
        "scene_id": "s1",
        "scale_level": "patch",
        "confidence": 1.0,
    }
    qr = MagicMock()
    qr.points = [hit]
    mock_async_qdrant.query_points = AsyncMock(return_value=qr)

    results = await async_client.query(
        vector=[1.0, 2.0, 3.0, 4.0],
        time_window_ms=(10_000, 15_000),
    )
    assert len(results) == 1
    assert results[0].vector == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.asyncio
async def test_query_searches_data_and_summary_concurrently(async_client, mock_async_qdrant):
    """Both real collections are searched (via asyncio.gather) when present."""
    await async_client.insert(_make_state(timestamp_ms=3000))
    async_client._collection_ready[async_client._summary_collection] = True
    _empty_qr = MagicMock()
    _empty_qr.points = []
    mock_async_qdrant.query_points = AsyncMock(return_value=_empty_qr)

    await async_client.query(
        vector=[1.0, 2.0, 3.0, 4.0],
        time_window_ms=(0, 10_000),
    )
    searched = {c.kwargs["collection_name"] for c in mock_async_qdrant.query_points.call_args_list}
    assert searched == {"loci_data", "loci_summary"}


@pytest.mark.asyncio
async def test_query_applies_exact_post_filter(async_client, mock_async_qdrant):
    await async_client.insert(_make_state())

    inside = MagicMock()
    inside.score = 0.8
    inside.id = "inside"
    inside.vector = [1.0, 0.0, 0.0, 0.0]
    inside.payload = {
        "x": 0.02,
        "y": 0.02,
        "z": 0.02,
        "timestamp_ms": 10_000,
        "scene_id": "s1",
        "scale_level": "patch",
        "confidence": 1.0,
    }

    outside = MagicMock()
    outside.score = 0.99
    outside.id = "outside"
    outside.vector = [1.0, 0.0, 0.0, 0.0]
    outside.payload = {
        "x": 0.08,
        "y": 0.08,
        "z": 0.08,
        "timestamp_ms": 10_000,
        "scene_id": "s1",
        "scale_level": "patch",
        "confidence": 1.0,
    }

    qr = MagicMock()
    qr.points = [outside, inside]
    mock_async_qdrant.query_points = AsyncMock(return_value=qr)

    results = await async_client.query(
        vector=[1.0, 0.0, 0.0, 0.0],
        spatial_bounds={
            "x_min": 0.0,
            "x_max": 0.03,
            "y_min": 0.0,
            "y_max": 0.03,
            "z_min": 0.0,
            "z_max": 0.03,
        },
        time_window_ms=(9_000, 11_000),
        limit=5,
    )

    assert [result.id for result in results] == ["inside"]


@pytest.mark.asyncio
async def test_adaptive_query_filters_on_exact_ranges_only(mock_async_qdrant):
    from loci.spatial.adaptive import AdaptiveResolution

    async_client = AsyncLociClient(
        qdrant_url="http://fake:6333",
        epoch_size_ms=5000,
        spatial_resolution=4,
        vector_size=4,
        decay_lambda=0.0,
        adaptive=True,
    )
    async_client._adaptive = AdaptiveResolution(base_order=4, max_order=12, density_threshold=3)

    for i in range(10):
        await async_client.insert(_make_state(timestamp_ms=1000 + i * 10))

    mock_async_qdrant.query_points.reset_mock()
    _empty_qr = MagicMock()
    _empty_qr.points = []
    mock_async_qdrant.query_points = AsyncMock(return_value=_empty_qr)

    await async_client.query(
        vector=[1.0, 2.0, 3.0, 4.0],
        spatial_bounds={
            "x_min": 0.49,
            "x_max": 0.51,
            "y_min": 0.49,
            "y_max": 0.51,
            "z_min": 0.49,
            "z_max": 0.51,
        },
        time_window_ms=(1000, 1100),
        limit=5,
    )

    # The Hilbert cover is no longer sent (at any resolution): the exact
    # Range conditions select the same points.
    filt = mock_async_qdrant.query_points.call_args.kwargs["query_filter"]
    keys = {condition.key for condition in filt.must}
    assert keys == {"timestamp_ms", "x", "y", "z"}


# ---------------------------------------------------------------------------
# min_confidence and reader visibility
# ---------------------------------------------------------------------------


def _confidence_hit(i: int, confidence: float = 1.0) -> MagicMock:
    hit = MagicMock()
    hit.score = 0.9 - i * 0.01
    hit.id = f"hit{i}"
    hit.vector = [1.0, 0.0, 0.0, 0.0]
    hit.payload = {
        "x": 0.5,
        "y": 0.5,
        "z": 0.5,
        "timestamp_ms": 10_000,
        "scene_id": "s1",
        "scale_level": "patch",
        "confidence": confidence,
    }
    return hit


@pytest.mark.asyncio
async def test_min_confidence_pushed_down_and_overfetched(async_client, mock_async_qdrant):
    await async_client.insert(_make_state())

    qr = MagicMock()
    qr.points = [_confidence_hit(i) for i in range(10)]
    mock_async_qdrant.query_points = AsyncMock(return_value=qr)

    results = await async_client.query(
        vector=[1.0, 0.0, 0.0, 0.0],
        time_window_ms=(10_000, 14_999),
        limit=5,
        min_confidence=0.5,
    )

    # More qualifying matches than limit → the full limit is returned.
    assert len(results) == 5

    kwargs = mock_async_qdrant.query_points.call_args.kwargs
    assert kwargs["limit"] == 15
    conf_conditions = [
        c for c in kwargs["query_filter"].must if getattr(c, "key", None) == "confidence"
    ]
    assert len(conf_conditions) == 1
    assert conf_conditions[0].range.gte == 0.5


@pytest.mark.asyncio
async def test_reader_client_sees_collections_created_by_another_writer(
    async_client, mock_async_qdrant
):
    """A client that never inserted still searches existing collections."""
    mock_async_qdrant.get_collection = AsyncMock(return_value=MagicMock())

    await async_client.query(vector=[1.0, 2.0, 3.0, 4.0], time_window_ms=(25_000, 29_999))

    searched = {c.kwargs["collection_name"] for c in mock_async_qdrant.query_points.call_args_list}
    assert searched == {"loci_data", "loci_summary"}


@pytest.mark.asyncio
async def test_missing_summary_collection_reprobed_until_it_appears(
    async_client, mock_async_qdrant
):
    """A 404 is cached briefly; once that cache expires the summary is probed again."""
    await async_client.insert(_make_state())  # data ready; summary probe 404s
    await async_client.query(vector=[1.0, 2.0, 3.0, 4.0])
    searched = {c.kwargs["collection_name"] for c in mock_async_qdrant.query_points.call_args_list}
    assert searched == {"loci_data"}

    mock_async_qdrant.get_collection = AsyncMock(return_value=MagicMock())
    mock_async_qdrant.query_points.reset_mock()
    async_client._collection_absent.clear()
    await async_client.query(vector=[1.0, 2.0, 3.0, 4.0])
    searched = {c.kwargs["collection_name"] for c in mock_async_qdrant.query_points.call_args_list}
    assert searched == {"loci_data", "loci_summary"}


@pytest.mark.asyncio
async def test_search_failure_propagates(async_client, mock_async_qdrant):
    """Backend failures propagate instead of degrading into empty results."""
    await async_client.insert(_make_state(timestamp_ms=3000))
    async_client._collection_ready[async_client._summary_collection] = True
    mock_async_qdrant.query_points = AsyncMock(side_effect=RuntimeError("search down"))

    with pytest.raises(RuntimeError, match="search down"):
        await async_client.query(vector=[1.0, 2.0, 3.0, 4.0], time_window_ms=(0, 9_999))


@pytest.mark.asyncio
async def test_partial_search_failure_propagates(async_client, mock_async_qdrant):
    """One failing collection search fails the query; no partial results."""
    await async_client.insert(_make_state(timestamp_ms=3000))
    async_client._collection_ready[async_client._summary_collection] = True

    good = MagicMock()
    good.points = []

    async def _query_points(**kwargs):
        if kwargs["collection_name"] == async_client._data_collection:
            raise RuntimeError("search down")
        return good

    mock_async_qdrant.query_points = AsyncMock(side_effect=_query_points)

    with pytest.raises(RuntimeError, match="search down"):
        await async_client.query(vector=[1.0, 2.0, 3.0, 4.0], time_window_ms=(0, 9_999))


@pytest.mark.asyncio
async def test_missing_collection_mid_query_yields_empty_and_resets_cache(
    async_client, mock_async_qdrant
):
    """A collection deleted after being cached as ready is not an error."""
    from qdrant_client.http.exceptions import UnexpectedResponse

    async_client._collection_ready[async_client._data_collection] = True
    mock_async_qdrant.query_points = AsyncMock(
        side_effect=UnexpectedResponse(
            status_code=404, reason_phrase="Not Found", content=b"", headers=httpx.Headers()
        )
    )

    assert await async_client.query(vector=[1.0, 2.0, 3.0, 4.0]) == []
    assert async_client._data_collection not in async_client._collection_ready


@pytest.mark.asyncio
async def test_probe_failure_propagates(mock_async_qdrant):
    """A backend outage on the existence probe must not read as 'no data'."""
    async_client = AsyncLociClient(qdrant_url="http://fake:6333", vector_size=4, max_retries=0)
    mock_async_qdrant.get_collection = AsyncMock(side_effect=ConnectionError("unavailable"))

    with pytest.raises(ConnectionError, match="unavailable"):
        await async_client.query(vector=[1.0, 2.0, 3.0, 4.0])
    assert mock_async_qdrant.get_collection.await_count == 1  # budget exhausted, no retry


@pytest.mark.asyncio
async def test_probe_transient_failure_is_retried(mock_async_qdrant):
    """The existence probe honours the retry policy like every other call."""
    async_client = AsyncLociClient(
        qdrant_url="http://fake:6333", vector_size=4, max_retries=2, retry_backoff=0.0
    )
    probes: list[str] = []

    async def flaky_probe(name):
        probes.append(name)
        if len(probes) == 1:
            raise ConnectionError("blip")
        return MagicMock()

    mock_async_qdrant.get_collection = AsyncMock(side_effect=flaky_probe)

    assert await async_client.query(vector=[1.0, 2.0, 3.0, 4.0]) == []
    assert probes[:2] == [async_client._data_collection, async_client._data_collection]


# ---------------------------------------------------------------------------
# Distance metric
# ---------------------------------------------------------------------------


def test_invalid_distance_raises():
    with pytest.raises(ValueError, match="distance"):
        AsyncLociClient(
            qdrant_url="http://fake:6333",
            distance="manhattan",
        )


# ---------------------------------------------------------------------------
# Predict and retrieve
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_and_retrieve(async_client, mock_async_qdrant):
    import time as _time

    now_ms = int(_time.time() * 1000)
    await async_client.insert(_make_state(timestamp_ms=now_ms))
    _empty_qr = MagicMock()
    _empty_qr.points = []
    mock_async_qdrant.query_points = AsyncMock(return_value=_empty_qr)

    predicted = [9.0, 8.0, 7.0, 6.0]
    predictor = MagicMock(return_value=predicted)

    await async_client.predict_and_retrieve(
        context_vector=[1.0, 2.0, 3.0, 4.0],
        predictor_fn=predictor,
        future_horizon_ms=2000,
    )

    predictor.assert_called_once_with([1.0, 2.0, 3.0, 4.0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "current_position, return_prediction, expected_predicted_vector, expected_spatial_bounds",
    [
        (
            (0.5, 0.5, 0.5),
            False,
            None,
            {
                "x_min": 0.3,
                "x_max": 0.7,
                "y_min": 0.3,
                "y_max": 0.7,
                "z_min": 0.3,
                "z_max": 0.7,
            },
        ),
        (None, True, [9.0, 8.0, 7.0, 6.0], None),
    ],
)
async def test_predict_and_retrieve_extended_path(
    async_client,
    current_position,
    return_prediction,
    expected_predicted_vector,
    expected_spatial_bounds,
):
    import time as _time

    now_ms = int(_time.time() * 1000)
    hit = _make_state(timestamp_ms=now_ms + 500)
    async_client.query_scored = AsyncMock(
        return_value=[ScoredWorldState(state=hit, score=0.9, decayed_score=0.9)]
    )

    predicted = [9.0, 8.0, 7.0, 6.0]
    predictor = MagicMock(return_value=predicted)

    with patch("loci.async_client.time.time", return_value=now_ms / 1000.0):
        result = await async_client.predict_and_retrieve(
            context_vector=[1.0, 2.0, 3.0, 4.0],
            predictor_fn=predictor,
            future_horizon_ms=2000,
            limit=3,
            current_position=current_position,
            spatial_search_radius=0.2,
            return_prediction=return_prediction,
        )

    assert isinstance(result, PredictRetrieveResult)
    assert result.results == [hit]
    assert result.predicted_vector == expected_predicted_vector
    assert result.retrieval_latency_ms >= 0.0
    assert result.predictor_call_ms >= 0.0
    predictor.assert_called_once_with([1.0, 2.0, 3.0, 4.0])
    async_client.query_scored.assert_awaited_once_with(
        vector=predicted,
        spatial_bounds=expected_spatial_bounds,
        time_window_ms=None,
        limit=6,
    )


@pytest.mark.asyncio
async def test_predict_and_retrieve_extended_path_uses_real_scores(async_client):
    now_ms = 10_000
    low = _make_state(timestamp_ms=now_ms + 500)
    low.id = "low"
    high = _make_state(timestamp_ms=now_ms + 500)
    high.id = "high"
    async_client.query_scored = AsyncMock(
        return_value=[
            ScoredWorldState(state=low, score=0.1, decayed_score=0.1),
            ScoredWorldState(state=high, score=0.9, decayed_score=0.9),
        ]
    )

    with patch("loci.async_client.time.time", return_value=now_ms / 1000.0):
        result = await async_client.predict_and_retrieve(
            context_vector=[1.0, 2.0, 3.0, 4.0],
            predictor_fn=lambda _: [9.0, 8.0, 7.0, 6.0],
            future_horizon_ms=2000,
            limit=2,
            current_position=(0.5, 0.5, 0.5),
        )

    assert isinstance(result, PredictRetrieveResult)
    assert [state.id for state in result.results] == ["high", "low"]


@pytest.mark.asyncio
async def test_insert_batch_patches_next_link_in_data_collection(async_client, mock_async_qdrant):
    states = [
        _make_state(timestamp_ms=4_900, scene_id="scene_a"),
        _make_state(timestamp_ms=5_100, scene_id="scene_a"),
    ]

    await async_client.insert_batch(states)

    # The link between two states of one batch rides in the upsert itself
    # (data collection), not in a set_payload request per link.
    call_kwargs = mock_async_qdrant.upsert.call_args.kwargs
    assert call_kwargs["collection_name"] == "loci_data"
    first, second = sorted(call_kwargs["points"], key=lambda p: p.payload["timestamp_ms"])
    assert first.payload["next_state_id"] == second.id
    assert second.payload["prev_state_id"] == first.id
    mock_async_qdrant.set_payload.assert_not_called()


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_context_manager(mock_async_qdrant):
    async with AsyncLociClient(qdrant_url="http://fake:6333", vector_size=4) as client:
        assert isinstance(client, AsyncLociClient)
    mock_async_qdrant.close.assert_called_once()


# ---------------------------------------------------------------------------
# Tenant namespace prefix (multi-tenant isolation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_collection_prefix_applied_on_insert(mock_async_qdrant):
    client = AsyncLociClient(
        qdrant_url="http://fake:6333",
        epoch_size_ms=5000,
        vector_size=4,
        collection_prefix="tenant_a_",
    )
    await client.insert(_make_state(timestamp_ms=10_000))

    create_kwargs = mock_async_qdrant.create_collection.call_args.kwargs
    assert create_kwargs["collection_name"] == "tenant_a_loci_data"

    upsert_kwargs = mock_async_qdrant.upsert.call_args.kwargs
    assert upsert_kwargs["collection_name"] == "tenant_a_loci_data"


@pytest.mark.asyncio
async def test_collection_prefix_applied_on_query(mock_async_qdrant):
    client = AsyncLociClient(
        qdrant_url="http://fake:6333",
        vector_size=4,
        collection_prefix="tenant_a_",
    )
    mock_async_qdrant.get_collection = AsyncMock(return_value=MagicMock())

    await client.query(vector=[1.0, 2.0, 3.0, 4.0], limit=5)

    searched = {c.kwargs["collection_name"] for c in mock_async_qdrant.query_points.call_args_list}
    assert searched == {"tenant_a_loci_data", "tenant_a_loci_summary"}
