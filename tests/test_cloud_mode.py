"""Unit tests for SDK cloud mode (LociClient + AsyncLociClient).

The HTTP layer is stubbed — we don't need a live server to verify that the
client routes ``insert``/``query`` through the cloud transport, builds the
correct request payload, and maps responses back to :class:`WorldState`.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from loci import AsyncLociClient, LociClient, WorldState
from loci.cloud_transport import (
    CloudModeUnsupportedError,
    CloudTransport,
)

# ── Sync client ────────────────────────────────────────────────────────────


def _make_sync_client() -> tuple[LociClient, CloudTransport]:
    client = LociClient(base_url="https://api.example.com", api_key="loci_x", vector_size=4)
    assert client._cloud is not None
    return client, client._cloud


def test_sync_requires_qdrant_url_without_base_url():
    with pytest.raises(ValueError, match="qdrant_url is required"):
        LociClient(vector_size=4)


def test_sync_requires_api_key_for_cloud_mode():
    with pytest.raises(ValueError, match="cloud mode requires api_key"):
        LociClient(base_url="https://api.example.com", vector_size=4)


def test_sync_insert_routes_through_cloud():
    client, transport = _make_sync_client()
    transport._request = MagicMock(return_value={"id": "abc123"})

    state = WorldState(x=0.1, y=0.2, z=0.3, timestamp_ms=1000, vector=[0.0] * 4, scene_id="s")
    result_id = client.insert(state)

    assert result_id == "abc123"
    transport._request.assert_called_once()
    method, path, body = transport._request.call_args.args
    assert method == "POST"
    assert path == "/insert"
    assert body["x"] == 0.1
    assert body["y"] == 0.2
    assert body["z"] == 0.3
    assert body["scene_id"] == "s"


def test_sync_query_routes_through_cloud():
    client, transport = _make_sync_client()
    transport._request = MagicMock(
        return_value={
            "results": [
                {
                    "id": "p1",
                    "x": 0.5,
                    "y": 0.5,
                    "z": 0.5,
                    "timestamp_ms": 123,
                    "scene_id": "s",
                }
            ]
        }
    )

    hits = client.query(
        vector=[0.0] * 4,
        spatial_bounds={
            "x_min": 0.1,
            "x_max": 0.9,
            "y_min": 0.0,
            "y_max": 1.0,
            "z_min": 0.0,
            "z_max": 1.0,
        },
        time_window_ms=(1000, 2000),
        limit=3,
        overlap_factor=1.5,
        min_confidence=0.75,
    )

    assert len(hits) == 1
    assert hits[0].id == "p1"
    assert hits[0].x == 0.5

    body = transport._request.call_args.args[2]
    assert body["vector"] == [0.0] * 4
    assert body["limit"] == 3
    assert body["x_min"] == 0.1
    assert body["x_max"] == 0.9
    assert body["time_start_ms"] == 1000
    assert body["time_end_ms"] == 2000
    assert body["overlap_factor"] == 1.5
    assert body["min_confidence"] == 0.75


def test_sync_query_sends_internal_filters():
    """funnel_query's filters ride to /query; the epoch size is the client's."""
    client, transport = _make_sync_client()
    transport._request = MagicMock(return_value={"results": []})
    client.query(
        vector=[0.0] * 4,
        _extra_payload_filter={"scale_level": "frame", "scene_id": ["b", "a"]},
        _epoch_ids={7, 3},
    )
    body = transport._request.call_args.args[2]
    assert body["scale_levels"] == ["frame"]
    assert body["scene_ids"] == ["b", "a"]
    assert (body["epoch_ids"], body["epoch_size_ms"]) == ([3, 7], 5000)


def test_sync_query_other_payload_filters_raise():
    client, _ = _make_sync_client()
    with pytest.raises(CloudModeUnsupportedError, match="scale_level and scene_id"):
        client.query(vector=[0.0] * 4, _extra_payload_filter={"confidence": 0.5})
    with pytest.raises(CloudModeUnsupportedError, match="scale_level and scene_id"):
        client.query(vector=[0.0] * 4, _extra_payload_filter={"scene_id": 3})


def test_sync_local_mode_unchanged_shape():
    """Local-mode construction must not regress: qdrant_url is accepted positionally."""
    # Patch QdrantClient so constructing the client never opens a socket
    # (the real constructor performs a version-compatibility check).
    with patch("loci.client.QdrantClient"):
        client = LociClient("http://localhost:6333", vector_size=4)
    assert client._cloud is None


# ── Cloud-mode routing: every client method has a cloud path ───────────────


def _predictor(vec: list[float]) -> list[float]:
    return vec


def _scored_response(vector: list[float]) -> dict:
    hit = {"id": "p1", "x": 0.5, "y": 0.5, "z": 0.5, "timestamp_ms": 1, "scene_id": "s"}
    return {"results": [hit | {"vector": vector, "score": 1.0, "decayed_score": 0.9}]}


class TestSyncCloudGuards:
    def test_insert_batch_routes_through_cloud(self):
        client, transport = _make_sync_client()
        state = WorldState(x=0.1, y=0.2, z=0.3, timestamp_ms=1000, vector=[0.0] * 4)
        with patch.object(transport, "insert_batch", return_value=["a"]) as m:
            assert client.insert_batch([state]) == ["a"]
        m.assert_called_once_with([state])

    def test_query_scored_routes_through_cloud(self):
        client, transport = _make_sync_client()
        with patch.object(transport, "query_scored", return_value=[]) as m:
            assert client.query_scored(vector=[0.0] * 4, limit=3, min_confidence=0.5) == []
        m.assert_called_once_with(
            vector=[0.0] * 4,
            spatial_bounds=None,
            time_window_ms=None,
            limit=3,
            overlap_factor=1.2,
            min_confidence=0.5,
            filters={},
        )

    def test_query_scored_sends_internal_filters(self):
        client, transport = _make_sync_client()
        with patch.object(transport, "query_scored", return_value=[]) as m:
            client.query_scored(vector=[0.0] * 4, _epoch_ids={1})
        assert m.call_args.kwargs["filters"] == {"epoch_ids": [1], "epoch_size_ms": 5000}

    def test_trajectory_and_causal_context_route_through_cloud(self):
        client, transport = _make_sync_client()
        with (
            patch.object(transport, "get_trajectory", return_value=[]) as traj,
            patch.object(transport, "get_causal_context", return_value=[]) as ctx,
        ):
            client.get_trajectory("some-id", steps_back=2, steps_forward=3)
            client.get_causal_context("some-id", window_ms=750)
        traj.assert_called_once_with("some-id", 2, 3)
        ctx.assert_called_once_with("some-id", 750)

    def test_funnel_query_runs_on_cloud_queries(self):
        """The library's funnel, one /query per scale level (tests/test_cloud_conformance.py)."""
        client, transport = _make_sync_client()
        transport._request = MagicMock(return_value={"results": []})
        assert client.funnel_query(vector=[0.0] * 4, limit=2) == []
        bodies = [c.args[2] for c in transport._request.call_args_list]
        assert [b["scale_levels"] for b in bodies] == [["sequence"], ["frame"], ["patch"]]
        assert all(b["limit"] == 6 for b in bodies)

    def test_predict_and_retrieve_extended_path_scores_novelty(self):
        """Novelty is computed in the SDK from the cloud's scored candidates."""
        client, transport = _make_sync_client()
        transport._request = MagicMock(return_value=_scored_response([1.0, 0.0, 0.0, 0.0]))
        result = client.predict_and_retrieve(
            context_vector=[1.0, 0.0, 0.0, 0.0],
            predictor_fn=_predictor,
            current_position=(0.5, 0.5, 0.5),
            return_prediction=True,
        )
        assert [s.id for s in result.results] == ["p1"]
        assert result.prediction_novelty == pytest.approx(0.0)
        assert result.predicted_vector == [1.0, 0.0, 0.0, 0.0]
        body = transport._request.call_args.args[2]
        assert body["include_scores"] is True
        assert (body["x_min"], body["x_max"]) == pytest.approx((0.2, 0.8))

    def test_predict_and_retrieve_legacy_path_works_via_query(self):
        """The legacy path is a plain query and stays supported in cloud mode."""
        client, transport = _make_sync_client()
        transport._request = MagicMock(
            return_value={
                "results": [
                    {"id": "p1", "x": 0.5, "y": 0.5, "z": 0.5, "timestamp_ms": 1, "scene_id": "s"}
                ]
            }
        )
        results = client.predict_and_retrieve(
            context_vector=[0.0] * 4, predictor_fn=_predictor, limit=3
        )
        assert [state.id for state in results] == ["p1"]
        assert transport._request.call_args.args[1] == "/query"


class TestAsyncCloudGuards:
    @staticmethod
    def _make_async_client() -> AsyncLociClient:
        return AsyncLociClient(base_url="https://api.example.com", api_key="loci_x", vector_size=4)

    @pytest.mark.asyncio
    async def test_insert_batch_routes_through_cloud(self):
        client = self._make_async_client()
        state = WorldState(x=0.1, y=0.2, z=0.3, timestamp_ms=1000, vector=[0.0] * 4)
        with patch.object(client._cloud, "insert_batch", AsyncMock(return_value=["a"])) as m:
            assert await client.insert_batch([state]) == ["a"]
        m.assert_awaited_once_with([state])

    @pytest.mark.asyncio
    async def test_query_scored_routes_through_cloud(self):
        client = self._make_async_client()
        with patch.object(client._cloud, "query_scored", AsyncMock(return_value=[])) as m:
            assert await client.query_scored(vector=[0.0] * 4) == []
        m.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_query_scored_filters(self):
        client = self._make_async_client()
        with patch.object(client._cloud, "query_scored", AsyncMock(return_value=[])) as m:
            await client.query_scored(vector=[0.0] * 4, _extra_payload_filter={"scene_id": "s"})
        assert m.call_args.kwargs["filters"] == {"scene_ids": ["s"]}
        with pytest.raises(CloudModeUnsupportedError, match="scale_level and scene_id"):
            await client.query_scored(vector=[0.0] * 4, _extra_payload_filter={"k": 1})

    @pytest.mark.asyncio
    async def test_trajectory_and_causal_context_route_through_cloud(self):
        client = self._make_async_client()
        with (
            patch.object(client._cloud, "get_trajectory", AsyncMock(return_value=[])) as traj,
            patch.object(client._cloud, "get_causal_context", AsyncMock(return_value=[])) as ctx,
        ):
            await client.get_trajectory("some-id", steps_back=2, steps_forward=3)
            await client.get_causal_context("some-id", window_ms=750)
        traj.assert_awaited_once_with("some-id", 2, 3)
        ctx.assert_awaited_once_with("some-id", 750)

    @pytest.mark.asyncio
    async def test_funnel_query_runs_on_cloud_queries(self):
        client = self._make_async_client()
        bodies: list[dict] = []

        async def _fake_request(method, path, body=None):
            bodies.append(body)
            return {"results": []}

        client._cloud._request = _fake_request  # type: ignore[assignment]
        assert await client.funnel_query(vector=[0.0] * 4) == []
        assert [b["scale_levels"] for b in bodies] == [["sequence"], ["frame"], ["patch"]]

    @pytest.mark.asyncio
    async def test_predict_and_retrieve_extended_path_scores_novelty(self):
        client = self._make_async_client()

        async def _fake_request(method, path, body=None):
            assert body["include_scores"] is True
            return _scored_response([0.0, 1.0, 0.0, 0.0])

        client._cloud._request = _fake_request  # type: ignore[assignment]
        result = await client.predict_and_retrieve(
            context_vector=[1.0, 0.0, 0.0, 0.0],
            predictor_fn=_predictor,
            current_position=(0.5, 0.5, 0.5),
        )
        assert [s.id for s in result.results] == ["p1"]
        assert result.prediction_novelty == pytest.approx(1.0)  # orthogonal: no analog

    @pytest.mark.asyncio
    async def test_predict_and_retrieve_legacy_path_works_via_query(self):
        client = self._make_async_client()

        async def _fake_request(method, path, body=None):
            assert path == "/query"
            return {
                "results": [
                    {"id": "p9", "x": 0.5, "y": 0.5, "z": 0.5, "timestamp_ms": 1, "scene_id": "s"}
                ]
            }

        client._cloud._request = _fake_request  # type: ignore[assignment]
        results = await client.predict_and_retrieve(
            context_vector=[0.0] * 4, predictor_fn=_predictor, limit=3
        )
        assert [state.id for state in results] == ["p9"]

    @pytest.mark.asyncio
    async def test_query_forwards_min_confidence(self):
        """Async mirrors the sync client: min_confidence rides to /query."""
        client = self._make_async_client()
        captured: dict = {}

        async def _fake_request(method, path, body=None):
            captured.update(body or {})
            return {"results": []}

        client._cloud._request = _fake_request  # type: ignore[assignment]
        await client.query(vector=[0.0] * 4, min_confidence=0.5)
        assert captured["min_confidence"] == 0.5

    @pytest.mark.asyncio
    async def test_query_passes_overlap_factor_through(self):
        client = self._make_async_client()
        captured: dict = {}

        async def _fake_request(method, path, body=None):
            captured.update(body or {})
            return {"results": []}

        client._cloud._request = _fake_request  # type: ignore[assignment]
        await client.query(vector=[0.0] * 4, limit=1, overlap_factor=1.7)
        assert captured["overlap_factor"] == 1.7


# ── Async client ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_async_requires_qdrant_url_without_base_url():
    with pytest.raises(ValueError, match="qdrant_url is required"):
        AsyncLociClient(vector_size=4)


@pytest.mark.asyncio
async def test_async_requires_api_key_for_cloud_mode():
    with pytest.raises(ValueError, match="cloud mode requires api_key"):
        AsyncLociClient(base_url="https://api.example.com", vector_size=4)


@pytest.mark.asyncio
async def test_async_insert_routes_through_cloud():
    client = AsyncLociClient(base_url="https://api.example.com", api_key="loci_x", vector_size=4)
    assert client._cloud is not None

    async def _fake_request(method, path, body=None):
        assert method == "POST"
        assert path == "/insert"
        assert body["scene_id"] == "async_s"
        return {"id": "async-id"}

    client._cloud._request = _fake_request  # type: ignore[assignment]

    state = WorldState(x=0.1, y=0.2, z=0.3, timestamp_ms=2000, vector=[0.0] * 4, scene_id="async_s")
    result_id = await client.insert(state)
    assert result_id == "async-id"


@pytest.mark.asyncio
async def test_async_query_routes_through_cloud():
    client = AsyncLociClient(base_url="https://api.example.com", api_key="loci_x", vector_size=4)

    async def _fake_request(method, path, body=None):
        assert path == "/query"
        assert body["overlap_factor"] == 1.5
        assert body["min_confidence"] == 0.75
        return {
            "results": [
                {"id": "pA", "x": 0.1, "y": 0.2, "z": 0.3, "timestamp_ms": 9, "scene_id": "s"}
            ]
        }

    client._cloud._request = _fake_request  # type: ignore[assignment]

    hits = await client.query(vector=[0.0] * 4, limit=1, overlap_factor=1.5, min_confidence=0.75)
    assert len(hits) == 1
    assert hits[0].id == "pA"
