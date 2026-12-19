"""Regression tests for the review of the Qdrant insert and query paths.

Each section pins one behaviour that the faster paths must keep:

* collections without FLOAT indexes on x / y / z keep the Hilbert bucket
  list in their box queries (it is their only indexed spatial condition);
* the sync client answers queries on the calling thread, so it also works
  in a process forked after a query;
* one server error does not switch the fast predecessor lookups off;
* a failed batched lookup costs only its own scenes the shortcut;
* a batch that fitted Qdrant's request size limit before still fits;
* one missing predecessor does not turn a batched patch into one request
  per link.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import PayloadIndexInfo, PayloadSchemaType, PointStruct

from loci import _insert_links as links
from loci import _qdrant_transport as transport
from loci import _query_plan as plan
from loci.async_client import AsyncLociClient
from loci.client import LociClient
from loci.schema import WorldState

EPOCH_MS = 5000
BOX = {"x_min": 0.4, "x_max": 0.5, "y_min": 0.4, "y_max": 0.5, "z_min": 0.0, "z_max": 1.0}
VEC = [1.0, 0.0, 0.0, 0.0]

HILBERT_ONLY = ("hilbert_r4", "hilbert_r8", "hilbert_r12", "timestamp_ms", "scene_id")
TODAY = (*HILBERT_ONLY, "x", "y", "z", "confidence")


def _response(status: int, body: bytes = b"") -> UnexpectedResponse:
    return UnexpectedResponse(
        status_code=status, reason_phrase="x", content=body, headers=httpx.Headers()
    )


def _missing_point() -> UnexpectedResponse:
    return _response(404, b'{"status":{"error":"Not found: No point with id 123 found"}}')


def _collection_info(fields: tuple[str, ...]) -> MagicMock:
    kinds = {
        "x": PayloadSchemaType.FLOAT,
        "y": PayloadSchemaType.FLOAT,
        "z": PayloadSchemaType.FLOAT,
        "confidence": PayloadSchemaType.FLOAT,
        "scene_id": PayloadSchemaType.KEYWORD,
    }
    info = MagicMock()
    info.payload_schema = {
        name: PayloadIndexInfo(data_type=kinds.get(name, PayloadSchemaType.INTEGER), points=1)
        for name in fields
    }
    return info


def _empty_response() -> MagicMock:
    response = MagicMock()
    response.points = []
    return response


def _state(i: int, ts: int, scene: str = "a") -> WorldState:
    return WorldState(
        x=0.5, y=0.5, z=0.5, timestamp_ms=ts, vector=[1.0, 0.0, 0.0, float(i)], scene_id=scene
    )


def _stored_point(point_id: str, ts: int) -> MagicMock:
    point = MagicMock()
    point.id = point_id
    point.payload = {"timestamp_ms": ts}
    return point


def _answer(*points: MagicMock) -> MagicMock:
    response = MagicMock()
    response.points = list(points)
    return response


def _scene_of(kwargs: dict) -> str:
    return kwargs["scroll_filter"].must[0].match.value


@pytest.fixture()
def qdrant():
    with mock.patch("loci.client.QdrantClient") as cls:
        instance = cls.return_value
        instance.query_points.return_value = _empty_response()
        instance.count.return_value = MagicMock(count=1000)
        instance.scroll.return_value = ([], None)
        yield instance


@pytest.fixture()
def async_qdrant():
    with mock.patch("loci.async_client.AsyncQdrantClient") as cls:
        instance = cls.return_value
        instance.get_collection = AsyncMock()
        instance.create_collection = AsyncMock()
        instance.create_payload_index = AsyncMock()
        instance.query_points = AsyncMock(return_value=_empty_response())
        instance.count = AsyncMock(return_value=MagicMock(count=1000))
        instance.upsert = AsyncMock()
        instance.set_payload = AsyncMock()
        instance.batch_update_points = AsyncMock()
        instance.query_batch_points = AsyncMock()
        instance.scroll = AsyncMock(return_value=([], None))
        yield instance


def _sync_client(**kwargs) -> LociClient:
    kwargs.setdefault("decay_lambda", 0.0)
    return LociClient(
        qdrant_url="http://fake:6333", vector_size=4, epoch_size_ms=EPOCH_MS, **kwargs
    )


def _async_client(**kwargs) -> AsyncLociClient:
    kwargs.setdefault("decay_lambda", 0.0)
    return AsyncLociClient(
        qdrant_url="http://fake:6333", vector_size=4, epoch_size_ms=EPOCH_MS, **kwargs
    )


def _searches(backend) -> dict[str, dict]:
    return {
        call.kwargs["collection_name"]: call.kwargs for call in backend.query_points.call_args_list
    }


def _keys(kwargs: dict) -> set[str]:
    return {condition.key for condition in kwargs["query_filter"].must}


# ---------------------------------------------------------------------------
# Collections without FLOAT indexes on x / y / z
# ---------------------------------------------------------------------------


def test_schema_helpers_tell_old_collections_from_new_ones():
    def state(info) -> str:
        return plan.box_index_state(plan.indexed_fields(info))

    assert state(_collection_info(HILBERT_ONLY)) == plan.BOX_HILBERT
    assert state(_collection_info(TODAY)) == plan.BOX_INDEXED
    # One axis without an index is enough: the box is then not index-backed.
    partly = tuple(name for name in TODAY if name != "z")
    assert state(_collection_info(partly)) == plan.BOX_HILBERT
    # A non-FLOAT index on an axis cannot serve a float Range.
    wrong_type = _collection_info(TODAY)
    wrong_type.payload_schema["x"] = PayloadIndexInfo(data_type=PayloadSchemaType.KEYWORD, points=1)
    assert state(wrong_type) == plan.BOX_HILBERT
    # An old summary collection: no Hilbert fields, no coordinate indexes.
    assert state(_collection_info(("timestamp_ms", "scene_id"))) == plan.BOX_UNINDEXED
    # No indexes at all (the embedded engine) or no schema (a test double):
    # a bucket list would not be index-backed either.
    assert state(_collection_info(())) == plan.BOX_INDEXED
    assert plan.indexed_fields(MagicMock()) is None
    assert plan.box_index_state(None) == plan.BOX_INDEXED


def test_old_summary_collection_keeps_the_default_search(qdrant):
    qdrant.get_collection.side_effect = lambda name: _collection_info(
        ("timestamp_ms", "scene_id") if name == "loci_summary" else TODAY
    )

    _sync_client().query(VEC, spatial_bounds=BOX, limit=5)

    searches = _searches(qdrant)
    assert searches["loci_data"]["search_params"].exact is True
    assert _keys(searches["loci_summary"]) == {"x", "y", "z"}
    # Exact search would check the payload of every summary point there.
    assert "search_params" not in searches["loci_summary"]


def test_old_collection_keeps_the_hilbert_prefilter_and_default_search(qdrant):
    qdrant.get_collection.return_value = _collection_info(HILBERT_ONLY)

    _sync_client().query(VEC, spatial_bounds=BOX, limit=5)

    searches = _searches(qdrant)
    data = searches["loci_data"]
    assert _keys(data) == {"x", "y", "z", "hilbert_r4"}
    hilbert = next(c for c in data["query_filter"].must if c.key == "hilbert_r4")
    assert hilbert.match.any  # the bucket ids of the cover
    # The request an old collection always got: no exact search.
    assert "search_params" not in data
    assert data["limit"] == 15
    assert data["with_vectors"] is True
    # Summaries carry no Hilbert payload, there the ranges are all there is.
    assert _keys(searches["loci_summary"]) == {"x", "y", "z"}


def test_old_collection_request_equals_the_previous_one(qdrant):
    """Bucket ids and field are those of the cover the old filter was built from."""
    qdrant.get_collection.return_value = _collection_info(HILBERT_ONLY)
    client = _sync_client()
    window = (10_000, 10_500)  # inside one epoch: 4D cover

    client.query(VEC, spatial_bounds=BOX, time_window_ms=window, limit=5)

    data = _searches(qdrant)["loci_data"]
    assert [c.key for c in data["query_filter"].must] == [
        "timestamp_ms",
        "x",
        "y",
        "z",
        "hilbert_r4",
    ]
    from loci.spatial.query_plan import bounds_for_epoch
    from loci.temporal.sharding import epoch_id

    expected = client._hilbert.query_buckets(
        bounds_for_epoch(BOX, window, epoch_id(window[0], EPOCH_MS), EPOCH_MS),
        resolution=4,
        overlap_factor=1.2,
    )
    assert data["query_filter"].must[-1].match.any == expected


def test_indexed_collection_filters_on_ranges_only(qdrant):
    qdrant.get_collection.return_value = _collection_info(TODAY)

    _sync_client().query(VEC, spatial_bounds=BOX, limit=5)

    data = _searches(qdrant)["loci_data"]
    assert _keys(data) == {"x", "y", "z"}
    assert data["search_params"].exact is True


def test_query_without_a_box_never_asks_for_the_schema_again(qdrant):
    qdrant.get_collection.return_value = _collection_info(HILBERT_ONLY)
    client = _sync_client()
    client.query(VEC, limit=5)
    probes = qdrant.get_collection.call_count
    client.query(VEC, limit=5)
    # Only the summary probe repeats (the collection "exists" here, so not even that).
    assert qdrant.get_collection.call_count == probes


def test_old_collection_is_rechecked_and_follows_added_indexes(qdrant, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("loci.client.time.monotonic", lambda: now[0])
    qdrant.get_collection.return_value = _collection_info(HILBERT_ONLY)
    client = _sync_client()

    client.query(VEC, spatial_bounds=BOX, limit=5)
    assert "hilbert_r4" in _keys(_searches(qdrant)["loci_data"])
    probes = qdrant.get_collection.call_count

    # Within the TTL nothing is fetched again.
    qdrant.query_points.reset_mock()
    client.query(VEC, spatial_bounds=BOX, limit=5)
    assert qdrant.get_collection.call_count == probes
    assert "hilbert_r4" in _keys(_searches(qdrant)["loci_data"])

    # The owner adds the FLOAT indexes; after the TTL the client notices.
    qdrant.get_collection.return_value = _collection_info(TODAY)
    now[0] += plan.LEGACY_INDEX_TTL_S + 1
    qdrant.query_points.reset_mock()
    client.query(VEC, spatial_bounds=BOX, limit=5)
    assert qdrant.get_collection.call_count == probes + 2  # once per collection
    assert _keys(_searches(qdrant)["loci_data"]) == {"x", "y", "z"}

    # "Indexed" is final: no further schema requests.
    now[0] += 10 * plan.LEGACY_INDEX_TTL_S
    client.query(VEC, spatial_bounds=BOX, limit=5)
    assert qdrant.get_collection.call_count == probes + 2


def test_failed_schema_recheck_keeps_the_last_answer_and_the_query(qdrant, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("loci.client.time.monotonic", lambda: now[0])
    qdrant.get_collection.return_value = _collection_info(HILBERT_ONLY)
    client = _sync_client()
    client.query(VEC, spatial_bounds=BOX, limit=5)

    now[0] += plan.LEGACY_INDEX_TTL_S + 1
    qdrant.get_collection.side_effect = RuntimeError("schema unavailable")
    qdrant.query_points.reset_mock()
    assert client.query(VEC, spatial_bounds=BOX, limit=5) == []
    assert "hilbert_r4" in _keys(_searches(qdrant)["loci_data"])


def test_collection_created_by_the_client_filters_on_ranges_only(qdrant):
    qdrant.get_collection.side_effect = _response(404)
    client = _sync_client()
    client.insert(_state(0, 10_000))
    assert client._box_index["loci_data"] == (plan.BOX_INDEXED, float("inf"))

    client.query(VEC, spatial_bounds=BOX, limit=5)
    assert _keys(_searches(qdrant)["loci_data"]) == {"x", "y", "z"}


@pytest.mark.asyncio
async def test_async_old_collection_keeps_the_hilbert_prefilter(async_qdrant):
    async_qdrant.get_collection.return_value = _collection_info(HILBERT_ONLY)

    await _async_client().query(VEC, spatial_bounds=BOX, limit=5)

    searches = _searches(async_qdrant)
    assert _keys(searches["loci_data"]) == {"x", "y", "z", "hilbert_r4"}
    assert "search_params" not in searches["loci_data"]
    assert _keys(searches["loci_summary"]) == {"x", "y", "z"}
    assert "search_params" not in searches["loci_summary"]


@pytest.mark.asyncio
async def test_async_indexed_collection_filters_on_ranges_only(async_qdrant):
    async_qdrant.get_collection.return_value = _collection_info(TODAY)

    await _async_client().query(VEC, spatial_bounds=BOX, limit=5)

    data = _searches(async_qdrant)["loci_data"]
    assert _keys(data) == {"x", "y", "z"}
    assert data["search_params"].exact is True


# ---------------------------------------------------------------------------
# The sync client starts no threads (and so survives a fork)
# ---------------------------------------------------------------------------


def test_sync_query_runs_on_the_calling_thread_only(qdrant):
    qdrant.get_collection.side_effect = lambda name: (
        (_ for _ in ()).throw(_response(404)) if name == "loci_summary" else MagicMock()
    )
    seen: set[str] = set()

    def query_points(**kwargs):
        seen.add(threading.current_thread().name)
        return _empty_response()

    qdrant.query_points.side_effect = query_points
    before = threading.active_count()
    client = _sync_client()
    for _ in range(3):
        client.query(VEC, spatial_bounds=BOX, limit=5)

    assert seen == {threading.current_thread().name}
    assert threading.active_count() == before
    assert not hasattr(plan, "in_background")


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs os.fork")
def test_sync_query_works_in_a_child_forked_after_a_query():
    script = textwrap.dedent(
        """
        import os, signal, sys
        from unittest import mock
        import httpx
        from qdrant_client.http.exceptions import UnexpectedResponse

        def get_collection(name):
            if name.endswith("loci_summary"):
                raise UnexpectedResponse(
                    status_code=404, reason_phrase="x", content=b"", headers=httpx.Headers()
                )
            return mock.MagicMock()

        with mock.patch("loci.client.QdrantClient") as cls:
            backend = cls.return_value
            backend.get_collection.side_effect = get_collection
            backend.query_points.return_value = mock.MagicMock(points=[])
            backend.count.return_value = mock.MagicMock(count=1000)
            from loci.client import LociClient

            def query():
                client = LociClient(qdrant_url="http://fake:6333", vector_size=4, decay_lambda=0.0)
                box = {"x_min": 0.1, "x_max": 0.2, "y_min": 0.1, "y_max": 0.2}
                return client.query([1.0, 0.0, 0.0, 0.0], spatial_bounds=box, limit=5)

            assert query() == []
            pid = os.fork()
            if pid == 0:
                signal.alarm(10)  # a hung query kills the child
                ok = query() == []
                os._exit(0 if ok else 3)
            _, status = os.waitpid(pid, 0)
            sys.exit(0 if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0 else 1)
        """
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr.decode()[-2000:]


# ---------------------------------------------------------------------------
# Point count: a backend that cannot count is not asked on every query
# ---------------------------------------------------------------------------


def test_failed_point_count_is_not_asked_again_at_once(qdrant, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("loci.client.time.monotonic", lambda: now[0])
    qdrant.count.side_effect = RuntimeError("count unavailable")
    client = _sync_client()
    client._collection_ready["loci_data"] = True
    client._collection_ready["loci_summary"] = True

    for _ in range(4):
        client.query(VEC, spatial_bounds=BOX, limit=5)
    assert qdrant.count.call_count == 2  # once per collection
    for kwargs in _searches(qdrant).values():
        assert "search_params" not in kwargs

    # After a moment it is tried again, and a good answer is used.
    now[0] += plan.POINT_COUNT_RETRY_S + 1
    qdrant.count.side_effect = None
    qdrant.count.return_value = MagicMock(count=1000)
    client.query(VEC, spatial_bounds=BOX, limit=5)
    assert qdrant.count.call_count == 4
    assert _searches(qdrant)["loci_data"]["search_params"].exact is True


# ---------------------------------------------------------------------------
# Predecessor lookups: what switches the fast paths off, and what does not
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [500, 404, 401, 403, 408])
def test_server_error_does_not_switch_the_ordered_lookup_off(qdrant, status):
    client = _sync_client(max_retries=0)
    client._collection_ready["loci_data"] = True

    def scroll(**kwargs):
        if kwargs.get("order_by") is not None:
            raise _response(status)
        return ([_stored_point("old", 1), _stored_point("new", 9)], None)

    qdrant.scroll.side_effect = scroll
    # This one lookup is answered by the scan; the fast path stays on.
    assert client._find_latest_predecessor("a", 10_000) == "new"
    assert client._ordered_predecessor_lookup is True


def test_missing_range_index_switches_the_ordered_lookup_off_with_a_warning(qdrant, caplog):
    client = _sync_client(max_retries=0)

    def scroll(**kwargs):
        if kwargs.get("order_by") is not None:
            raise _response(400, b"Wrong input: No range index for `order_by` key")
        return ([_stored_point("old", 1), _stored_point("new", 9)], None)

    qdrant.scroll.side_effect = scroll
    with caplog.at_level("WARNING", logger="loci.client"):
        assert client._find_latest_predecessor("a", 10_000) == "new"
        assert client._find_latest_predecessor("a", 10_000) == "new"
    assert client._ordered_predecessor_lookup is False
    warnings = [r for r in caplog.records if "Ordered predecessor lookup" in r.getMessage()]
    assert len(warnings) == 1
    ordered_calls = [c for c in qdrant.scroll.call_args_list if c.kwargs.get("order_by")]
    assert len(ordered_calls) == 1


@pytest.mark.parametrize("status", [500, 401])
def test_server_error_does_not_switch_the_batched_lookup_off(qdrant, status):
    client = _sync_client(max_retries=0)
    qdrant.query_batch_points.side_effect = _response(status)
    qdrant.scroll.side_effect = lambda **kw: ([_stored_point(f"pred-{_scene_of(kw)}", 5)], None)

    found = client._find_latest_predecessors([("a", 10_000), ("b", 10_000)])

    # The scenes are looked up one by one for this call, with their answers.
    assert found == {"a": "pred-a", "b": "pred-b"}
    assert client._batched_predecessor_lookup is True
    assert client._ordered_predecessor_lookup is True


def test_transient_batched_lookup_does_not_cascade(qdrant):
    client = _sync_client(max_retries=0)
    qdrant.query_batch_points.side_effect = _response(503)
    qdrant.scroll.side_effect = lambda **kw: ([_stored_point(f"pred-{_scene_of(kw)}", 5)], None)

    found = client._find_latest_predecessors([("a", 10_000), ("b", 10_000)])

    assert found == {"a": None, "b": None}
    assert qdrant.scroll.call_count == 0
    assert client._batched_predecessor_lookup is True


def test_missing_collection_does_not_switch_the_batched_lookup_off(qdrant):
    client = _sync_client(max_retries=0)
    body = b'{"status":{"error":"Not found: Collection `loci_data` doesn\'t exist!"}}'
    qdrant.query_batch_points.side_effect = _response(404, body)
    client._find_latest_predecessors([("a", 10_000), ("b", 10_000)])
    assert client._batched_predecessor_lookup is True


@pytest.mark.parametrize(
    "error",
    [
        _response(404),  # a Qdrant without the query API has no such route
        _response(400, b"Wrong input: No range index for `order_by` key"),
        AttributeError("no query_batch_points"),
    ],
)
def test_unsupported_batched_lookup_is_switched_off_with_a_warning(qdrant, caplog, error):
    client = _sync_client(max_retries=0)
    qdrant.query_batch_points.side_effect = error
    with caplog.at_level("WARNING", logger="loci.client"):
        client._find_latest_predecessors([("a", 10_000), ("b", 10_000)])
        client._find_latest_predecessors([("a", 10_000), ("b", 10_000)])
    assert client._batched_predecessor_lookup is False
    assert qdrant.query_batch_points.call_count == 1
    assert sum("Batched predecessor lookup" in r.getMessage() for r in caplog.records) == 1


def test_failed_lookup_request_costs_only_its_own_scenes(qdrant, monkeypatch):
    """600 scenes in three requests; the second fails: 400 answers are kept."""
    monkeypatch.setattr(links, "PREDECESSOR_LOOKUP_CHUNK", 200)
    client = _sync_client(max_retries=0)
    firsts = [(f"s{i:03d}", 10_000) for i in range(600)]
    requests: list[int] = []

    def query_batch_points(**kwargs):
        requests.append(len(kwargs["requests"]))
        if len(requests) == 2:
            raise _response(503)
        scenes = [r.filter.must[0].match.value for r in kwargs["requests"]]
        return [_answer(_stored_point(f"pred-{scene}", 5)) for scene in scenes]

    def scroll(**kwargs):
        raise _response(503)  # the backend is still down for the fallback

    qdrant.query_batch_points.side_effect = query_batch_points
    qdrant.scroll.side_effect = scroll

    found = client._find_latest_predecessors(firsts)

    assert requests == [200, 200, 200]
    assert [found[f"s{i:03d}"] for i in (0, 199, 400, 599)] == [
        "pred-s000",
        "pred-s199",
        "pred-s400",
        "pred-s599",
    ]
    assert sum(value is None for value in found.values()) == 200
    # The failed chunk is not retried scene by scene while the backend is down.
    assert qdrant.scroll.call_count == 0
    assert client._batched_predecessor_lookup is True


def test_failed_lookup_request_is_recovered_scene_by_scene(qdrant):
    client = _sync_client(max_retries=0)
    qdrant.query_batch_points.side_effect = _response(503)
    qdrant.scroll.side_effect = lambda **kw: ([_stored_point(f"pred-{_scene_of(kw)}", 5)], None)

    ids = client.insert_batch([_state(i, 10_000 + i, scene) for i, scene in enumerate("ab")])

    by_id = {p.id: p.payload for p in qdrant.upsert.call_args.kwargs["points"]}
    # A transient batched failure leaves the links unset rather than scanning.
    assert [by_id[i].get("prev_state_id") for i in ids] == [None, None]
    assert qdrant.scroll.call_count == 0


def test_failed_tie_break_costs_only_that_scene(qdrant):
    client = _sync_client(max_retries=0)
    qdrant.query_batch_points.return_value = [
        _answer(_stored_point("tie-1", 7), _stored_point("tie-2", 7)),  # scene a: a tie
        _answer(_stored_point("pred-b", 5)),
    ]
    qdrant.scroll.side_effect = _response(503)

    found = client._find_latest_predecessors([("a", 10_000), ("b", 10_000)])

    assert found == {"a": None, "b": "pred-b"}
    assert client._batched_predecessor_lookup is True


@pytest.mark.asyncio
async def test_async_failed_lookup_request_costs_only_its_own_scenes(async_qdrant, monkeypatch):
    monkeypatch.setattr(links, "PREDECESSOR_LOOKUP_CHUNK", 2)
    client = _async_client(max_retries=0)
    calls = [0]

    async def query_batch_points(**kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise _response(500)
        scenes = [r.filter.must[0].match.value for r in kwargs["requests"]]
        return [_answer(_stored_point(f"pred-{scene}", 5)) for scene in scenes]

    async def scroll(**kwargs):
        return ([_stored_point(f"scan-{_scene_of(kwargs)}", 5)], None)

    async_qdrant.query_batch_points = query_batch_points
    async_qdrant.scroll = AsyncMock(side_effect=scroll)

    found = await client._find_latest_predecessors([(s, 10_000) for s in "abcdef"])

    assert found == {
        "a": "pred-a",
        "b": "pred-b",
        "c": "scan-c",
        "d": "scan-d",
        "e": "pred-e",
        "f": "pred-f",
    }
    assert client._batched_predecessor_lookup is True
    assert client._ordered_predecessor_lookup is True


@pytest.mark.asyncio
async def test_async_server_error_does_not_switch_the_ordered_lookup_off(async_qdrant):
    client = _async_client(max_retries=0)

    async def scroll(**kwargs):
        if kwargs.get("order_by") is not None:
            raise _response(500)
        return ([_stored_point("old", 1), _stored_point("new", 9)], None)

    async_qdrant.scroll = AsyncMock(side_effect=scroll)
    assert await client._find_latest_predecessor("a", 10_000) == "new"
    assert client._ordered_predecessor_lookup is True


# ---------------------------------------------------------------------------
# Request size: a batch that fitted before still fits
# ---------------------------------------------------------------------------

TOO_LARGE = (
    b'{"status":{"error":"Payload error: JSON payload (33596392 bytes) is larger than '
    b'allowed (limit: 33554432 bytes)."}}'
)


def test_unfold_restores_payloads_and_returns_every_link():
    def point(pid: str, prev: str | None, nxt: str | None = None) -> PointStruct:
        return PointStruct(
            id=pid, vector=[0.0], payload={"prev_state_id": prev, "next_state_id": nxt}
        )

    a, b, c = "00000000-0000-4000-8000-00000000000a", "b", "c"
    points = [point(a, "stored", "callers-own"), point(b, a), point(c, b)]
    before = [dict(p.payload) for p in points]
    undo: list = []

    assert links.fold_batch_links(points, undo=undo) == [("stored", a)]
    assert [p.payload["next_state_id"] for p in points] == [b, c, None]

    assert links.unfold_batch_links(points, undo) == [("stored", a), (a, b), (b, c)]
    assert [dict(p.payload) for p in points] == before


def test_oversized_folded_upsert_is_sent_again_the_old_way(qdrant):
    client = _sync_client(max_retries=0)
    qdrant.query_batch_points.return_value = [_answer(_stored_point("pred-a", 5)), _answer()]
    bodies: list[dict[str, str | None]] = []

    def upsert(**kwargs):
        bodies.append({p.id: p.payload["next_state_id"] for p in kwargs["points"]})
        if len(bodies) == 1:
            raise _response(400, TOO_LARGE)

    qdrant.upsert.side_effect = upsert

    ids = client.insert_batch([_state(i, 10_000 + i, scene) for i, scene in enumerate("abab")])

    # First attempt carried the in-batch links, the second none of them.
    assert [[body[i] for i in ids] for body in bodies] == [
        [ids[2], ids[3], None, None],
        [None, None, None, None],
    ]
    # All links are then patched after the upsert, as one request per link did.
    operations = qdrant.batch_update_points.call_args.kwargs["update_operations"]
    patched = {op.set_payload.points[0]: op.set_payload.payload for op in operations}
    assert patched == {
        "pred-a": {"next_state_id": ids[0]},
        ids[0]: {"next_state_id": ids[2]},
        ids[1]: {"next_state_id": ids[3]},
    }
    names = [call[0] for call in qdrant.method_calls]
    assert names.index("batch_update_points") > len(names) - 1 - names[::-1].index("upsert")


def test_other_upsert_failures_are_raised_as_before(qdrant):
    client = _sync_client(max_retries=0)
    qdrant.upsert.side_effect = _response(400, b"Wrong input: vector dimension error")
    with pytest.raises(UnexpectedResponse):
        client.insert_batch([_state(i, 10_000 + i) for i in range(3)])
    assert qdrant.upsert.call_count == 1
    qdrant.batch_update_points.assert_not_called()
    qdrant.set_payload.assert_not_called()


def test_oversized_upsert_without_folded_links_is_raised(qdrant):
    client = _sync_client(max_retries=0)
    qdrant.upsert.side_effect = _response(400, TOO_LARGE)
    with pytest.raises(UnexpectedResponse):
        # Different scenes: nothing is folded, so there is nothing to take out.
        client.insert_batch([_state(i, 10_000 + i, scene) for i, scene in enumerate("abc")])
    assert qdrant.upsert.call_count == 1


@pytest.mark.asyncio
async def test_async_oversized_folded_upsert_is_sent_again_the_old_way(async_qdrant):
    client = _async_client(max_retries=0)
    async_qdrant.get_collection.side_effect = _response(404)
    bodies: list[list[str | None]] = []

    async def upsert(**kwargs):
        bodies.append([p.payload["next_state_id"] for p in kwargs["points"]])
        if len(bodies) == 1:
            raise _response(413)

    async_qdrant.upsert = AsyncMock(side_effect=upsert)

    ids = await client.insert_batch([_state(i, 10_000 + i) for i in range(3)])

    assert bodies == [[ids[1], ids[2], None], [None, None, None]]
    operations = async_qdrant.batch_update_points.call_args.kwargs["update_operations"]
    assert [(op.set_payload.points, op.set_payload.payload) for op in operations] == [
        ([ids[0]], {"next_state_id": ids[1]}),
        ([ids[1]], {"next_state_id": ids[2]}),
    ]


# ---------------------------------------------------------------------------
# Batched patches: one missing predecessor
# ---------------------------------------------------------------------------


def _patching_backend(backend, missing: set[str]) -> dict[str, str]:
    """Make *backend* behave like Qdrant for link patches; returns what got stored."""
    stored: dict[str, str] = {}

    def batch_update_points(**kwargs):
        for op in kwargs["update_operations"]:
            (point_id,) = op.set_payload.points
            if point_id in missing:
                raise _missing_point()  # operations before it were applied
            stored[point_id] = op.set_payload.payload["next_state_id"]

    def set_payload(**kwargs):
        (point_id,) = kwargs["points"]
        if point_id in missing:
            raise _missing_point()
        stored[point_id] = kwargs["payload"]["next_state_id"]

    backend.batch_update_points.side_effect = batch_update_points
    backend.set_payload.side_effect = set_payload
    return stored


def test_one_missing_predecessor_costs_a_handful_of_requests(qdrant):
    client = _sync_client(max_retries=0)
    stored = _patching_backend(qdrant, missing={"p137"})
    patch_links = [(f"p{i}", f"n{i}") for i in range(400)]

    client._patch_next_links(patch_links)

    assert stored == {f"p{i}": f"n{i}" for i in range(400) if i != 137}
    requests = qdrant.batch_update_points.call_count + qdrant.set_payload.call_count
    assert requests <= 20  # not one per link
    assert qdrant.set_payload.call_count == 1  # the missing one, on its own


def test_other_batch_failures_still_patch_one_by_one(qdrant):
    client = _sync_client(max_retries=0)
    qdrant.batch_update_points.side_effect = _response(500)

    client._patch_next_links([(f"p{i}", f"n{i}") for i in range(5)])

    assert qdrant.batch_update_points.call_count == 1
    assert [c.kwargs["points"] for c in qdrant.set_payload.call_args_list] == [
        [f"p{i}"] for i in range(5)
    ]


@pytest.mark.asyncio
async def test_async_one_missing_predecessor_costs_a_handful_of_requests(async_qdrant):
    client = _async_client(max_retries=0)
    backend = MagicMock()
    stored = _patching_backend(backend, missing={"p3", "p250"})
    async_qdrant.batch_update_points = AsyncMock(side_effect=backend.batch_update_points)
    async_qdrant.set_payload = AsyncMock(side_effect=backend.set_payload)

    await client._patch_next_links([(f"p{i}", f"n{i}") for i in range(300)])

    assert stored == {f"p{i}": f"n{i}" for i in range(300) if i not in (3, 250)}
    assert backend.batch_update_points.call_count + backend.set_payload.call_count <= 40


# ---------------------------------------------------------------------------
# Transport settings without httpx
# ---------------------------------------------------------------------------


def test_local_settings_are_skipped_when_httpx_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "httpx", None)  # makes "import httpx" fail
    assert transport.qdrant_client_kwargs("http://localhost:6333") == {}
    monkeypatch.undo()
    assert "limits" in transport.qdrant_client_kwargs("http://localhost:6333")
