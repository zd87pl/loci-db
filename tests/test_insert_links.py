"""The Qdrant insert path stores exactly what one request per causal link stored.

``insert_batch`` folds the links it knows into the upsert and batches the
remaining ``next_state_id`` patches; the predecessor lookup asks for the
newest point instead of scanning the scene.  These tests replay mixed insert
sequences through the public clients and through a literal copy of the
previous algorithm (one ``set_payload`` per link, full scene scan) on
qdrant-client's local engine and compare every stored point, and pin the
request shapes and the fallbacks with mocks.
"""

from __future__ import annotations

import contextlib
import hashlib
import random
import uuid
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct, Range

from loci import _insert_links as links
from loci._qdrant_transport import qdrant_client_kwargs
from loci.async_client import AsyncLociClient
from loci.client import LociClient
from loci.schema import WorldState
from loci.temporal.sharding import epoch_id

VECTOR_SIZE = 4
EPOCH_MS = 5000
MISSING_ID = "00000000-0000-4000-8000-000000000001"

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect in the local Qdrant")


# ── Helpers ────────────────────────────────────────────────────────────────


@pytest.fixture()
def fixed_ids(monkeypatch):
    """Deterministic ``uuid.uuid4`` so two loads assign the same ids; returns a reset function."""
    counter = [0]

    def _uuid4() -> uuid.UUID:
        counter[0] += 1
        digest = hashlib.sha256(str(counter[0]).encode()).digest()
        return uuid.UUID(bytes=digest[:16], version=4)

    monkeypatch.setattr(uuid, "uuid4", _uuid4)

    def _reset() -> None:
        counter[0] = 0

    return _reset


def _response(status: int) -> UnexpectedResponse:
    return UnexpectedResponse(
        status_code=status, reason_phrase="x", content=b"", headers=httpx.Headers()
    )


def _client(store: QdrantClient, **overrides) -> LociClient:
    kwargs: dict = {
        "qdrant_url": "http://unused:6333",
        "epoch_size_ms": EPOCH_MS,
        "vector_size": VECTOR_SIZE,
        "decay_lambda": 0.0,
    }
    kwargs.update(overrides)
    with mock.patch("loci.client.QdrantClient", return_value=store):
        return LociClient(**kwargs)


def _async_client(store: AsyncQdrantClient) -> AsyncLociClient:
    with mock.patch("loci.async_client.AsyncQdrantClient", return_value=store):
        return AsyncLociClient(
            qdrant_url="http://unused:6333",
            epoch_size_ms=EPOCH_MS,
            vector_size=VECTOR_SIZE,
            decay_lambda=0.0,
        )


def _state(i: int, ts: int, scene: str = "a", **extra) -> WorldState:
    rng = random.Random(i)
    return WorldState(
        x=rng.random(),
        y=rng.random(),
        z=rng.random(),
        timestamp_ms=ts,
        vector=[rng.random() + 0.1 for _ in range(VECTOR_SIZE)],
        scene_id=scene,
        metadata={"i": i},
        **extra,
    )


def _operations() -> list[tuple[str, object]]:
    """A mixed insert sequence: batches, single inserts, late data, ties, caller links."""
    rng = random.Random(3)
    counter = iter(range(10_000))

    def burst(count: int, t0: int, scenes: str) -> list[WorldState]:
        return [
            _state(next(counter), t0 + rng.randrange(0, 4000), rng.choice(scenes))
            for _ in range(count)
        ]

    ops: list[tuple[str, object]] = [
        ("batch", burst(40, 100_000, "abc")),
        ("single", _state(next(counter), 105_000, "a")),
        ("single", _state(next(counter), 105_500, "a")),
        # Predecessors in earlier batches, several scenes in one batch.
        ("batch", burst(60, 106_000, "abcd")),
        # Older than everything stored: no predecessor for the first of each scene.
        ("batch", burst(15, 50_000, "ab")),
        # Lands between stored points (the predecessor is not the newest stored point).
        ("batch", burst(15, 102_000, "abc")),
        # Timestamp ties: within a batch, and with points already stored.
        ("batch", [_state(next(counter), 200_000, "a") for _ in range(3)]),
        ("batch", [_state(next(counter), 200_000, "a"), _state(next(counter), 200_001, "a")]),
        ("single", _state(next(counter), 200_001, "a")),
        ("single", _state(next(counter), 200_002, "a")),
        # No scene: no chain; caller supplied links are stored and patched as given.
        (
            "batch",
            [
                _state(next(counter), 300_000, ""),
                _state(next(counter), 300_001, "", prev_state_id=MISSING_ID),
                _state(next(counter), 300_002, "", prev_state_id=MISSING_ID),
                _state(next(counter), 300_003, "", next_state_id="caller-next"),
                _state(next(counter), 300_004, "e", prev_state_id=MISSING_ID),
                _state(next(counter), 300_005, "e", next_state_id="overwritten"),
                _state(next(counter), 300_006, "e"),
            ],
        ),
        ("batch", []),
        ("batch", [_state(next(counter), 400_000, "z")]),
        # Many scenes with a stored predecessor each: the batched patch path.
        ("batch", [_state(next(counter), 500_000 + k, f"s{k}") for k in range(12)]),
        ("batch", [_state(next(counter), 600_000 + k, f"s{k % 12}") for k in range(30)]),
    ]
    return ops


def _dump(store: QdrantClient, collection: str = "loci_data") -> dict:
    points, offset = [], None
    while True:
        page, offset = store.scroll(
            collection, limit=100, with_payload=True, with_vectors=True, offset=offset
        )
        points.extend(page)
        if offset is None:
            break
    return {str(p.id): (p.payload, p.vector) for p in points}


# ── The previous algorithm, verbatim (one request per link, full scene scan) ──


def _legacy_predecessor(client: LociClient, scene_id: str, before_ms: int) -> str | None:
    if not scene_id:
        return None
    points, offset = [], None
    while True:
        page, offset = client._qdrant.scroll(
            collection_name=client._data_collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="scene_id", match=MatchValue(value=scene_id)),
                    FieldCondition(key="timestamp_ms", range=Range(lt=before_ms)),
                ]
            ),
            limit=7,
            with_vectors=False,
            offset=offset,
        )
        points.extend(page)
        if not page or offset is None:
            break
    if points:
        return str(max(points, key=lambda p: int(p.payload.get("timestamp_ms", 0))).id)
    return None


def _legacy_patch(client: LociClient, prev_id: str, next_id: str) -> None:
    with contextlib.suppress(Exception):  # best effort, as the library did
        client._qdrant.set_payload(
            collection_name=client._data_collection,
            payload={"next_state_id": next_id},
            points=[prev_id],
        )


def _legacy_payload(client: LociClient, state: WorldState) -> dict:
    ep = epoch_id(state.timestamp_ms, client._epoch_size_ms)
    t_norm = client._normalise_time(state.timestamp_ms, ep)
    return client._state_to_payload(
        state, client._hilbert.encode(state.x, state.y, state.z, t_norm)
    )


def _legacy_insert(client: LociClient, state: WorldState) -> str:
    point_id = str(uuid.uuid4())
    client._ensure_data_collection()
    payload = _legacy_payload(client, state)
    predecessor = _legacy_predecessor(client, state.scene_id, state.timestamp_ms)
    if predecessor is not None:
        payload["prev_state_id"] = predecessor
        _legacy_patch(client, predecessor, point_id)
    client._qdrant.upsert(
        collection_name=client._data_collection,
        points=[PointStruct(id=point_id, vector=state.vector, payload=payload)],
    )
    return point_id


def _legacy_insert_batch(client: LociClient, states: list[WorldState]) -> list[str]:
    client._ensure_data_collection()
    id_by_index: dict[int, str] = {}
    scene_chains: dict[str, str] = {}
    points: list[PointStruct] = []
    indexed = sorted(enumerate(states), key=lambda it: (it[1].scene_id, it[1].timestamp_ms))
    for orig_idx, state in indexed:
        point_id = str(uuid.uuid4())
        id_by_index[orig_idx] = point_id
        payload = _legacy_payload(client, state)
        if state.scene_id:
            if state.scene_id in scene_chains:
                prev_id: str | None = scene_chains[state.scene_id]
            else:
                prev_id = _legacy_predecessor(client, state.scene_id, state.timestamp_ms)
            if prev_id is not None:
                payload["prev_state_id"] = prev_id
            scene_chains[state.scene_id] = point_id
        points.append(PointStruct(id=point_id, vector=state.vector, payload=payload))
    if points:
        client._qdrant.upsert(collection_name=client._data_collection, points=points)
    for point in points:
        prev_link_id = (point.payload or {}).get("prev_state_id")
        if prev_link_id:
            _legacy_patch(client, str(prev_link_id), str(point.id))
    return [id_by_index[i] for i in range(len(states))]


def _legacy_load(fixed_ids) -> tuple[dict, list]:
    fixed_ids()
    store = QdrantClient(location=":memory:")
    client = _client(store)
    returned = [
        _legacy_insert(client, arg) if kind == "single" else _legacy_insert_batch(client, arg)
        for kind, arg in _operations()
    ]
    return _dump(store), returned


# ── Equivalence on the local engine ────────────────────────────────────────


def test_legacy_reference_builds_links(fixed_ids):
    """The reference itself stores chains (so the comparisons below are not vacuous)."""
    stored, _ = _legacy_load(fixed_ids)
    with_prev = sum(1 for payload, _ in stored.values() if payload["prev_state_id"])
    with_next = sum(1 for payload, _ in stored.values() if payload["next_state_id"])
    assert len(stored) == sum(
        1 if kind == "single" else len(arg)  # type: ignore[arg-type]
        for kind, arg in _operations()
    )
    assert with_prev > 150
    assert with_next > 150


@pytest.mark.parametrize("lookup", ["batched", "ordered", "scan"])
def test_sync_client_stores_what_per_link_requests_stored(fixed_ids, lookup):
    expected, expected_ids = _legacy_load(fixed_ids)

    fixed_ids()
    store = QdrantClient(location=":memory:")
    client = _client(store)
    client._batched_predecessor_lookup = lookup == "batched"
    client._ordered_predecessor_lookup = lookup != "scan"
    returned = [
        client.insert(arg) if kind == "single" else client.insert_batch(arg)  # type: ignore[arg-type]
        for kind, arg in _operations()
    ]

    assert returned == expected_ids
    assert _dump(store) == expected
    # The local engine supports ordered scrolls and batched queries: nothing fell back.
    assert client._batched_predecessor_lookup is (lookup == "batched")
    assert client._ordered_predecessor_lookup is (lookup != "scan")


@pytest.mark.asyncio
async def test_async_client_stores_what_per_link_requests_stored(fixed_ids):
    expected, expected_ids = _legacy_load(fixed_ids)

    fixed_ids()
    store = AsyncQdrantClient(location=":memory:")
    client = _async_client(store)
    returned = []
    for kind, arg in _operations():
        if kind == "single":
            returned.append(await client.insert(arg))  # type: ignore[arg-type]
        else:
            returned.append(await client.insert_batch(arg))  # type: ignore[arg-type]

    points, offset = [], None
    while True:
        page, offset = await store.scroll(
            "loci_data", limit=100, with_payload=True, with_vectors=True, offset=offset
        )
        points.extend(page)
        if offset is None:
            break

    assert returned == expected_ids
    assert {str(p.id): (p.payload, p.vector) for p in points} == expected
    assert client._ordered_predecessor_lookup is True
    assert client._batched_predecessor_lookup is True


def test_inputs_are_not_mutated(fixed_ids):
    store = QdrantClient(location=":memory:")
    client = _client(store)
    states = [_state(1, 1000), _state(2, 2000), _state(3, 3000)]
    client.insert_batch(states)
    assert all(s.prev_state_id is None and s.next_state_id is None for s in states)


# ── Request shapes (mock backend) ──────────────────────────────────────────


@pytest.fixture()
def mock_qdrant():
    with mock.patch("loci.client.QdrantClient") as cls:
        instance = MagicMock()
        cls.return_value = instance
        instance.get_collection.side_effect = _response(404)
        instance.scroll.return_value = ([], None)
        yield instance


@pytest.fixture()
def sync_client(mock_qdrant):
    return LociClient(qdrant_url="http://fake:6333", epoch_size_ms=EPOCH_MS, vector_size=4)


def _stored_point(point_id: str, ts: int) -> MagicMock:
    point = MagicMock()
    point.id = point_id
    point.payload = {"timestamp_ms": ts}
    return point


def _scene_of(kwargs: dict) -> str:
    return kwargs["scroll_filter"].must[0].match.value


def test_batch_sends_stored_predecessor_patches_in_one_request(sync_client, mock_qdrant):
    mock_qdrant.scroll.side_effect = lambda **kw: (
        [_stored_point(f"pred-{_scene_of(kw)}", 5)],
        None,
    )

    states = [_state(i, 10_000 + i, scene) for i, scene in enumerate("abcabc")]
    ids = sync_client.insert_batch(states)

    mock_qdrant.set_payload.assert_not_called()
    assert mock_qdrant.batch_update_points.call_count == 1
    kwargs = mock_qdrant.batch_update_points.call_args.kwargs
    assert kwargs["collection_name"] == "loci_data"
    patched = {
        op.set_payload.points[0]: op.set_payload.payload for op in kwargs["update_operations"]
    }
    # The first state of each scene follows that scene's stored predecessor.
    assert patched == {
        "pred-a": {"next_state_id": ids[0]},
        "pred-b": {"next_state_id": ids[1]},
        "pred-c": {"next_state_id": ids[2]},
    }
    # Links inside the batch are in the upsert.
    by_id = {p.id: p.payload for p in mock_qdrant.upsert.call_args.kwargs["points"]}
    assert [by_id[i]["prev_state_id"] for i in ids] == ["pred-a", "pred-b", "pred-c", *ids[:3]]
    assert [by_id[i]["next_state_id"] for i in ids] == [*ids[3:], None, None, None]
    # The patches follow the upsert.
    names = [call[0] for call in mock_qdrant.method_calls]
    assert names.index("upsert") < names.index("batch_update_points")


def test_failed_batched_patch_falls_back_to_one_request_per_link(sync_client, mock_qdrant):
    mock_qdrant.scroll.side_effect = lambda **kw: (
        [_stored_point(f"pred-{_scene_of(kw)}", 5)],
        None,
    )
    mock_qdrant.batch_update_points.side_effect = _response(404)

    def _set_payload(**kwargs):
        if kwargs["points"] == ["pred-b"]:
            raise _response(404)  # one missing predecessor must not cost the others

    mock_qdrant.set_payload.side_effect = _set_payload

    ids = sync_client.insert_batch([_state(i, 10_000 + i, scene) for i, scene in enumerate("abc")])

    assert len(ids) == 3
    patched = [
        (call.kwargs["points"], call.kwargs["payload"])
        for call in mock_qdrant.set_payload.call_args_list
    ]
    assert patched == [
        (["pred-a"], {"next_state_id": ids[0]}),
        (["pred-b"], {"next_state_id": ids[1]}),
        (["pred-c"], {"next_state_id": ids[2]}),
    ]


def test_patches_are_chunked(sync_client, mock_qdrant, monkeypatch):
    monkeypatch.setattr(links, "LINK_PATCH_CHUNK", 4)
    mock_qdrant.scroll.side_effect = lambda **kw: (
        [_stored_point(f"pred-{_scene_of(kw)}", 5)],
        None,
    )

    sync_client.insert_batch([_state(i, 10_000, f"s{i}") for i in range(10)])

    sizes = [
        len(call.kwargs["update_operations"])
        for call in mock_qdrant.batch_update_points.call_args_list
    ]
    assert sizes == [4, 4, 2]


def test_predecessor_lookup_is_one_ordered_scroll(sync_client, mock_qdrant):
    mock_qdrant.scroll.return_value = ([_stored_point("new", 900), _stored_point("old", 800)], None)

    assert sync_client._find_latest_predecessor("scene_a", 20_000) == "new"

    assert mock_qdrant.scroll.call_count == 1
    kwargs = mock_qdrant.scroll.call_args.kwargs
    assert kwargs["collection_name"] == "loci_data"
    assert kwargs["limit"] == 2
    assert kwargs["order_by"].key == "timestamp_ms"
    assert kwargs["order_by"].direction.value == "desc"
    scene, before = kwargs["scroll_filter"].must
    assert scene.match.value == "scene_a"
    assert before.range.lt == 20_000


def test_predecessor_tie_is_resolved_in_plain_scroll_order(sync_client, mock_qdrant):
    tied = [_stored_point("z-last", 900), _stored_point("a-first", 900)]
    mock_qdrant.scroll.side_effect = [
        (tied, None),  # ordered: two points share the newest timestamp
        ([_stored_point("a-first", 900), _stored_point("z-last", 900)], None),
    ]

    assert sync_client._find_latest_predecessor("scene_a", 20_000) == "a-first"

    tie_kwargs = mock_qdrant.scroll.call_args.kwargs
    assert tie_kwargs.get("order_by") is None
    assert tie_kwargs["scroll_filter"].must[1].match.value == 900


def test_ordered_lookup_rejected_by_backend_falls_back_for_good(sync_client, mock_qdrant):
    def _scroll(**kwargs):
        if kwargs.get("order_by") is not None:
            raise _response(400)  # no range index on timestamp_ms, or an old Qdrant
        return ([_stored_point("a", 100), _stored_point("latest", 900)], None)

    mock_qdrant.scroll.side_effect = _scroll

    assert sync_client._find_latest_predecessor("scene_a", 20_000) == "latest"
    assert sync_client._ordered_predecessor_lookup is False
    mock_qdrant.scroll.reset_mock()
    assert sync_client._find_latest_predecessor("scene_a", 20_000) == "latest"
    assert all(c.kwargs.get("order_by") is None for c in mock_qdrant.scroll.call_args_list)


def test_transient_failure_keeps_ordered_lookup(mock_qdrant):
    client = LociClient(
        qdrant_url="http://fake:6333", epoch_size_ms=EPOCH_MS, vector_size=4, max_retries=0
    )
    mock_qdrant.scroll.side_effect = [_response(503), _response(503)]

    # Backend unavailable: the ordered lookup and one plain scan attempt
    # fail, so there is no predecessor (as a failed scan always meant).
    assert client._find_latest_predecessor("scene_a", 20_000) is None
    assert mock_qdrant.scroll.call_count == 2
    assert client._ordered_predecessor_lookup is True
    mock_qdrant.scroll.side_effect = [([_stored_point("p", 1)], None)]
    assert client._find_latest_predecessor("scene_a", 20_000) == "p"
    assert mock_qdrant.scroll.call_args.kwargs.get("order_by") is not None


def _answer(*points: MagicMock) -> MagicMock:
    response = MagicMock()
    response.points = list(points)
    return response


def test_batch_looks_up_all_scenes_in_one_request(sync_client, mock_qdrant):
    mock_qdrant.query_batch_points.return_value = [
        _answer(_stored_point("pred-a", 9), _stored_point("older", 8)),
        _answer(),  # scene b has nothing stored
        _answer(_stored_point("z-tied", 7), _stored_point("a-tied", 7)),
    ]
    # Only the tie in scene c needs a scroll: its points in plain scroll order.
    mock_qdrant.scroll.return_value = (
        [_stored_point("a-tied", 7), _stored_point("z-tied", 7)],
        None,
    )

    ids = sync_client.insert_batch([_state(i, 10_000 + i, scene) for i, scene in enumerate("abc")])

    assert mock_qdrant.query_batch_points.call_count == 1
    kwargs = mock_qdrant.query_batch_points.call_args.kwargs
    assert kwargs["collection_name"] == "loci_data"
    asked = [
        (r.filter.must[0].match.value, r.filter.must[1].range.lt, r.limit, r.query.order_by.key)
        for r in kwargs["requests"]
    ]
    assert asked == [
        ("a", 10_000, 2, "timestamp_ms"),
        ("b", 10_001, 2, "timestamp_ms"),
        ("c", 10_002, 2, "timestamp_ms"),
    ]
    assert mock_qdrant.scroll.call_count == 1
    assert mock_qdrant.scroll.call_args.kwargs["scroll_filter"].must[1].match.value == 7
    by_id = {p.id: p.payload for p in mock_qdrant.upsert.call_args.kwargs["points"]}
    assert [by_id[i]["prev_state_id"] for i in ids] == ["pred-a", None, "a-tied"]
    assert sync_client._batched_predecessor_lookup is True


def test_batched_lookup_rejected_by_backend_falls_back_for_good(sync_client, mock_qdrant):
    mock_qdrant.query_batch_points.side_effect = _response(404)  # no query API
    mock_qdrant.scroll.side_effect = lambda **kw: (
        [_stored_point(f"pred-{_scene_of(kw)}", 5)],
        None,
    )

    ids = sync_client.insert_batch([_state(i, 10_000 + i, scene) for i, scene in enumerate("ab")])

    by_id = {p.id: p.payload for p in mock_qdrant.upsert.call_args.kwargs["points"]}
    assert [by_id[i]["prev_state_id"] for i in ids] == ["pred-a", "pred-b"]
    assert sync_client._batched_predecessor_lookup is False
    sync_client.insert_batch([_state(i, 20_000 + i, scene) for i, scene in enumerate("ab")])
    assert mock_qdrant.query_batch_points.call_count == 1


def test_batched_lookup_with_unordered_answer_is_not_trusted(sync_client, mock_qdrant):
    # A backend that ignores the order: the older point comes first.
    mock_qdrant.query_batch_points.return_value = [
        _answer(_stored_point("old", 1), _stored_point("new", 9)),
        _answer(),
    ]
    mock_qdrant.scroll.side_effect = lambda **kw: (
        ([_stored_point("old", 1), _stored_point("new", 9)], None)
        if _scene_of(kw) == "a" and kw.get("order_by") is None
        else ([], None)
        if _scene_of(kw) == "b"
        else ([_stored_point("new", 9), _stored_point("old", 1)], None)
    )

    ids = sync_client.insert_batch([_state(i, 10_000 + i, scene) for i, scene in enumerate("ab")])

    by_id = {p.id: p.payload for p in mock_qdrant.upsert.call_args.kwargs["points"]}
    assert [by_id[i]["prev_state_id"] for i in ids] == ["new", None]
    assert sync_client._batched_predecessor_lookup is False


def test_unavailable_backend_means_no_links_and_keeps_the_fast_lookups(mock_qdrant):
    client = LociClient(
        qdrant_url="http://fake:6333", epoch_size_ms=EPOCH_MS, vector_size=4, max_retries=0
    )
    mock_qdrant.query_batch_points.side_effect = _response(503)
    mock_qdrant.scroll.side_effect = _response(503)

    ids = client.insert_batch([_state(i, 10_000 + i, scene) for i, scene in enumerate("ab")])

    by_id = {p.id: p.payload for p in mock_qdrant.upsert.call_args.kwargs["points"]}
    assert [by_id[i]["prev_state_id"] for i in ids] == [None, None]
    # One batched attempt, then one lookup per scene (each with its own
    # retry budget, as before the batched lookup existed) followed by a
    # single attempt at the plain scan.
    assert mock_qdrant.query_batch_points.call_count == 1
    assert mock_qdrant.scroll.call_count == 4
    assert client._batched_predecessor_lookup is True
    assert client._ordered_predecessor_lookup is True


def test_fold_batch_links_last_patch_wins():
    def point(pid: str, prev: str | None) -> PointStruct:
        return PointStruct(
            id=pid, vector=[0.0], payload={"prev_state_id": prev, "next_state_id": None}
        )

    a, b, c = (str(uuid.UUID(int=n)) for n in (1, 2, 3))
    points = [point(a, "stored"), point(b, a), point(c, "stored")]

    assert links.fold_batch_links(points) == [("stored", c)]
    assert [p.payload["next_state_id"] for p in points] == [b, None, None]


def test_local_qdrant_gets_kept_alive_uncompressed_connections():
    for url in ("http://localhost:6333", "http://127.0.0.1:6333", "localhost:6333"):
        with mock.patch("loci.client.QdrantClient") as cls:
            LociClient(qdrant_url=url, api_key="k")
        kwargs = cls.call_args.kwargs
        assert kwargs["url"] == url
        assert kwargs["api_key"] == "k"
        assert kwargs["limits"].max_keepalive_connections > 0
        assert kwargs["limits"].max_connections is None
        # Below the 5 s after which the Qdrant server closes an idle connection.
        assert kwargs["limits"].keepalive_expiry < 5.0
        # Compressed (chunked) responses stall on kept-alive loopback connections.
        assert kwargs["metadata"] == {"Accept-Encoding": "identity"}

        with mock.patch("loci.async_client.AsyncQdrantClient") as async_cls:
            AsyncLociClient(qdrant_url=url)
        assert async_cls.call_args.kwargs["limits"].max_keepalive_connections > 0
        assert async_cls.call_args.kwargs["metadata"] == {"Accept-Encoding": "identity"}


def test_remote_qdrant_keeps_client_defaults():
    for url in ("https://qdrant.example.com:6333", "http://10.0.0.5:6333", "http://[::1]:6333"):
        with mock.patch("loci.client.QdrantClient") as cls:
            LociClient(qdrant_url=url, api_key="k")
        assert cls.call_args.kwargs == {"url": url, "api_key": "k"}

        with mock.patch("loci.async_client.AsyncQdrantClient") as async_cls:
            AsyncLociClient(qdrant_url=url)
        assert async_cls.call_args.kwargs == {"url": url, "api_key": None}


def test_local_settings_reach_the_http_client():
    """qdrant-client applies the limits and the header to its httpx client (no request sent)."""
    url = "http://localhost:6333"
    backend = QdrantClient(url=url, check_compatibility=False, **qdrant_client_kwargs(url))
    try:
        http = backend._client.openapi_client.client._client
        assert http.headers["accept-encoding"] == "identity"
        assert http._transport._pool._max_keepalive_connections > 0
    finally:
        backend.close()


@pytest.mark.asyncio
async def test_async_batch_sends_stored_predecessor_patches_in_one_request():
    with mock.patch("loci.async_client.AsyncQdrantClient") as cls:
        instance = MagicMock()
        cls.return_value = instance
        instance.get_collection = AsyncMock(side_effect=_response(404))
        instance.create_collection = AsyncMock()
        instance.create_payload_index = AsyncMock()
        instance.upsert = AsyncMock()
        instance.set_payload = AsyncMock()
        instance.batch_update_points = AsyncMock(side_effect=_response(404))
        instance.scroll = AsyncMock(
            side_effect=lambda **kw: ([_stored_point(f"pred-{_scene_of(kw)}", 5)], None)
        )
        client = AsyncLociClient(
            qdrant_url="http://fake:6333", epoch_size_ms=EPOCH_MS, vector_size=4
        )

        ids = await client.insert_batch(
            [_state(i, 10_000 + i, scene) for i, scene in enumerate("abab")]
        )

    assert instance.batch_update_points.await_count == 1
    operations = instance.batch_update_points.call_args.kwargs["update_operations"]
    assert [(op.set_payload.points, op.set_payload.payload) for op in operations] == [
        (["pred-a"], {"next_state_id": ids[0]}),
        (["pred-b"], {"next_state_id": ids[1]}),
    ]
    # The batched request failed: each link was then patched on its own.
    assert [c.kwargs["points"] for c in instance.set_payload.call_args_list] == [
        ["pred-a"],
        ["pred-b"],
    ]
    by_id = {p.id: p.payload for p in instance.upsert.call_args.kwargs["points"]}
    assert by_id[ids[0]]["next_state_id"] == ids[2]
    assert by_id[ids[1]]["next_state_id"] == ids[3]
