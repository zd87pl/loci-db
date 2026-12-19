"""Shared pieces of the Qdrant insert path of ``LociClient`` and ``AsyncLociClient``.

Pure helpers only (no I/O), so both clients build exactly the same requests:

* folding the causal links that are known inside one ``insert_batch`` call
  into the upsert payloads,
* the batched ``next_state_id`` patches for predecessors outside the batch,
* picking the latest predecessor from an ordered scroll, or from one batched
  query for all scenes of a batch.

None of this changes what ends up stored: the same points, ids, payload
fields and values as one ``set_payload`` request per link produced.
"""

from __future__ import annotations

import json
from typing import Any

from qdrant_client import models as _models
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    Range,
    SetPayload,
    SetPayloadOperation,
)

# ``order_by`` scrolls need qdrant-client and Qdrant >= 1.8; without them the
# predecessor lookup falls back to a full scan of the scene.
ORDERED_SCROLL_AVAILABLE = hasattr(_models, "OrderBy") and hasattr(_models, "Direction")
# Several lookups in one request need the query API (qdrant-client and
# Qdrant >= 1.10); without it there is one ordered scroll per scene.
BATCHED_LOOKUP_AVAILABLE = (
    ORDERED_SCROLL_AVAILABLE
    and hasattr(_models, "OrderByQuery")
    and hasattr(_models, "QueryRequest")
)

# ``next_state_id`` patches sent per ``batch_update_points`` request.
LINK_PATCH_CHUNK = 500

# Predecessor lookups sent per ``query_batch_points`` request.
PREDECESSOR_LOOKUP_CHUNK = 500

# Points fetched by the ordered predecessor lookup: the latest one plus one
# more to see whether its timestamp is unique.
ORDERED_PREDECESSOR_LIMIT = 2


# A folded link adds a few dozen bytes per point to the upsert.  Qdrant refuses
# a request body over 32 MiB, and over an async connection that refusal
# arrives as a dropped connection, not as an answer that could be acted on.
# So links are folded only when the request is certain to stay under that
# size.  The estimate allows 25 bytes per vector component (the longest JSON
# float plus its comma) and the actual JSON size of each payload, with a
# small per-point overhead for the id and the surrounding object.  A 10%
# margin keeps a slightly low estimate from crossing the hard limit.
FOLD_MAX_REQUEST_BYTES = 32 * 1024 * 1024
FOLD_REQUEST_BUDGET = int(FOLD_MAX_REQUEST_BYTES * 0.90)
_FLOAT_JSON_BYTES = 25
_POINT_JSON_BYTES = 2048
# ``"next_state_id": "<uuid>"`` plus the comma that introduces it.
_FOLDED_LINK_BYTES = 64
# id, keys, braces and separators around one point.
_POINT_OVERHEAD_BYTES = 96


def _payload_json_bytes(payload: Any) -> int:
    """Upper bound on the JSON byte length of *payload*."""
    if not payload:
        return 2
    try:
        return len(json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8"))
    except (TypeError, ValueError):
        return _POINT_JSON_BYTES


def estimate_point_json_bytes(point: Any, *, extra_bytes: int = 0) -> int:
    """Upper bound on one upserted point's JSON size."""
    vector = getattr(point, "vector", None)
    payload = getattr(point, "payload", None)
    if vector is None and isinstance(point, dict):
        vector = point.get("vector")
    if payload is None and isinstance(point, dict):
        payload = point.get("payload")
    nvec = len(vector) if vector is not None else 0
    return (
        nvec * _FLOAT_JSON_BYTES
        + _payload_json_bytes(payload)
        + _POINT_OVERHEAD_BYTES
        + extra_bytes
    )


def estimate_request_bytes(points: list, *, extra_per_point: int = 0) -> int:
    """Upper bound on the JSON size of an upsert of *points*."""
    total = 2  # ``[]``
    for point in points:
        total += estimate_point_json_bytes(point, extra_bytes=extra_per_point) + 1
    return total


def request_fits(points: list, *, extra_per_point: int = 0) -> bool:
    """True when an upsert of *points* is estimated to stay under the size budget."""
    return estimate_request_bytes(points, extra_per_point=extra_per_point) <= FOLD_REQUEST_BUDGET


def chunk_points_for_request(points: list, *, extra_per_point: int = 0) -> list[list]:
    """Split *points* so each upsert stays under :data:`FOLD_REQUEST_BUDGET`.

    A single point larger than the budget is sent on its own: it cannot be
    split, and the server's refusal is then the caller's to handle.
    """
    if not points:
        return []
    if request_fits(points, extra_per_point=extra_per_point):
        return [points]
    chunks: list[list] = []
    current: list = []
    size = 2
    for point in points:
        nbytes = estimate_point_json_bytes(point, extra_bytes=extra_per_point) + 1
        if current and size + nbytes > FOLD_REQUEST_BUDGET:
            chunks.append(current)
            current = []
            size = 2
        current.append(point)
        size += nbytes
    if current:
        chunks.append(current)
    return chunks


def fold_keeps_request_small(
    point_count: int,
    vector_size: int,
    *,
    points: list | None = None,
    extra_per_point: int = 0,
) -> bool:
    """True when an upsert of *point_count* points surely fits the server's size limit.

    Only then do causal links ride in the upsert.  When *points* is given the
    estimate uses each point's actual payload; otherwise it falls back to a
    conservative per-point constant so older callers keep the same answer.
    """
    if points is not None:
        return request_fits(points, extra_per_point=extra_per_point)
    estimate = point_count * (vector_size * _FLOAT_JSON_BYTES + _POINT_JSON_BYTES + extra_per_point)
    return estimate <= FOLD_MAX_REQUEST_BYTES


# HTTP statuses with which a backend says "I cannot do this kind of request"
# (Qdrant answers 400 to an ``order_by`` on a field without a range index).
_UNSUPPORTED_STATUSES = frozenset({400, 405, 422, 501})
# Statuses of a request body over the server's size limit.
_TOO_LARGE_STATUSES = frozenset({400, 413})


class UnusableAnswer(ValueError):
    """An ordered lookup answer that a backend honouring limit and order cannot give."""


def lookup_unsupported(exc: Exception, *, route_may_be_missing: bool = False) -> bool:
    """True when *exc* means the backend cannot do ordered (or batched) lookups at all.

    Only then is the cheaper lookup given up for the life of the client.  Any
    other failure (a server error, an authentication error, a collection
    that is missing right now) says nothing about what the backend can do.
    *route_may_be_missing* is for the query API, which a Qdrant before 1.10
    answers with a bare 404.
    """
    if isinstance(exc, (UnusableAnswer, AttributeError, TypeError, NotImplementedError)):
        return True
    status = getattr(exc, "status_code", None)
    if status in _UNSUPPORTED_STATUSES:
        return True
    return bool(route_may_be_missing and status == 404 and "not found:" not in _text(exc))


def is_request_too_large(exc: Exception) -> bool:
    """True when the server refused a request body for its size."""
    status = getattr(exc, "status_code", None)
    if status == 413:
        return True
    return status in _TOO_LARGE_STATUSES and "larger than allowed" in _text(exc)


def is_missing_point_error(exc: Exception) -> bool:
    """True when an update named a point id that is not in the collection."""
    return getattr(exc, "status_code", None) == 404 and "no point with id" in _text(exc)


def _text(exc: Exception) -> str:
    content = getattr(exc, "content", b"")
    if isinstance(content, bytes):
        content = content.decode("utf-8", "replace")
    return f"{exc} {content}".lower()


def predecessor_filter(scene_id: str, before_ms: int) -> Filter:
    """Raw points of *scene_id* strictly before *before_ms*."""
    return Filter(
        must=[
            FieldCondition(key="scene_id", match=MatchValue(value=scene_id)),
            FieldCondition(key="timestamp_ms", range=Range(lt=before_ms)),
        ]
    )


def tied_predecessor_filter(scene_id: str, timestamp_ms: int) -> Filter:
    """Raw points of *scene_id* at exactly *timestamp_ms*."""
    return Filter(
        must=[
            FieldCondition(key="scene_id", match=MatchValue(value=scene_id)),
            FieldCondition(key="timestamp_ms", match=MatchValue(value=timestamp_ms)),
        ]
    )


def latest_first() -> Any:
    """Newest ``timestamp_ms`` first (needs the integer payload index on that field)."""
    return _models.OrderBy(key="timestamp_ms", direction=_models.Direction.DESC)


def timestamp_order(*, descending: bool) -> Any:
    """``timestamp_ms`` order for a bounded trajectory scroll."""
    direction = _models.Direction.DESC if descending else _models.Direction.ASC
    return _models.OrderBy(key="timestamp_ms", direction=direction)


def scroll_points(result: Any) -> list:
    """Points of a ``scroll`` result (a ``(points, next_offset)`` tuple or a bare list)."""
    return list(result[0] if isinstance(result, tuple) else result)


def point_timestamp(point: Any) -> int:
    """Timestamp of a scrolled Qdrant point (0 when payload is missing)."""
    payload = getattr(point, "payload", None) or {}
    return int(payload.get("timestamp_ms", 0))


def predecessor_queries(firsts: list[tuple[str, int]]) -> list:
    """One newest-first query per ``(scene_id, before_ms)`` pair, for ``query_batch_points``."""
    return [
        _models.QueryRequest(
            query=_models.OrderByQuery(order_by=latest_first()),
            filter=predecessor_filter(scene_id, before_ms),
            limit=ORDERED_PREDECESSOR_LIMIT,
            with_payload=["timestamp_ms"],
        )
        for scene_id, before_ms in firsts
    ]


def first_per_scene(states_in_chain_order: list) -> list[tuple[str, int]]:
    """``(scene_id, timestamp_ms)`` of the first state of every scene, scenes in first-seen order.

    *states_in_chain_order* is sorted by ``(scene_id, timestamp_ms)``; states
    without a scene take no part in chains.
    """
    firsts: dict[str, int] = {}
    for state in states_in_chain_order:
        if state.scene_id and state.scene_id not in firsts:
            firsts[state.scene_id] = state.timestamp_ms
    return list(firsts.items())


def unique_latest(points: list) -> tuple[str | None, int | None]:
    """Resolve an ordered (newest first) predecessor lookup.

    Returns ``(point_id, None)`` when the newest timestamp is held by one
    point, ``(None, None)`` when there is no predecessor, and
    ``(None, timestamp)`` when several points share the newest timestamp:
    the caller then picks among those in plain scroll order, which is what a
    full unordered scan of the scene would have picked.

    Raises :class:`UnusableAnswer` when the answer cannot come from a backend
    that honoured the limit and the order (the caller then scans the scene).
    """
    if not points:
        return None, None
    if len(points) > ORDERED_PREDECESSOR_LIMIT:
        raise UnusableAnswer("ordered predecessor lookup returned more points than asked for")
    newest = point_timestamp(points[0])
    if len(points) > 1:
        runner_up = point_timestamp(points[1])
        if runner_up > newest:
            raise UnusableAnswer("ordered predecessor lookup returned points out of order")
        if runner_up == newest:
            return None, newest
    return str(points[0].id), None


_ABSENT: Any = object()


def fold_batch_links(points: list, undo: list | None = None) -> list[tuple[str, str]]:
    """Write the ``next_state_id`` links known inside a batch into its payloads.

    *points* are the batch's ``PointStruct`` objects in chain order.  For
    every point with a ``prev_state_id``, the predecessor's ``next_state_id``
    becomes that point's id: directly in the payload when the predecessor is
    in the batch, otherwise as a ``(predecessor_id, next_id)`` patch for the
    store.  When several points name the same stored predecessor the last
    one wins, as it did with one ``set_payload`` request per link.

    *undo*, when given, collects what :func:`unfold_batch_links` needs to
    take the folded links out of the payloads again.
    """
    by_id = {str(point.id): point for point in points}
    external: dict[str, str] = {}
    for point in points:
        prev_link_id = (point.payload or {}).get("prev_state_id")
        if not prev_link_id:
            continue
        target = by_id.get(str(prev_link_id))
        if target is not None and target.payload is not None:
            if undo is not None:
                undo.append((target.payload, target.payload.get("next_state_id", _ABSENT)))
            target.payload["next_state_id"] = str(point.id)
        else:
            external[str(prev_link_id)] = str(point.id)
    return list(external.items())


def unfold_batch_links(points: list, undo: list) -> list[tuple[str, str]]:
    """Undo :func:`fold_batch_links` and return every link of the batch as a patch.

    The payloads are again what they were before folding, and the result
    holds one ``(predecessor_id, next_id)`` pair per predecessor (inside or
    outside the batch; the last point naming it wins), to be patched after
    the upsert.  Used when the folded upsert is a few bytes over the
    server's request size limit and the unfolded one is not.
    """
    for payload, previous in reversed(undo):
        if previous is _ABSENT:
            payload.pop("next_state_id", None)
        else:
            payload["next_state_id"] = previous
    links: dict[str, str] = {}
    for point in points:
        prev_link_id = (point.payload or {}).get("prev_state_id")
        if prev_link_id:
            links[str(prev_link_id)] = str(point.id)
    return list(links.items())


def next_link_operations(links: list[tuple[str, str]]) -> list[SetPayloadOperation]:
    """One set-payload operation per ``(predecessor_id, next_id)`` link."""
    return [
        SetPayloadOperation(
            set_payload=SetPayload(payload={"next_state_id": next_id}, points=[prev_id])
        )
        for prev_id, next_id in links
    ]
