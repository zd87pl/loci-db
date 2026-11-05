"""HTTP transport for the LOCI Cloud API.

When ``LociClient`` or ``AsyncLociClient`` is constructed with both ``base_url``
and ``api_key``, the client routes ``insert`` and ``query`` calls through the
managed HTTP API instead of talking to a local Qdrant directly. Everything
except the routing target (auth header, payload shape) is identical to the
local path from the caller's point of view.

On LOCI Cloud (Cloudflare Workers, ``cloud/workers``) ``base_url`` is the
project URL, ``https://<worker>/p/<ref>``, and ``api_key`` a project key:
``POST {base_url}/insert`` and ``/query`` act on the project's ``default``
space.  Requests carry their own ``User-Agent`` because Cloudflare rejects
Python's default one (error 1010).

Cloud mode supports ``insert``, ``insert_batch``, ``query``, ``query_scored``,
``get_trajectory``, ``get_causal_context``, ``predict_and_retrieve`` and
``funnel_query``; a client's ``consolidation_policy`` and ``retention_policy``
go to the server before its first write, and memory ages there as it does
locally.  ``predict_and_retrieve`` (novelty and its calibrator) and
``funnel_query`` run the library's own code in the SDK on top of ``query`` and
``query_scored``; the funnel's internal filters (``scale_level`` and
``scene_id`` payload filters, an epoch restriction) travel as ``/query``
fields (:func:`_cloud_filters`).  ``insert_batch`` sends at most
:data:`BATCH_STATES` states per request, in (scene, time) order, and passes
each scene's last id on to the next request, so a split batch links exactly
like one ``insert_batch`` call.

The wire format round-trips every :class:`~loci.schema.WorldState` field:
``metadata``, ``scale_level``, ``confidence`` and the causal links
(``prev_state_id``/``next_state_id``) are sent on insert and read back on
query; ``min_confidence`` is forwarded to ``/query``.  Optional fields are
omitted when unset and parsed tolerantly so older servers keep working.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from loci.schema import ScoredWorldState, WorldState

#: States per ``/insert_batch`` request (``MAX_BATCH_STATES`` in cloud/workers/src/compat.ts).
BATCH_STATES = 100


def _user_agent() -> str:
    from loci import __version__

    return f"loci-python/{__version__}"


class CloudModeUnsupportedError(NotImplementedError):
    """Raised when a local-only client method is called in cloud mode."""


class _CloudError(RuntimeError):
    """Raised when the cloud API returns a non-2xx response."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"cloud API error {status_code}: {detail}")


#: Payload filters the Worker applies, by WorldState field, with their ``/query`` field.
_FILTER_FIELDS = {"scale_level": "scale_levels", "scene_id": "scene_ids"}


def _cloud_filters(
    extra_payload_filter: dict[str, Any] | None,
    epoch_ids: set[int] | None,
    epoch_size_ms: int,
) -> dict[str, Any]:
    """The client's internal query filters as ``/query`` fields.

    ``scale_level`` and ``scene_id`` take a value or a collection of values, as
    in the local backends.  An epoch restriction is sent with the client's epoch
    size, since membership is ``timestamp_ms // epoch_size_ms``; an empty one
    matches nothing, as locally.
    """
    body: dict[str, Any] = {}
    for key, value in (extra_payload_filter or {}).items():
        field = _FILTER_FIELDS.get(key)
        values = list(value) if isinstance(value, (list, tuple, set, frozenset)) else [value]
        if field is None or not all(isinstance(v, str) for v in values):
            raise CloudModeUnsupportedError(
                f"cloud mode filters only on scale_level and scene_id strings, not {key!r}"
            )
        body[field] = values
    if epoch_ids is not None:
        body["epoch_ids"] = sorted(epoch_ids)
        body["epoch_size_ms"] = epoch_size_ms
    return body


def _policy_payload(epoch_size_ms: int, consolidation: Any, retention: Any) -> dict[str, Any]:
    """The client's ageing policies (dataclasses or None) for ``POST /policy``."""
    return {
        "epoch_size_ms": epoch_size_ms,
        "consolidation": asdict(consolidation) if consolidation is not None else None,
        "retention": asdict(retention) if retention is not None else None,
    }


def _insert_payload(state: WorldState) -> dict[str, Any]:
    payload = {
        "x": state.x,
        "y": state.y,
        "z": state.z,
        "timestamp_ms": state.timestamp_ms,
        "vector": state.vector,
        "scene_id": state.scene_id,
        "scale_level": state.scale_level,
        "confidence": state.confidence,
    }
    # Only send metadata and causal links when present: newer servers store
    # them, older servers ignore unknown fields, and omitting them keeps the
    # wire format minimal.
    if state.metadata:
        payload["metadata"] = state.metadata
    if state.prev_state_id is not None:
        payload["prev_state_id"] = state.prev_state_id
    if state.next_state_id is not None:
        payload["next_state_id"] = state.next_state_id
    return payload


def _query_payload(
    vector: list[float],
    spatial_bounds: dict | None,
    time_window_ms: tuple[int, int] | None,
    limit: int,
    overlap_factor: float,
    include_vectors: bool = True,
    min_confidence: float | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"vector": vector, "limit": limit, "overlap_factor": overlap_factor}
    if not include_vectors:
        body["include_vectors"] = False
    if min_confidence is not None:
        body["min_confidence"] = min_confidence
    if spatial_bounds is not None:
        body.update(
            {
                "x_min": spatial_bounds.get("x_min", 0.0),
                "x_max": spatial_bounds.get("x_max", 1.0),
                "y_min": spatial_bounds.get("y_min", 0.0),
                "y_max": spatial_bounds.get("y_max", 1.0),
                "z_min": spatial_bounds.get("z_min", 0.0),
                "z_max": spatial_bounds.get("z_max", 1.0),
            }
        )
    if time_window_ms is not None:
        body["time_start_ms"] = time_window_ms[0]
        body["time_end_ms"] = time_window_ms[1]
    return body


def _parse_world_state(r: dict[str, Any]) -> WorldState:
    return WorldState(
        x=r["x"],
        y=r["y"],
        z=r["z"],
        timestamp_ms=r["timestamp_ms"],
        vector=r.get("vector", []),
        scene_id=r.get("scene_id", ""),
        scale_level=r.get("scale_level", "patch"),
        confidence=r.get("confidence", 1.0),
        metadata=r.get("metadata") or {},
        prev_state_id=r.get("prev_state_id"),
        next_state_id=r.get("next_state_id"),
        id=str(r["id"]),
    )


def _parse_query_results(payload: dict[str, Any]) -> list[WorldState]:
    """Map cloud query result items to WorldStates.

    ``scale_level``, ``confidence``, ``metadata`` and the causal links are
    parsed tolerantly: older servers omit them, in which case the WorldState
    defaults apply.
    """
    return [_parse_world_state(r) for r in payload.get("results", [])]


def _parse_scored_results(payload: dict[str, Any]) -> list[ScoredWorldState]:
    return [
        ScoredWorldState(
            state=_parse_world_state(r),
            score=float(r["score"]),
            decayed_score=float(r["decayed_score"]),
        )
        for r in payload.get("results", [])
    ]


def _batch_chunks(states: list[WorldState]) -> list[list[int]]:
    """Input indices in (scene, time) order, split into requests of BATCH_STATES."""
    order = sorted(range(len(states)), key=lambda i: (states[i].scene_id, states[i].timestamp_ms))
    return [order[k : k + BATCH_STATES] for k in range(0, len(order), BATCH_STATES)]


def _batch_body(states: list[WorldState], chunk: list[int], chains: dict[str, str]) -> dict:
    return {"states": [_insert_payload(states[i]) for i in chunk], "chains": chains}


class CloudTransport:
    """Synchronous HTTP transport — uses :mod:`urllib.request` to avoid new deps."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    def _request(self, method: str, path: str, body: dict | None = None) -> dict[str, Any]:
        import json
        import urllib.error
        import urllib.request

        url = f"{self._base_url}{path}"
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must be http(s): {self._base_url!r}")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)  # noqa: S310
        req.add_header("Authorization", f"Bearer {self._api_key}")
        req.add_header("Content-Type", "application/json")
        req.add_header("User-Agent", _user_agent())
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # nosec B310 — scheme validated above  # noqa: S310
                parsed: dict[str, Any] = json.loads(resp.read().decode() or "{}")
                return parsed
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace") if exc.fp else str(exc)
            raise _CloudError(exc.code, detail) from exc

    def insert(self, state: WorldState) -> str:
        resp = self._request("POST", "/insert", _insert_payload(state))
        return str(resp["id"])

    def query(
        self,
        vector: list[float],
        spatial_bounds: dict | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
        overlap_factor: float = 1.2,
        include_vectors: bool = True,
        min_confidence: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[WorldState]:
        body = _query_payload(
            vector,
            spatial_bounds,
            time_window_ms,
            limit,
            overlap_factor,
            include_vectors,
            min_confidence,
        )
        body.update(filters or {})
        resp = self._request("POST", "/query", body)
        return _parse_query_results(resp)

    def insert_batch(self, states: list[WorldState]) -> list[str]:
        ids = [""] * len(states)
        chains: dict[str, str] = {}
        for chunk in _batch_chunks(states):
            resp = self._request("POST", "/insert_batch", _batch_body(states, chunk, chains))
            for i, state_id in zip(chunk, resp["ids"], strict=True):
                ids[i] = str(state_id)
            chains.update(resp.get("chains", {}))
        return ids

    def query_scored(
        self,
        vector: list[float],
        spatial_bounds: dict | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
        overlap_factor: float = 1.2,
        min_confidence: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredWorldState]:
        body = _query_payload(
            vector, spatial_bounds, time_window_ms, limit, overlap_factor, True, min_confidence
        )
        body.update(filters or {})
        body["include_scores"] = True
        return _parse_scored_results(self._request("POST", "/query", body))

    def get_trajectory(
        self, state_id: str, steps_back: int = 10, steps_forward: int = 10
    ) -> list[WorldState]:
        body = {"state_id": state_id, "steps_back": steps_back, "steps_forward": steps_forward}
        return _parse_query_results(self._request("POST", "/trajectory", body))

    def get_causal_context(self, state_id: str, window_ms: int = 5000) -> list[WorldState]:
        body = {"state_id": state_id, "window_ms": window_ms}
        return _parse_query_results(self._request("POST", "/causal_context", body))

    def set_policy(self, epoch_size_ms: int, consolidation: Any, retention: Any) -> dict[str, Any]:
        return self._request(
            "POST", "/policy", _policy_payload(epoch_size_ms, consolidation, retention)
        )


class AsyncCloudTransport:
    """Async HTTP transport — uses :mod:`httpx` (already a dev dep; runtime optional)."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        # httpx.AsyncClient, but typed Any so httpx isn't required at import time
        self._client: Any = None

    async def _get_client(self):
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:
                raise ImportError(
                    "AsyncLociClient cloud mode requires httpx. Install with: pip install httpx"
                ) from exc
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                headers={"Authorization": f"Bearer {self._api_key}", "User-Agent": _user_agent()},
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _request(self, method: str, path: str, body: dict | None = None) -> dict[str, Any]:
        client = await self._get_client()
        resp = await client.request(method, path, json=body)
        if resp.status_code >= 400:
            raise _CloudError(resp.status_code, resp.text)
        return resp.json() if resp.content else {}

    async def insert(self, state: WorldState) -> str:
        resp = await self._request("POST", "/insert", _insert_payload(state))
        return str(resp["id"])

    async def query(
        self,
        vector: list[float],
        spatial_bounds: dict | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
        overlap_factor: float = 1.2,
        include_vectors: bool = True,
        min_confidence: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[WorldState]:
        body = _query_payload(
            vector,
            spatial_bounds,
            time_window_ms,
            limit,
            overlap_factor,
            include_vectors,
            min_confidence,
        )
        body.update(filters or {})
        resp = await self._request("POST", "/query", body)
        return _parse_query_results(resp)

    async def insert_batch(self, states: list[WorldState]) -> list[str]:
        ids = [""] * len(states)
        chains: dict[str, str] = {}
        for chunk in _batch_chunks(states):
            resp = await self._request("POST", "/insert_batch", _batch_body(states, chunk, chains))
            for i, state_id in zip(chunk, resp["ids"], strict=True):
                ids[i] = str(state_id)
            chains.update(resp.get("chains", {}))
        return ids

    async def query_scored(
        self,
        vector: list[float],
        spatial_bounds: dict | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
        overlap_factor: float = 1.2,
        min_confidence: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredWorldState]:
        body = _query_payload(
            vector, spatial_bounds, time_window_ms, limit, overlap_factor, True, min_confidence
        )
        body.update(filters or {})
        body["include_scores"] = True
        return _parse_scored_results(await self._request("POST", "/query", body))

    async def get_trajectory(
        self, state_id: str, steps_back: int = 10, steps_forward: int = 10
    ) -> list[WorldState]:
        body = {"state_id": state_id, "steps_back": steps_back, "steps_forward": steps_forward}
        return _parse_query_results(await self._request("POST", "/trajectory", body))

    async def get_causal_context(self, state_id: str, window_ms: int = 5000) -> list[WorldState]:
        body = {"state_id": state_id, "window_ms": window_ms}
        return _parse_query_results(await self._request("POST", "/causal_context", body))

    async def set_policy(
        self, epoch_size_ms: int, consolidation: Any, retention: Any
    ) -> dict[str, Any]:
        body = _policy_payload(epoch_size_ms, consolidation, retention)
        return await self._request("POST", "/policy", body)
