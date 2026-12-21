"""MCP server exposing Loci as a spatial memory for AI agents.

Implements an MCP server named ``loci-memory`` with five structured 4D
spatiotemporal tools (``loci_observe``, ``loci_novelty``, ``loci_recall``,
``loci_diff``, ``loci_stats``) alongside the five legacy tools (``remember``,
``recall``, ``novelty``, ``trajectory``, ``memory_stats``).

The default transport is a dependency-free stdlib JSON-RPC 2.0 stdio loop
(:mod:`loci.mcp.stdio`).  FastMCP remains available via :func:`build_server`
and ``--transport fastmcp`` (or ``LOCI_MCP_TRANSPORT=fastmcp``) when the
optional ``mcp`` extra is installed.

Configuration is read from environment variables at first use:

======================  ======================================================
``LOCI_MCP_MODE``       ``local`` (default, in-memory), ``qdrant``, or
                        ``cloud``.
``LOCI_MCP_TRANSPORT``  ``stdio`` (default, zero extra dependencies) or
                        ``fastmcp`` (requires ``loci-stdb[mcp]``).
``QDRANT_URL``          Qdrant URL for ``qdrant`` mode (default
                        ``http://localhost:6333``).
``LOCI_CLOUD_URL``      Base URL for ``cloud`` mode (required in that mode).
``LOCI_API_KEY``        API key for ``cloud`` mode (required in that mode);
                        also passed to Qdrant in ``qdrant`` mode if set.
``LOCI_VECTOR_SIZE``    Embedding dimensionality (default 512).
``LOCI_EPOCH_SIZE_MS``  Temporal shard width in ms (default 5000).
``LOCI_DISTANCE``       ``cosine`` (default), ``dot``, or ``euclidean``.
``LOCI_SCENE_ID``       Default scene name for tools (default ``default``).
======================  ======================================================

The tool implementations are plain functions so they can be imported and
tested without any MCP transport or SDK installed.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import math
import os
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, is_dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

from loci.client import LociClient, _point_vector
from loci.local_client import LocalLociClient, _payload_to_state
from loci.mcp.stdio import ToolSpec, run_stdio
from loci.retrieval.predict import PredictRetrieveResult
from loci.schema import ScoredWorldState, WorldState
from loci.temporal.sharding import epoch_id

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

SERVER_NAME = "loci-memory"
SERVER_INSTRUCTIONS = (
    "Spatial memory backed by Loci, a 4D spatiotemporal vector database. "
    "Use `loci_observe` to store observations at (x, y, z, t) with an embedding, "
    "`loci_novelty` to score how unfamiliar an observation is in space/time, "
    "`loci_recall` to retrieve observations near a position and time window, "
    "`loci_diff` to detect which 3D cells changed between t1 and t2, and "
    "`loci_stats` to inspect store size, bounding box, and query latency. "
    "Legacy tools `remember`, `recall`, `novelty`, `trajectory`, and "
    "`memory_stats` remain available."
)

_INSTALL_HINT = (
    "The MCP SDK is not installed. Install it with: pip install 'loci-stdb[mcp]' "
    "(or: uv pip install 'mcp>=1.2,<2')"
)

_VALID_MODES = ("local", "qdrant", "cloud")
_VALID_TRANSPORTS = ("stdio", "fastmcp")

# Over-fetch factor for recalls that need post-search filtering or
# re-ranking (place-only recency sort, cloud-mode scene post-filter).
_RECALL_OVERFETCH = 5

_QUERY_LATENCY_WINDOW = 1000
_DIFF_GRID_SIDE = 16
_CLOUD_DIFF_LIMIT = 1000


def _server_version() -> str:
    """Return the installed ``loci-stdb`` package version with a fallback."""
    try:
        return importlib.metadata.version("loci-stdb")
    except importlib.metadata.PackageNotFoundError:
        return "0.6.0"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServerConfig:
    """Resolved server configuration (see module docstring for the env vars)."""

    mode: str
    vector_size: int
    epoch_size_ms: int
    distance: str
    default_scene_id: str
    qdrant_url: str
    cloud_url: str | None
    api_key: str | None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from None
    if value <= 0:
        raise RuntimeError(f"{name} must be positive, got {value}")
    return value


def load_config() -> ServerConfig:
    """Read server configuration from the environment (validating as we go)."""
    mode = os.environ.get("LOCI_MCP_MODE", "local").strip().lower() or "local"
    if mode not in _VALID_MODES:
        raise RuntimeError(f"LOCI_MCP_MODE must be one of {list(_VALID_MODES)}, got {mode!r}")

    distance = os.environ.get("LOCI_DISTANCE", "cosine").strip().lower() or "cosine"
    if distance not in ("cosine", "dot", "euclidean"):
        raise RuntimeError(
            f"LOCI_DISTANCE must be one of ['cosine', 'dot', 'euclidean'], got {distance!r}"
        )

    cloud_url = os.environ.get("LOCI_CLOUD_URL") or None
    api_key = os.environ.get("LOCI_API_KEY") or None
    if mode == "cloud":
        if not cloud_url:
            raise RuntimeError("LOCI_MCP_MODE=cloud requires LOCI_CLOUD_URL to be set")
        if not api_key:
            raise RuntimeError("LOCI_MCP_MODE=cloud requires LOCI_API_KEY to be set")

    return ServerConfig(
        mode=mode,
        vector_size=_env_int("LOCI_VECTOR_SIZE", 512),
        epoch_size_ms=_env_int("LOCI_EPOCH_SIZE_MS", 5000),
        distance=distance,
        default_scene_id=os.environ.get("LOCI_SCENE_ID", "default") or "default",
        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        cloud_url=cloud_url,
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Client lifecycle & query latency ring
# ---------------------------------------------------------------------------

_client: LociClient | LocalLociClient | None = None
_config: ServerConfig | None = None
_client_lock = threading.Lock()

_query_latencies_ms: deque[float] = deque(maxlen=_QUERY_LATENCY_WINDOW)
_query_count = 0
_stats_lock = threading.Lock()


def _record_query_latency(elapsed_ms: float) -> None:
    global _query_count
    with _stats_lock:
        _query_latencies_ms.append(elapsed_ms)
        _query_count += 1


def _latency_stats() -> tuple[float | None, int]:
    with _stats_lock:
        samples = list(_query_latencies_ms)
        count = _query_count
    if not samples:
        return None, count
    return float(statistics.median(samples)), count


def _make_client(config: ServerConfig) -> LociClient | LocalLociClient:
    common: dict[str, Any] = {
        "vector_size": config.vector_size,
        "epoch_size_ms": config.epoch_size_ms,
        "distance": config.distance,
    }
    if config.mode == "local":
        return LocalLociClient(**common)
    if config.mode == "qdrant":
        return LociClient(qdrant_url=config.qdrant_url, api_key=config.api_key, **common)
    return LociClient(base_url=config.cloud_url, api_key=config.api_key, **common)


def get_config() -> ServerConfig:
    """Return the active configuration, loading it from the environment once."""
    global _config
    if _config is None:
        with _client_lock:
            if _config is None:
                _config = load_config()
    return _config


def get_client() -> LociClient | LocalLociClient:
    """Return the lazily constructed Loci client for the configured mode."""
    global _client
    if _client is None:
        config = get_config()
        with _client_lock:
            if _client is None:
                _client = _make_client(config)
    return _client


def reset_client() -> None:
    """Drop the cached client, config, and latency ring so the next call re-reads the env.

    Test hook: call between tests after changing ``LOCI_*`` env vars.
    """
    global _client, _config, _query_count
    with _client_lock:
        client = _client
        _client = None
        _config = None
    with _stats_lock:
        _query_latencies_ms.clear()
        _query_count = 0
    if client is not None:
        close = getattr(client, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                close()


# ---------------------------------------------------------------------------
# Shared helpers & strict validators
# ---------------------------------------------------------------------------


def _now_ms() -> int:
    return int(time.time() * 1000)


def _error(message: str) -> dict[str, Any]:
    return {"error": message}


def _friendly(exc: Exception) -> dict[str, Any]:
    """Turn an unexpected exception into a friendly error payload (no traceback)."""
    if isinstance(exc, ValueError):
        return _error(str(exc))
    return _error(f"{type(exc).__name__}: {exc}")


def _require_number(value: object, name: str) -> float | str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{name} must be a finite number, got {type(value).__name__}."
    num = float(value)
    if not math.isfinite(num):
        return f"{name} must be a finite number, got {value!r}."
    return num


def _require_coord(value: object, name: str) -> float | str:
    num = _require_number(value, name)
    if isinstance(num, str):
        return num
    if not 0.0 <= num <= 1.0:
        return f"{name} must be in [0, 1], got {num}."
    return num


@overload
def _require_int_ms(
    value: object, name: str, *, allow_none: Literal[False] = False
) -> int | str: ...


@overload
def _require_int_ms(value: object, name: str, *, allow_none: Literal[True]) -> int | None | str: ...


def _require_int_ms(value: object, name: str, *, allow_none: bool = False) -> int | None | str:
    if value is None:
        if allow_none:
            return None
        return f"{name} must be a non-negative integer, got NoneType."
    if isinstance(value, bool):
        return f"{name} must be a non-negative integer, got bool."
    if isinstance(value, int):
        ms = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return f"{name} must be a non-negative integer, got {value!r}."
        ms = int(value)
    else:
        return f"{name} must be a non-negative integer, got {type(value).__name__}."
    if ms < 0:
        return f"{name} must be non-negative, got {ms}."
    return ms


def _require_positive_float(value: object, name: str) -> float | str:
    num = _require_number(value, name)
    if isinstance(num, str):
        return num
    if num <= 0.0:
        return f"{name} must be positive, got {num}."
    return num


def _require_positive_int(value: object, name: str) -> int | str:
    if isinstance(value, bool) or not isinstance(value, int):
        return f"{name} must be a positive integer, got {value!r}."
    if value <= 0:
        return f"{name} must be positive, got {value}."
    return value


def _require_embedding(value: object, name: str = "embedding") -> list[float] | str:
    if not isinstance(value, list):
        return f"{name} must be a list of finite numbers."
    expected = get_config().vector_size
    if len(value) != expected:
        return (
            f"{name} has dimension {len(value)}, but this memory is configured for "
            f"{expected}-dimensional embeddings (LOCI_VECTOR_SIZE={expected})."
        )
    normalized: list[float] = []
    for idx, elem in enumerate(value):
        num = _require_number(elem, f"{name}[{idx}]")
        if isinstance(num, str):
            return num
        normalized.append(num)
    return normalized


def _require_time_window(value: object) -> tuple[int, int] | None | str:
    if value is None:
        return None
    if not isinstance(value, dict):
        return "time_window must be an object with optional start_ms and end_ms integer keys."
    extra = sorted(str(k) for k in set(value) - {"start_ms", "end_ms"})
    if extra:
        return f"time_window contains unsupported keys: {', '.join(extra)}."
    start_raw = _require_int_ms(value.get("start_ms"), "time_window.start_ms", allow_none=True)
    if isinstance(start_raw, str):
        return start_raw
    end_raw = _require_int_ms(value.get("end_ms"), "time_window.end_ms", allow_none=True)
    if isinstance(end_raw, str):
        return end_raw
    if start_raw is None and end_raw is None:
        return None
    start = 0 if start_raw is None else start_raw
    end = _now_ms() if end_raw is None else end_raw
    if end < start:
        return f"time_window is empty: end_ms ({end}) < start_ms ({start})."
    return (start, end)


def _require_metadata(value: object) -> dict[str, Any] | str:
    if value is None:
        return {}
    if not isinstance(value, dict):
        return "metadata must be a JSON object."
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return f"metadata must be JSON-serializable without NaN/Inf values: {exc}"
    return value


def _check_vector(vector: list[float]) -> str | None:
    """Return an error message if the vector has the wrong dimensionality."""
    expected = get_config().vector_size
    if len(vector) != expected:
        return (
            f"vector has dimension {len(vector)}, but this memory is configured for "
            f"{expected}-dimensional embeddings (LOCI_VECTOR_SIZE={expected})."
        )
    return None


def _check_position(
    x: float | None, y: float | None, z: float | None
) -> tuple[float, float, float] | None | str:
    """Validate an optional (x, y, z) triple.

    Returns the triple when fully given, None when fully omitted, and an
    error message string when partially given or out of range.
    """
    given = [c for c in (x, y, z) if c is not None]
    if not given:
        return None
    if len(given) != 3:
        return "provide all three of x, y, z for a spatial query, or none of them."
    assert x is not None and y is not None and z is not None  # for the type checker
    for name, value in (("x", x), ("y", y), ("z", z)):
        if not 0.0 <= value <= 1.0:
            return f"{name} must be in [0, 1], got {value}."
    return (x, y, z)


def _bounds_around(x: float, y: float, z: float, radius: float) -> dict[str, float]:
    return {
        "x_min": max(0.0, x - radius),
        "x_max": min(1.0, x + radius),
        "y_min": max(0.0, y - radius),
        "y_max": min(1.0, y + radius),
        "z_min": max(0.0, z - radius),
        "z_max": min(1.0, z + radius),
    }


def _cosine(a: list[float], b: list[float]) -> float:
    """Clamped-to-[0, 1] cosine similarity; 0.0 for empty/mismatched vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(p * q for p, q in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(p * p for p in a))
    norm_b = math.sqrt(sum(q * q for q in b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _state_dict(state: WorldState, score: float | None) -> dict[str, Any]:
    return {
        "id": state.id,
        "x": state.x,
        "y": state.y,
        "z": state.z,
        "timestamp_ms": state.timestamp_ms,
        "scene_id": state.scene_id,
        "score": score,
        "metadata": state.metadata,
    }


def _diff_state_summary(state: WorldState) -> dict[str, Any]:
    return {
        "id": state.id,
        "x": state.x,
        "y": state.y,
        "z": state.z,
        "timestamp_ms": state.timestamp_ms,
        "scene_id": state.scene_id,
        "metadata": state.metadata,
    }


def _time_window(
    time_start_ms: int | None, time_end_ms: int | None
) -> tuple[int, int] | None | str:
    """Build a (start, end) window; missing start=0, missing end=now."""
    if time_start_ms is None and time_end_ms is None:
        return None
    start = 0 if time_start_ms is None else time_start_ms
    end = _now_ms() if time_end_ms is None else time_end_ms
    if start < 0:
        return f"time_start_ms must be non-negative, got {start}."
    if end < start:
        return f"time window is empty: time_end_ms ({end}) < time_start_ms ({start})."
    return (start, end)


def _cell_index(x: float, y: float, z: float, side: int = _DIFF_GRID_SIDE) -> tuple[int, int, int]:
    return (
        min(side - 1, max(0, int(x * side))),
        min(side - 1, max(0, int(y * side))),
        min(side - 1, max(0, int(z * side))),
    )


def _cell_bounds(cell: tuple[int, int, int], side: int = _DIFF_GRID_SIDE) -> dict[str, float]:
    ix, iy, iz = cell
    return {
        "x_min": ix / side,
        "x_max": (ix + 1) / side,
        "y_min": iy / side,
        "y_max": (iy + 1) / side,
        "z_min": iz / side,
        "z_max": (iz + 1) / side,
    }


def _to_json_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _to_json_value(asdict(value))
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    return value


def _serialize_core_diff(raw: Any, *, t1: int, t2: int, threshold: float) -> dict[str, Any]:
    normalized = _to_json_value(raw)
    if isinstance(normalized, dict):
        payload = dict(normalized)
        payload.setdefault("t1", t1)
        payload.setdefault("t2", t2)
        payload.setdefault("threshold", threshold)
        payload["source"] = "core"
        return payload
    if isinstance(normalized, list):
        return {
            "t1": t1,
            "t2": t2,
            "threshold": threshold,
            "source": "core",
            "changed_count": len(normalized),
            "changed_cells": normalized,
        }
    return {
        "t1": t1,
        "t2": t2,
        "threshold": threshold,
        "source": "core",
        "result": normalized,
    }


def _fetch_states_up_to(
    client: LociClient | LocalLociClient,
    config: ServerConfig,
    t2_ms: int,
) -> tuple[list[WorldState], bool]:
    """Fetch all states with ``0 <= timestamp_ms <= t2_ms`` for fallback diff."""
    if config.mode == "cloud":
        states = client.query(
            vector=[1.0] * config.vector_size,
            time_window_ms=(0, t2_ms),
            limit=_CLOUD_DIFF_LIMIT,
        )
        return states, len(states) >= _CLOUD_DIFF_LIMIT

    if isinstance(client, LocalLociClient):
        collected: list[WorldState] = []
        for attr in ("_data_collection", "_summary_collection"):
            collection = getattr(client, attr, None)
            if not isinstance(collection, str):
                continue
            rows = client._scroll_all(
                collection=collection,
                payload_filter={"timestamp_ms": {"lte": t2_ms}},
            )
            for row in rows:
                collected.append(
                    _payload_to_state(row["payload"], str(row["id"]), row.get("vector"))
                )
        return collected, False

    from qdrant_client.models import FieldCondition, Filter, Range

    scroll_filter = Filter(must=[FieldCondition(key="timestamp_ms", range=Range(lte=t2_ms))])
    collected_qdrant: list[WorldState] = []
    for attr in ("_data_collection", "_summary_collection"):
        collection = getattr(client, attr, None)
        if not isinstance(collection, str) or not client._searchable(collection):
            continue
        points = client._scroll_all(
            collection=collection,
            scroll_filter=scroll_filter,
            with_vectors=True,
        )
        for point in points:
            collected_qdrant.append(
                client._payload_to_state(
                    getattr(point, "payload", None) or {},
                    str(point.id),
                    _point_vector(point),
                )
            )
    return collected_qdrant, False


def _local_bounding_box(client: Any, store: Any) -> dict[str, float | int] | None:
    ranges: dict[str, tuple[float, float]] = {}
    for field in ("x", "y", "z", "timestamp_ms"):
        lo_val: float | None = None
        hi_val: float | None = None
        for attr in ("_data_collection", "_summary_collection"):
            collection = getattr(client, attr, None)
            if collection is None:
                continue
            value_range = store.payload_value_range(collection, field)
            if value_range is None:
                continue
            lo, hi = float(value_range[0]), float(value_range[1])
            lo_val = lo if lo_val is None else min(lo_val, lo)
            hi_val = hi if hi_val is None else max(hi_val, hi)
        if lo_val is None or hi_val is None:
            return None
        ranges[field] = (lo_val, hi_val)
    return {
        "x_min": ranges["x"][0],
        "x_max": ranges["x"][1],
        "y_min": ranges["y"][0],
        "y_max": ranges["y"][1],
        "z_min": ranges["z"][0],
        "z_max": ranges["z"][1],
        "t_min_ms": int(ranges["timestamp_ms"][0]),
        "t_max_ms": int(ranges["timestamp_ms"][1]),
    }


# ---------------------------------------------------------------------------
# Tools: legacy API (preserved verbatim in contract)
# ---------------------------------------------------------------------------


def remember(
    vector: list[float],
    x: float,
    y: float,
    z: float,
    timestamp_ms: int | None = None,
    scene_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Store an observation in spatial memory.

    Saves an embedding vector together with where (x, y, z) and when
    (timestamp_ms) it was observed, so it can later be recalled by
    similarity, by place, or by time.

    Args:
        vector: The embedding of the observation (e.g. from a vision or text
            encoder). Must match the memory's configured dimensionality.
        x: Normalised position in [0, 1] (e.g. position in the environment).
        y: Normalised position in [0, 1].
        z: Normalised position in [0, 1].
        timestamp_ms: Unix time in milliseconds. Defaults to the current time.
        scene_id: Scene/episode name grouping related observations. Defaults
            to the server's configured default scene. Observations sharing a
            scene_id form a trajectory that can be walked with `trajectory`.
        metadata: Optional JSON-serialisable notes stored verbatim and
            returned on recall (e.g. {"label": "red door", "source": "cam0"}).

    Returns:
        {"id": <state id>, "epoch": <temporal shard index>} on success, or
        {"error": <message>} on invalid input (never a traceback).
    """
    try:
        dim_error = _check_vector(vector)
        if dim_error is not None:
            return _error(dim_error)
        config = get_config()
        ts = _now_ms() if timestamp_ms is None else timestamp_ms
        state = WorldState(
            x=x,
            y=y,
            z=z,
            timestamp_ms=ts,
            vector=vector,
            scene_id=scene_id if scene_id is not None else config.default_scene_id,
            metadata=metadata or {},
        )
        state_id = get_client().insert(state)
        return {"id": state_id, "epoch": epoch_id(ts, config.epoch_size_ms)}
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


def recall(
    vector: list[float] | None = None,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    radius: float = 0.1,
    time_start_ms: int | None = None,
    time_end_ms: int | None = None,
    scene_id: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]] | dict[str, Any]:
    """Recall stored observations by similarity, place, time, or any combination.

    Modes (combine freely):
    - Similarity: pass `vector` to rank memories by embedding similarity.
    - Place: pass all of `x`, `y`, `z` (plus optional `radius`, default 0.1)
      to restrict to memories within that box around the position (bounds
      clamped to [0, 1]).
    - Time: pass `time_start_ms` and/or `time_end_ms` (missing start means 0,
      missing end means now — future-dated memories need an explicit end).

    At least one of the three must be given. Without `vector`, matches are
    found by the spatial/time filters and ordered by recency (newest first)
    with `score` null; when more matches exist than an internal over-fetch
    can see, the returned subset may be arbitrary — pass a vector for fully
    ranked recall. With `vector`, results are ordered by similarity and
    `score` is the backend similarity (higher is better).

    `scene_id` filters to one scene. In local/qdrant mode it is applied in
    the database; in cloud mode it is applied client-side after an
    over-fetch, so distant matches beyond the over-fetch window may be missed.

    Returns:
        A list of {id, x, y, z, timestamp_ms, scene_id, score, metadata},
        or {"error": <message>} on invalid input.
    """
    try:
        position = _check_position(x, y, z)
        if isinstance(position, str):
            return _error(position)
        window = _time_window(time_start_ms, time_end_ms)
        if isinstance(window, str):
            return _error(window)
        if vector is None and position is None and window is None:
            return _error(
                "provide at least one of: a query vector, a position (x, y, z), "
                "or a time window (time_start_ms / time_end_ms)."
            )
        if vector is not None:
            dim_error = _check_vector(vector)
            if dim_error is not None:
                return _error(dim_error)
        if limit <= 0:
            return _error(f"limit must be positive, got {limit}.")
        if radius <= 0:
            return _error(f"radius must be positive, got {radius}.")

        started = time.perf_counter()
        config = get_config()
        client = get_client()
        bounds = _bounds_around(*position, radius) if position is not None else None

        # Without a query vector the ANN search still needs one; use an
        # arbitrary constant vector, over-fetch, and re-rank by recency.
        by_similarity = vector is not None
        query_vector = vector if vector is not None else [1.0] * config.vector_size
        fetch_limit = limit if by_similarity else max(limit * _RECALL_OVERFETCH, 50)

        scored: list[ScoredWorldState]
        if config.mode == "cloud":
            # Cloud mode: no scored queries and no payload filters — fetch
            # plain results, score client-side, post-filter by scene.
            fetch_limit = max(fetch_limit, limit * _RECALL_OVERFETCH)
            states = client.query(
                vector=query_vector,
                spatial_bounds=bounds,
                time_window_ms=window,
                limit=fetch_limit,
            )
            if scene_id is not None:
                states = [s for s in states if s.scene_id == scene_id]
            scored = [
                ScoredWorldState(state=s, score=_cosine(query_vector, s.vector), decayed_score=0.0)
                for s in states
            ]
        else:
            scene_filter = {"scene_id": scene_id} if scene_id is not None else None
            scored = client.query_scored(
                vector=query_vector,
                spatial_bounds=bounds,
                time_window_ms=window,
                limit=fetch_limit,
                _extra_payload_filter=scene_filter,
            )

        if by_similarity:
            result = [_state_dict(item.state, float(item.score)) for item in scored[:limit]]
        else:
            ordered = sorted(scored, key=lambda item: item.state.timestamp_ms, reverse=True)
            result = [_state_dict(item.state, None) for item in ordered[:limit]]
        _record_query_latency((time.perf_counter() - started) * 1000.0)
        return result
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


def novelty(
    vector: list[float],
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
) -> dict[str, Any]:
    """Score how novel an observation is compared to everything remembered.

    Answers "have I seen something like this before?". Returns a novelty
    score in [0, 1]: ~0.0 means an essentially exact match exists in memory,
    ~1.0 means nothing similar has ever been remembered (an empty memory is
    maximally novel). Use it to decide whether to explore carefully (high
    novelty) or rely on prior experience (low novelty).

    Optionally pass all of `x`, `y`, `z` to restrict the comparison to
    memories near that position (radius 0.3), i.e. "is this novel *here*?".

    Args:
        vector: The embedding of the current observation.
        x: Optional normalised position in [0, 1] (give all three or none).
        y: Optional normalised position in [0, 1].
        z: Optional normalised position in [0, 1].

    Returns:
        {"novelty": <0..1>, "best_cosine": <0..1 similarity of the closest
        memory>, "nearest": [up to 3 of {id, x, y, z, timestamp_ms, scene_id,
        score (cosine to the query), metadata}]}, or {"error": <message>}.
    """
    try:
        dim_error = _check_vector(vector)
        if dim_error is not None:
            return _error(dim_error)
        position = _check_position(x, y, z)
        if isinstance(position, str):
            return _error(position)

        started = time.perf_counter()
        config = get_config()
        client = get_client()
        nearest_states: list[WorldState]
        if config.mode == "cloud":
            # Cloud mode cannot run the scored predict-and-retrieve path;
            # compute the same absolute novelty (1 - best cosine) client-side,
            # honouring the optional position restriction (same 0.3 radius).
            bounds = _bounds_around(*position, 0.3) if position is not None else None
            nearest_states = client.query(vector=vector, spatial_bounds=bounds, limit=3)
            best = max((_cosine(vector, s.vector) for s in nearest_states), default=0.0)
            novelty_score = 1.0 - best
        else:
            # Identity predictor: score the observation itself through the
            # calibrated absolute-novelty path (1 - best clamped cosine).
            result = client.predict_and_retrieve(
                context_vector=vector,
                predictor_fn=lambda v: v,
                limit=3,
                current_position=position,
                return_prediction=True,
            )
            assert isinstance(result, PredictRetrieveResult)  # return_prediction=True
            nearest_states = result.results
            novelty_score = result.prediction_novelty
            best = max((_cosine(vector, s.vector) for s in nearest_states), default=0.0)

        _record_query_latency((time.perf_counter() - started) * 1000.0)
        return {
            "novelty": novelty_score,
            "best_cosine": best,
            "nearest": [_state_dict(s, _cosine(vector, s.vector)) for s in nearest_states[:3]],
        }
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


def trajectory(
    state_id: str,
    steps_back: int = 20,
    steps_forward: int = 20,
) -> list[dict[str, Any]] | dict[str, Any]:
    """Walk the trajectory around a remembered observation.

    Given the id of a remembered state (as returned by `remember` or
    `recall`), returns the time-ordered sequence of states in the same scene:
    up to `steps_back` states before it, the state itself, and up to
    `steps_forward` states after it. Use it to replay "what happened around
    the time I saw this".

    Returns:
        A chronologically ordered list of {id, x, y, z, timestamp_ms}, or
        {"error": <message>} if the id is unknown.
    """
    try:
        if steps_back < 0 or steps_forward < 0:
            return _error("steps_back and steps_forward must be non-negative.")
        started = time.perf_counter()
        states = get_client().get_trajectory(
            state_id, steps_back=steps_back, steps_forward=steps_forward
        )
        if not states:
            return _error(f"no remembered state found with id {state_id!r}.")
        _record_query_latency((time.perf_counter() - started) * 1000.0)
        return [
            {
                "id": s.id,
                "x": s.x,
                "y": s.y,
                "z": s.z,
                "timestamp_ms": s.timestamp_ms,
            }
            for s in states
        ]
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


def memory_stats() -> dict[str, Any]:
    """Describe this spatial memory: backend mode, dimensionality, and size.

    Returns:
        {"mode": "local"|"qdrant"|"cloud", "vector_size": int,
        "distance": str, "epoch_size_ms": int, "default_scene_id": str,
        "total_states": int or "unknown", "oldest_timestamp_ms": int or null,
        "newest_timestamp_ms": int or null}.
        `total_states` is exact in local mode and "unknown" for backends
        where counting is not cheap; the timestamp bounds span raw and
        consolidated memories and are null when the memory is empty or the
        backend cannot report them cheaply. Note: local mode is in-memory
        and per-process — memories vanish when the server exits.
    """
    try:
        config = get_config()
        client = get_client()

        total_states: int | str = "unknown"
        oldest_ms: int | None = None
        newest_ms: int | None = None
        store = getattr(client, "_store", None)
        if store is not None:
            with contextlib.suppress(Exception):
                total_states = int(store.total_points)  # property on MemoryStore
            with contextlib.suppress(Exception):
                # Bounded layout: one raw data collection plus one summary
                # collection; min/max timestamp across both is the span.
                for attr in ("_data_collection", "_summary_collection"):
                    collection = getattr(client, attr, None)
                    if collection is None:
                        continue
                    value_range = store.payload_value_range(collection, "timestamp_ms")
                    if value_range is None:
                        continue
                    lo, hi = int(value_range[0]), int(value_range[1])
                    oldest_ms = lo if oldest_ms is None else min(oldest_ms, lo)
                    newest_ms = hi if newest_ms is None else max(newest_ms, hi)

        return {
            "mode": config.mode,
            "vector_size": config.vector_size,
            "distance": config.distance,
            "epoch_size_ms": config.epoch_size_ms,
            "default_scene_id": config.default_scene_id,
            "total_states": total_states,
            "oldest_timestamp_ms": oldest_ms,
            "newest_timestamp_ms": newest_ms,
        }
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


# ---------------------------------------------------------------------------
# Tools: structured 4D spatiotemporal API (loci_*)
# ---------------------------------------------------------------------------


def loci_observe(
    x: float,
    y: float,
    z: float,
    t: int | None = None,
    embedding: list[float] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Store a 4D observation (x, y, z, t, embedding, metadata) in Loci."""
    try:
        xv = _require_coord(x, "x")
        if isinstance(xv, str):
            return _error(xv)
        yv = _require_coord(y, "y")
        if isinstance(yv, str):
            return _error(yv)
        zv = _require_coord(z, "z")
        if isinstance(zv, str):
            return _error(zv)
        ts_raw = _require_int_ms(t, "t", allow_none=True)
        if isinstance(ts_raw, str):
            return _error(ts_raw)
        if embedding is None:
            return _error("embedding is required.")
        vec = _require_embedding(embedding)
        if isinstance(vec, str):
            return _error(vec)
        meta = _require_metadata(metadata)
        if isinstance(meta, str):
            return _error(meta)

        config = get_config()
        ts = _now_ms() if ts_raw is None else ts_raw
        state = WorldState(
            x=xv,
            y=yv,
            z=zv,
            timestamp_ms=ts,
            vector=vec,
            scene_id=config.default_scene_id,
            metadata=meta,
        )
        state_id = get_client().insert(state)
        return {
            "id": state_id,
            "epoch": epoch_id(ts, config.epoch_size_ms),
            "x": xv,
            "y": yv,
            "z": zv,
            "timestamp_ms": ts,
            "scene_id": config.default_scene_id,
            "metadata": meta,
        }
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


def loci_novelty(
    x: float,
    y: float,
    z: float,
    t: int | None = None,
    embedding: list[float] | None = None,
    radius: float = 0.3,
) -> dict[str, Any]:
    """Score how novel an observation is near (x, y, z) up to timestamp t."""
    try:
        xv = _require_coord(x, "x")
        if isinstance(xv, str):
            return _error(xv)
        yv = _require_coord(y, "y")
        if isinstance(yv, str):
            return _error(yv)
        zv = _require_coord(z, "z")
        if isinstance(zv, str):
            return _error(zv)
        ts = _require_int_ms(t, "t", allow_none=True)
        if isinstance(ts, str):
            return _error(ts)
        if embedding is None:
            return _error("embedding is required.")
        vec = _require_embedding(embedding)
        if isinstance(vec, str):
            return _error(vec)
        rad = _require_positive_float(radius, "radius")
        if isinstance(rad, str):
            return _error(rad)

        started = time.perf_counter()
        config = get_config()
        client = get_client()
        window = (0, ts) if ts is not None else None
        nearest_states: list[WorldState]
        if config.mode == "cloud":
            bounds = _bounds_around(xv, yv, zv, rad)
            nearest_states = client.query(
                vector=vec,
                spatial_bounds=bounds,
                time_window_ms=window,
                limit=3,
            )
            best = max((_cosine(vec, s.vector) for s in nearest_states), default=0.0)
            novelty_score = 1.0 - best
        else:
            result = client.predict_and_retrieve(
                context_vector=vec,
                predictor_fn=lambda v: v,
                limit=3,
                current_position=(xv, yv, zv),
                current_timestamp_ms=ts,
                spatial_search_radius=rad,
                search_time_window_ms=window,
                return_prediction=True,
            )
            assert isinstance(result, PredictRetrieveResult)  # return_prediction=True
            nearest_states = result.results
            novelty_score = result.prediction_novelty
            best = max((_cosine(vec, s.vector) for s in nearest_states), default=0.0)

        _record_query_latency((time.perf_counter() - started) * 1000.0)
        return {
            "novelty": novelty_score,
            "best_cosine": best,
            "radius": rad,
            "timestamp_ms": ts,
            "nearest": [_state_dict(s, _cosine(vec, s.vector)) for s in nearest_states[:3]],
        }
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


def loci_recall(
    x: float,
    y: float,
    z: float,
    radius: float = 0.1,
    time_window: dict[str, int | None] | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Recall observations near (x, y, z) within an optional time window, newest first."""
    try:
        xv = _require_coord(x, "x")
        if isinstance(xv, str):
            return _error(xv)
        yv = _require_coord(y, "y")
        if isinstance(yv, str):
            return _error(yv)
        zv = _require_coord(z, "z")
        if isinstance(zv, str):
            return _error(zv)
        rad = _require_positive_float(radius, "radius")
        if isinstance(rad, str):
            return _error(rad)
        window = _require_time_window(time_window)
        if isinstance(window, str):
            return _error(window)
        lim = _require_positive_int(limit, "limit")
        if isinstance(lim, str):
            return _error(lim)

        started = time.perf_counter()
        config = get_config()
        client = get_client()
        bounds = _bounds_around(xv, yv, zv, rad)
        query_vector = [1.0] * config.vector_size
        fetch_limit = max(lim * _RECALL_OVERFETCH, 50)

        if config.mode == "cloud":
            states = client.query(
                vector=query_vector,
                spatial_bounds=bounds,
                time_window_ms=window,
                limit=fetch_limit,
            )
            ordered = sorted(states, key=lambda s: s.timestamp_ms, reverse=True)[:lim]
        else:
            scored = client.query_scored(
                vector=query_vector,
                spatial_bounds=bounds,
                time_window_ms=window,
                limit=fetch_limit,
            )
            ordered = [
                item.state
                for item in sorted(scored, key=lambda item: item.state.timestamp_ms, reverse=True)[
                    :lim
                ]
            ]

        _record_query_latency((time.perf_counter() - started) * 1000.0)
        results = [_state_dict(s, None) for s in ordered]
        return {
            "results": results,
            "count": len(results),
            "query": {
                "x": xv,
                "y": yv,
                "z": zv,
                "radius": rad,
                "time_window": (
                    {"start_ms": window[0], "end_ms": window[1]} if window is not None else None
                ),
                "limit": lim,
            },
        }
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


def loci_diff(
    t1: int,
    t2: int,
    threshold: float = 0.2,
) -> dict[str, Any]:
    """Find 16x16x16 spatial cells that changed or appeared between t1 and t2.

    Each cell observed in ``(t1, t2]`` is compared against its latest baseline
    state at ``<= t1`` (``change="changed"`` when ``1 - cosine > threshold``),
    or reported unconditionally as an appearance (``change="appeared"``,
    ``distance=1.0``, ``cosine_similarity=0.0``, ``before=None``) when no
    baseline exists at ``<= t1``.  Cells observed at ``<= t1`` without a new
    observation in ``(t1, t2]`` are not marked disappeared because absence of
    observation is not evidence of removal.
    """
    try:
        t1_ms = _require_int_ms(t1, "t1")
        if isinstance(t1_ms, str):
            return _error(t1_ms)
        t2_ms = _require_int_ms(t2, "t2")
        if isinstance(t2_ms, str):
            return _error(t2_ms)
        if t2_ms < t1_ms:
            return _error(f"t2 ({t2_ms}) must be >= t1 ({t1_ms}).")
        thr = _require_number(threshold, "threshold")
        if isinstance(thr, str):
            return _error(thr)
        if not 0.0 <= thr <= 1.0:
            return _error(f"threshold must be in [0, 1], got {thr}.")

        started = time.perf_counter()
        config = get_config()
        client = get_client()

        core_diff = getattr(client, "diff", None)
        if callable(core_diff):
            # Only delegate when the core diff speaks the MCP ``loci_diff``
            # contract: a plain dict carrying ``changed_cells``.  The
            # ``loci.diff`` core API (PR #113) instead treats scalar ``t1``/
            # ``t2`` as point-in-time windows and returns a
            # ``SpatialDiffResult`` (``changes``, ``summary``, window tuples),
            # so delegating to it would silently return empty/foreign results.
            # In that case fall through to the self-contained fallback below.
            try:
                raw = core_diff(t1_ms, t2_ms, threshold=thr)
            except Exception:  # incompatible core signature -> fallback
                raw = None
            if isinstance(raw, dict) and isinstance(raw.get("changed_cells"), list):
                payload = _serialize_core_diff(raw, t1=t1_ms, t2=t2_ms, threshold=thr)
                _record_query_latency((time.perf_counter() - started) * 1000.0)
                return payload

        states, truncated = _fetch_states_up_to(client, config, t2_ms)
        by_cell: dict[tuple[int, int, int], list[WorldState]] = {}
        for state in states:
            if 0 <= state.timestamp_ms <= t2_ms:
                cell = _cell_index(state.x, state.y, state.z)
                by_cell.setdefault(cell, []).append(state)

        total_cells_compared = 0
        changed_cells: list[dict[str, Any]] = []
        for cell, cell_states in by_cell.items():
            window_candidates = [s for s in cell_states if t1_ms < s.timestamp_ms <= t2_ms]
            if not window_candidates:
                # Absence of observation in (t1, t2] is not evidence of removal.
                continue
            before_candidates = [s for s in cell_states if s.timestamp_ms <= t1_ms]
            after = max(window_candidates, key=lambda s: (s.timestamp_ms, s.id))
            total_cells_compared += 1
            ix, iy, iz = cell
            if not before_candidates:
                changed_cells.append(
                    {
                        "cell": [ix, iy, iz],
                        "bounds": _cell_bounds(cell),
                        "change": "appeared",
                        "distance": 1.0,
                        "cosine_similarity": 0.0,
                        "before": None,
                        "after": _diff_state_summary(after),
                    }
                )
                continue

            before = max(before_candidates, key=lambda s: (s.timestamp_ms, s.id))
            cos = _cosine(before.vector, after.vector)
            distance = 1.0 - cos
            if distance > thr:
                changed_cells.append(
                    {
                        "cell": [ix, iy, iz],
                        "bounds": _cell_bounds(cell),
                        "change": "changed",
                        "distance": distance,
                        "cosine_similarity": cos,
                        "before": _diff_state_summary(before),
                        "after": _diff_state_summary(after),
                    }
                )

        changed_cells.sort(key=lambda item: (-item["distance"], item["cell"]))
        _record_query_latency((time.perf_counter() - started) * 1000.0)
        return {
            "t1": t1_ms,
            "t2": t2_ms,
            "threshold": thr,
            "cell_resolution": _DIFF_GRID_SIDE,
            "source": "fallback",
            "total_cells_compared": total_cells_compared,
            "changed_count": len(changed_cells),
            "changed_cells": changed_cells,
            "truncated": truncated,
        }
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


def loci_stats() -> dict[str, Any]:
    """Return store count, 4D bounding box, config metadata, and query p50 latency."""
    try:
        config = get_config()
        client = get_client()

        state_count: int | None = None
        bounding_box: dict[str, float | int] | None = None

        store = getattr(client, "_store", None)
        if store is not None:
            with contextlib.suppress(Exception):
                state_count = int(store.total_points)
            with contextlib.suppress(Exception):
                bounding_box = _local_bounding_box(client, store)
        elif config.mode == "qdrant" and isinstance(client, LociClient):
            total = 0
            complete = True
            try:
                for attr in ("_data_collection", "_summary_collection"):
                    collection = getattr(client, attr, None)
                    if not isinstance(collection, str) or not client._searchable(collection):
                        continue
                    count = client._points_count(collection)
                    if count is None:
                        complete = False
                        break
                    total += count
                if complete:
                    state_count = total
            except Exception:
                state_count = None

        p50_ms, query_count = _latency_stats()
        return {
            "mode": config.mode,
            "vector_size": config.vector_size,
            "distance": config.distance,
            "epoch_size_ms": config.epoch_size_ms,
            "default_scene_id": config.default_scene_id,
            "state_count": state_count,
            "query_count": query_count,
            "p50_query_latency_ms": p50_ms,
            "bounding_box": bounding_box,
        }
    except Exception as exc:  # never leak a traceback to the model
        return _friendly(exc)


# NOTE: no `forget` tool is shipped. Neither LociClient nor LocalLociClient
# exposes a public targeted-deletion API (retention purging is an internal,
# policy-driven, whole-epoch mechanism configured at construction time), and
# the contract for this server is to omit the tool rather than ship a stub.


# ---------------------------------------------------------------------------
# Tool registry & JSON input schemas
# ---------------------------------------------------------------------------


def _coord_schema(axis: str, *, nullable: bool = False) -> dict[str, Any]:
    return {
        "type": ["number", "null"] if nullable else "number",
        "minimum": 0.0,
        "maximum": 1.0,
        "description": f"Normalized {axis} coordinate in [0.0, 1.0].",
    }


def _ms_schema(description: str, *, nullable: bool = False) -> dict[str, Any]:
    return {
        "type": ["integer", "null"] if nullable else "integer",
        "minimum": 0,
        "description": description,
    }


def _vector_schema(description: str, *, nullable: bool = False) -> dict[str, Any]:
    return {
        "type": ["array", "null"] if nullable else "array",
        "items": {"type": "number"},
        "description": description,
    }


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="remember",
        description=(
            "Store an observation in spatial memory (legacy API). Saves an embedding vector "
            "with normalized (x, y, z) position and Unix timestamp in milliseconds."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "vector": _vector_schema("Observation embedding matching LOCI_VECTOR_SIZE."),
                "x": _coord_schema("x"),
                "y": _coord_schema("y"),
                "z": _coord_schema("z"),
                "timestamp_ms": _ms_schema(
                    "Unix timestamp in milliseconds (defaults to current time).",
                    nullable=True,
                ),
                "scene_id": {
                    "type": ["string", "null"],
                    "description": "Scene/episode identifier (defaults to LOCI_SCENE_ID).",
                },
                "metadata": {
                    "type": ["object", "null"],
                    "description": "Optional JSON-serializable metadata object.",
                },
            },
            "required": ["vector", "x", "y", "z"],
            "additionalProperties": False,
        },
        handler=remember,
    ),
    ToolSpec(
        name="recall",
        description=(
            "Recall stored observations by similarity, place, time, or any combination "
            "(legacy API). Returns a list of observations."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "vector": _vector_schema(
                    "Optional query embedding matching LOCI_VECTOR_SIZE.",
                    nullable=True,
                ),
                "x": _coord_schema("x", nullable=True),
                "y": _coord_schema("y", nullable=True),
                "z": _coord_schema("z", nullable=True),
                "radius": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "default": 0.1,
                    "description": "Half-width of the spatial search box (default 0.1).",
                },
                "time_start_ms": _ms_schema(
                    "Optional inclusive start Unix timestamp in milliseconds.",
                    nullable=True,
                ),
                "time_end_ms": _ms_schema(
                    "Optional inclusive end Unix timestamp in milliseconds.",
                    nullable=True,
                ),
                "scene_id": {
                    "type": ["string", "null"],
                    "description": "Optional scene/episode filter.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 5,
                    "description": "Maximum number of observations to return (default 5).",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        handler=recall,
    ),
    ToolSpec(
        name="novelty",
        description=(
            "Score how novel an observation embedding is in [0, 1] compared to memory "
            "(legacy API). Optionally restrict comparison to a position (radius 0.3)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "vector": _vector_schema("Observation embedding matching LOCI_VECTOR_SIZE."),
                "x": _coord_schema("x", nullable=True),
                "y": _coord_schema("y", nullable=True),
                "z": _coord_schema("z", nullable=True),
            },
            "required": ["vector"],
            "additionalProperties": False,
        },
        handler=novelty,
    ),
    ToolSpec(
        name="trajectory",
        description=(
            "Walk the chronologically ordered sequence of observations in the same scene "
            "around a remembered state id (legacy API)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "state_id": {
                    "type": "string",
                    "description": "Identifier of the anchor state returned by remember/recall.",
                },
                "steps_back": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 20,
                    "description": "Maximum number of preceding states to include (default 20).",
                },
                "steps_forward": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 20,
                    "description": "Maximum number of following states to include (default 20).",
                },
            },
            "required": ["state_id"],
            "additionalProperties": False,
        },
        handler=trajectory,
    ),
    ToolSpec(
        name="memory_stats",
        description=(
            "Describe backend mode, embedding dimensionality, epoch size, total_states, "
            "and oldest/newest timestamps (legacy API)."
        ),
        input_schema={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        handler=memory_stats,
    ),
    ToolSpec(
        name="loci_observe",
        description=(
            "Store a 4D observation at normalized position (x, y, z) and Unix timestamp t (ms) "
            "with an embedding vector and optional JSON metadata."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "x": _coord_schema("x"),
                "y": _coord_schema("y"),
                "z": _coord_schema("z"),
                "t": _ms_schema(
                    "Unix timestamp in milliseconds (defaults to current time when omitted/null).",
                    nullable=True,
                ),
                "embedding": _vector_schema("Observation embedding matching LOCI_VECTOR_SIZE."),
                "metadata": {
                    "type": ["object", "null"],
                    "description": "Optional JSON-serializable metadata object (no NaN/Inf).",
                },
            },
            "required": ["x", "y", "z", "embedding"],
            "additionalProperties": False,
        },
        handler=loci_observe,
    ),
    ToolSpec(
        name="loci_novelty",
        description=(
            "Score how novel an observation is near (x, y, z) within radius (default 0.3), "
            "optionally restricting history to timestamps in [0, t]. Returns novelty in [0, 1]."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "x": _coord_schema("x"),
                "y": _coord_schema("y"),
                "z": _coord_schema("z"),
                "t": _ms_schema(
                    "Optional causal cutoff Unix timestamp in milliseconds.",
                    nullable=True,
                ),
                "embedding": _vector_schema("Observation embedding matching LOCI_VECTOR_SIZE."),
                "radius": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "default": 0.3,
                    "description": "Spatial search radius around (x, y, z) (default 0.3).",
                },
            },
            "required": ["x", "y", "z", "embedding"],
            "additionalProperties": False,
        },
        handler=loci_novelty,
    ),
    ToolSpec(
        name="loci_recall",
        description=(
            "Recall observations near (x, y, z) within radius (default 0.1) and optional "
            "time_window ({start_ms, end_ms}), ordered newest first."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "x": _coord_schema("x"),
                "y": _coord_schema("y"),
                "z": _coord_schema("z"),
                "radius": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "default": 0.1,
                    "description": "Half-width of the spatial search box (default 0.1).",
                },
                "time_window": {
                    "type": ["object", "null"],
                    "properties": {
                        "start_ms": _ms_schema(
                            "Optional inclusive start Unix timestamp in milliseconds.",
                            nullable=True,
                        ),
                        "end_ms": _ms_schema(
                            "Optional inclusive end Unix timestamp in milliseconds.",
                            nullable=True,
                        ),
                    },
                    "additionalProperties": False,
                    "description": "Optional time range filter {start_ms, end_ms}.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 10,
                    "description": "Maximum number of observations to return (default 10).",
                },
            },
            "required": ["x", "y", "z"],
            "additionalProperties": False,
        },
        handler=loci_recall,
    ),
    ToolSpec(
        name="loci_diff",
        description=(
            "Compare a 16x16x16 3D grid between timestamps t1 and t2 (ms), sorted largest "
            "change first. For each cell observed in (t1, t2], reports change='changed' when "
            "1 - cosine exceeds threshold (default 0.2) against the latest baseline at <= t1, "
            "or change='appeared' (distance=1.0, cosine_similarity=0.0, before=null) "
            "unconditionally when no baseline exists at <= t1. Cells observed at <= t1 with no "
            "observation in (t1, t2] are not marked disappeared because absence of observation "
            "is not evidence of removal."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "t1": _ms_schema("Baseline Unix timestamp in milliseconds."),
                "t2": _ms_schema("Comparison Unix timestamp in milliseconds (>= t1)."),
                "threshold": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 0.2,
                    "description": "Minimum cosine distance (1 - cosine) to report (default 0.2).",
                },
            },
            "required": ["t1", "t2"],
            "additionalProperties": False,
        },
        handler=loci_diff,
    ),
    ToolSpec(
        name="loci_stats",
        description=(
            "Return store statistics including backend config, state_count, query_count, "
            "p50_query_latency_ms over the last 1000 query calls, and 4D bounding_box."
        ),
        input_schema={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        handler=loci_stats,
    ),
)

_TOOLS = tuple(spec.handler for spec in TOOL_SPECS)


# ---------------------------------------------------------------------------
# Server assembly & CLI entry point
# ---------------------------------------------------------------------------


def build_server() -> FastMCP:
    """Create the FastMCP server and register all Loci memory tools."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(_INSTALL_HINT) from exc

    server = FastMCP(SERVER_NAME, instructions=SERVER_INSTRUCTIONS)
    for fn in _TOOLS:
        server.tool()(fn)
    return server


def main() -> None:
    """Entry point for the ``loci-mcp`` console script."""
    parser = argparse.ArgumentParser(
        prog="loci-mcp",
        description=(
            "Run the Loci MCP server (spatial memory for agents) on stdio. "
            "Configure via LOCI_MCP_MODE, LOCI_MCP_TRANSPORT, QDRANT_URL, "
            "LOCI_CLOUD_URL, LOCI_API_KEY, LOCI_VECTOR_SIZE, LOCI_EPOCH_SIZE_MS, "
            "LOCI_DISTANCE, LOCI_SCENE_ID. See docs/MCP_SERVER.md."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=_VALID_TRANSPORTS,
        default=None,
        help=(
            "MCP transport to run: 'stdio' (default, zero extra dependencies) or "
            "'fastmcp' (requires pip install 'loci-stdb[mcp]'). Overrides LOCI_MCP_TRANSPORT."
        ),
    )
    args = parser.parse_args()

    if args.transport is not None:
        transport = args.transport
    else:
        transport = os.environ.get("LOCI_MCP_TRANSPORT", "stdio").strip().lower() or "stdio"
    if transport not in _VALID_TRANSPORTS:
        print(
            f"loci-mcp: LOCI_MCP_TRANSPORT must be one of {list(_VALID_TRANSPORTS)}, "
            f"got {transport!r}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    try:
        load_config()  # fail fast on bad configuration, before stdio starts
    except RuntimeError as exc:
        print(f"loci-mcp: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    if transport == "stdio":
        run_stdio()
        return

    try:
        server = build_server()
    except RuntimeError as exc:
        print(f"loci-mcp: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
