"""Ergonomic 4D spatial-temporal memory SDK.

``Loci`` is the 60-second on-ramp for robotics and Physical AI: store a
world-state observation, score whether the current view is new, and recall
what was seen near a place. It wraps :class:`~loci.local_client.LocalLociClient`
by default, so it runs in-process with no Docker, Qdrant, or server.

Existing clients, CLI commands, and imports are unchanged. Drop down to
``memory.client`` (a ``LocalLociClient`` or any compatible client) when you
need the full query / trajectory / consolidation API.

Example:
    >>> from loci import Loci
    >>> memory = Loci(vector_size=4)
    >>> _ = memory.observe((0.2, 0.3, 0.4), embedding=[1.0, 0.0, 0.0, 0.0])
    >>> result = memory.novelty((0.2, 0.3, 0.4), embedding=[1.0, 0.0, 0.0, 0.0])
    >>> result.score < 0.1
    True
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from loci.local_client import LocalLociClient
from loci.retrieval.predict import PredictRetrieveResult
from loci.schema import WorldState

# Tuned from the in-repo 3D room evaluations (MuJoCo patrol, AI2-THOR
# FloorPlan1, walking-quadruped maze): a 0.08 search radius in normalised
# room coordinates keeps neighbouring stations from bleeding into the same
# Hilbert neighbourhood, and Hilbert order 8 is a ~0.4%-of-room cell.
DEFAULT_RADIUS = 0.08
DEFAULT_NOVELTY_THRESHOLD = 0.5
DEFAULT_SPATIAL_RESOLUTION = 8
DEFAULT_VECTOR_SIZE = 32
DEFAULT_LIMIT = 10
_NOVELTY_MATCH_LIMIT = 5
_RECALL_OVERFETCH = 5
_SECONDS_VS_MS_CUTOFF = 1e11

XYZ = Sequence[float]
Embedding = Sequence[float] | Any
Timestamp = int | float | datetime | None
TimeWindow = tuple[Timestamp, Timestamp]
WorldBounds = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class NoveltyResult:
    """Real-time 4D novelty score plus match and latency details.

    Attributes:
        score: Novelty in ``[0, 1]``. ``0.0`` is an essentially exact local
            match; ``1.0`` means nothing similar was remembered near this locus.
        latency_ms: Wall-clock time spent scoring, in milliseconds.
        is_novel: ``True`` when ``score >= threshold``.
        threshold: Decision threshold used for :attr:`is_novel`.
        best_cosine: Highest clamped cosine similarity among local matches.
        nearest: Closest matching remembered state, if any.
        matches: Local matches ranked by the underlying retriever.
        xyz: Query position in the caller's coordinate frame.
        timestamp_ms: Query time in milliseconds.
        radius: Spatial radius used for the local search, in caller units.
    """

    score: float
    latency_ms: float
    is_novel: bool
    threshold: float
    best_cosine: float
    nearest: WorldState | None
    matches: tuple[WorldState, ...]
    xyz: tuple[float, float, float]
    timestamp_ms: int
    radius: float


def is_novel(score: float, threshold: float = DEFAULT_NOVELTY_THRESHOLD) -> bool:
    """Return whether *score* meets or exceeds *threshold*.

    The default ``0.5`` is a clean split for orthogonal / well-separated
    embeddings (familiar ≈ 0, unseen ≈ 1). Room-patrol visual descriptors
    in the MuJoCo / AI2-THOR evals used tighter thresholds (~0.04); pass
    that value here when your embeddings behave the same way.
    """
    if not math.isfinite(score):
        return True
    return float(score) >= float(threshold)


class Loci:
    """In-process 4D spatial-temporal memory with ``observe`` / ``novelty`` / ``recall``.

    Args:
        vector_size: Embedding dimensionality. ``None`` infers it from the
            first observation (falls back to 32 if a spatial recall runs first).
        radius: Default spatial radius for :meth:`novelty` and :meth:`recall`.
            ``0.08`` is the room-eval default in normalised ``[0, 1]``
            coordinates. When ``world_bounds`` is set, pass radius in those
            world units (metres, typically).
        novelty_threshold: Default threshold for :attr:`NoveltyResult.is_novel`.
        world_bounds: Optional ``((xmin, xmax), (ymin, ymax), (zmin, zmax))``.
            When set, ``xyz`` and ``radius`` are interpreted in world units
            and mapped into the ``[0, 1]`` store coordinates.
        spatial_resolution: Hilbert order used as the coarsest query
            resolution. Default ``8`` keeps neighbouring stations in a room
            from sharing a coarse cell.
        client: Optional existing client with ``insert`` / ``query`` /
            ``predict_and_retrieve``. Defaults to an in-process
            :class:`~loci.local_client.LocalLociClient`.
        scene_id: Default scene label stored on observations.
        decay_lambda: Temporal decay for the default local client. ``0.0``
            keeps novelty and recall independent of wall-clock time.
        distance: Distance metric for the default local client.
        epoch_size_ms: Logical epoch width for the default local client.
        encoder: Optional visual encoder used by :meth:`observe_image` and
            :meth:`recall_text`. Requires ``loci-stdb[vision]`` or
            ``loci-stdb[vision-onnx]`` for the built-in implementations.
    """

    def __init__(
        self,
        vector_size: int | None = None,
        *,
        radius: float = DEFAULT_RADIUS,
        novelty_threshold: float = DEFAULT_NOVELTY_THRESHOLD,
        world_bounds: WorldBounds | None = None,
        spatial_resolution: int = DEFAULT_SPATIAL_RESOLUTION,
        client: Any | None = None,
        scene_id: str = "default",
        decay_lambda: float = 0.0,
        distance: str = "cosine",
        epoch_size_ms: int = 5000,
        encoder: Any | None = None,
    ) -> None:
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}")
        if not (0.0 <= novelty_threshold <= 1.0):
            raise ValueError(f"novelty_threshold must be in [0, 1], got {novelty_threshold}")
        if vector_size is not None and vector_size <= 0:
            raise ValueError(f"vector_size must be positive, got {vector_size}")
        if spatial_resolution <= 0:
            raise ValueError(f"spatial_resolution must be positive, got {spatial_resolution}")

        self.radius = float(radius)
        self.novelty_threshold = float(novelty_threshold)
        self.scene_id = scene_id
        self.spatial_resolution = int(spatial_resolution)
        self._world_bounds = _validate_world_bounds(world_bounds)
        self._decay_lambda = decay_lambda
        self._distance = distance
        self._epoch_size_ms = epoch_size_ms
        self._vector_size = vector_size
        self._client = client
        self._encoder = encoder
        self._label_index: dict[str, WorldState] = {}

        if encoder is not None and vector_size is None:
            inferred_dim = getattr(encoder, "dim", None)
            if isinstance(inferred_dim, int) and inferred_dim > 0:
                self._vector_size = inferred_dim
        if client is not None and self._vector_size is None:
            inferred = getattr(client, "_vector_size", None)
            if isinstance(inferred, int) and inferred > 0:
                self._vector_size = inferred

    @property
    def client(self) -> Any:
        """Underlying storage client (``LocalLociClient`` unless one was injected)."""
        return self._ensure_client(self._vector_size or DEFAULT_VECTOR_SIZE)

    @property
    def vector_size(self) -> int | None:
        """Configured or inferred embedding dimensionality, if known."""
        return self._vector_size

    @property
    def encoder(self) -> Any | None:
        """Optional visual encoder attached to this memory."""
        return self._encoder

    def observe(
        self,
        xyz: XYZ,
        t: Timestamp = None,
        embedding: Embedding | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        scene_id: str | None = None,
        confidence: float = 1.0,
    ) -> str:
        """Store a 4D ``(x, y, z, t)`` world-state observation.

        Args:
            xyz: Position as ``(x, y, z)``. Normalised ``[0, 1]`` unless
                ``world_bounds`` was set on the constructor.
            t: Observation time. ``None`` uses the current wall clock.
                Integers ``>= 1e11`` are milliseconds since epoch; smaller
                numeric values are treated as seconds. ``datetime`` is accepted.
            embedding: Observation vector (list, NumPy array, or torch tensor).
            metadata: Optional JSON-serialisable payload stored verbatim.
            scene_id: Scene label; defaults to the instance ``scene_id``.
            confidence: Confidence in ``[0, 1]``.

        Returns:
            The store-assigned state id.
        """
        if embedding is None:
            raise ValueError("embedding is required")
        vector = _as_vector(embedding)
        client = self._ensure_client(len(vector))
        nx, ny, nz = self._to_store_xyz(xyz)
        timestamp_ms = _as_timestamp_ms(t)
        payload = dict(metadata) if metadata is not None else {}
        if self._world_bounds is not None and "xyz_world" not in payload:
            payload["xyz_world"] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
        state = WorldState(
            x=nx,
            y=ny,
            z=nz,
            timestamp_ms=timestamp_ms,
            vector=vector,
            scene_id=self.scene_id if scene_id is None else scene_id,
            confidence=confidence,
            metadata=payload,
        )
        state_id = str(client.insert(state))
        label = payload.get("label")
        if isinstance(label, str) and label:
            state.id = state_id
            self._label_index[label] = state
        return state_id

    def observe_image(
        self,
        xyz: XYZ,
        image: Any,
        t: Timestamp = None,
        metadata: dict[str, Any] | None = None,
        *,
        encoder: Any | None = None,
        scene_id: str | None = None,
        confidence: float = 1.0,
    ) -> str:
        """Encode a raw RGB frame and store it as a 4D observation.

        *image* may be a ``PIL.Image``, HWC/CHW ``numpy.ndarray``, filesystem
        path, or ``torch.Tensor``. See :meth:`observe` for *xyz* / *t*.
        """
        resolved = encoder if encoder is not None else self._encoder
        if resolved is None:
            raise ValueError("encoder is required; pass encoder=... or construct Loci(encoder=...)")
        payload = dict(metadata) if metadata is not None else {}
        payload.setdefault("encoder", getattr(resolved, "name", type(resolved).__name__))
        embedding = resolved.encode_image(image)
        return self.observe(
            xyz,
            t=t,
            embedding=embedding,
            metadata=payload,
            scene_id=scene_id,
            confidence=confidence,
        )

    def recall_text(
        self,
        query: str,
        xyz: XYZ | None = None,
        radius: float | None = None,
        time_window: TimeWindow | None = None,
        limit: int = DEFAULT_LIMIT,
        *,
        encoder: Any | None = None,
        scene_id: str | None = None,
    ) -> list[WorldState]:
        """Recall observations whose image embedding matches a text query.

        Requires an open-vocabulary encoder with ``encode_text`` (SigLIP /
        OpenCLIP). DINOv2 and image-only ONNX encoders raise ``TypeError``.
        """
        resolved = encoder if encoder is not None else self._encoder
        if resolved is None:
            raise ValueError("encoder is required; pass encoder=... or construct Loci(encoder=...)")
        encode_text = getattr(resolved, "encode_text", None)
        if not callable(encode_text):
            raise TypeError(
                f"encoder {getattr(resolved, 'name', type(resolved).__name__)!r} does not "
                "support encode_text; use SigLIPEncoder for recall_text()"
            )
        try:
            embedding = encode_text(query)
        except NotImplementedError as exc:
            raise TypeError(
                f"encoder {getattr(resolved, 'name', type(resolved).__name__)!r} does not "
                "support encode_text; use SigLIPEncoder for recall_text()"
            ) from exc
        return self.recall(
            xyz,
            radius=radius,
            time_window=time_window,
            limit=limit,
            embedding=embedding,
            scene_id=scene_id,
        )

    def novelty(
        self,
        xyz: XYZ,
        t: Timestamp = None,
        embedding: Embedding | None = None,
        radius: float | None = None,
        *,
        threshold: float | None = None,
        time_window: TimeWindow | None = None,
        limit: int = _NOVELTY_MATCH_LIMIT,
    ) -> NoveltyResult:
        """Score how novel an observation is near a 4D locus.

        Compares *embedding* with historical states inside *radius* of *xyz*.
        When *t* is given and *time_window* is omitted, only memories with
        ``timestamp_ms <= t`` are considered, so a live query is not matched
        against itself after a later insert.

        Args:
            xyz: Query position.
            t: Query time; ``None`` uses now. See :meth:`observe` for units.
            embedding: Current observation vector.
            radius: Spatial search radius; defaults to the instance radius.
            threshold: Override for :attr:`NoveltyResult.is_novel`.
            time_window: Optional ``(start, end)`` absolute time range.
            limit: Maximum matches to return in :attr:`NoveltyResult.matches`.

        Returns:
            :class:`NoveltyResult` with score, latency, and nearest match.
        """
        if embedding is None:
            raise ValueError("embedding is required")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        search_radius = self.radius if radius is None else float(radius)
        if search_radius <= 0:
            raise ValueError(f"radius must be positive, got {search_radius}")
        decision = self.novelty_threshold if threshold is None else float(threshold)
        if not (0.0 <= decision <= 1.0):
            raise ValueError(f"threshold must be in [0, 1], got {decision}")

        vector = _as_vector(embedding)
        client = self._ensure_client(len(vector))
        store_xyz = self._to_store_xyz(xyz)
        timestamp_ms = _as_timestamp_ms(t)
        window = self._novelty_window(t, timestamp_ms, time_window)
        store_radius = self._store_search_radius(search_radius)

        started = time.perf_counter()
        raw = client.predict_and_retrieve(
            context_vector=vector,
            predictor_fn=lambda v: v,
            current_position=store_xyz,
            current_timestamp_ms=timestamp_ms,
            spatial_search_radius=store_radius,
            limit=limit,
            return_prediction=True,
            search_time_window_ms=window,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0

        if isinstance(raw, PredictRetrieveResult):
            matches = tuple(raw.results)
            score = float(raw.prediction_novelty)
            if raw.retrieval_latency_ms > 0:
                latency_ms = float(raw.retrieval_latency_ms)
        elif isinstance(raw, list):
            matches = tuple(raw)
            score = 1.0 if not matches else max(0.0, min(1.0, 1.0 - _best_cosine(vector, matches)))
        else:
            raise TypeError(f"unexpected novelty result type: {type(raw)!r}")

        best = _best_cosine(vector, matches)
        nearest = matches[0] if matches else None
        query_xyz = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        return NoveltyResult(
            score=score,
            latency_ms=latency_ms,
            is_novel=is_novel(score, decision),
            threshold=decision,
            best_cosine=best,
            nearest=nearest,
            matches=matches,
            xyz=query_xyz,
            timestamp_ms=timestamp_ms,
            radius=search_radius,
        )

    def recall(
        self,
        xyz: XYZ | None = None,
        radius: float | None = None,
        time_window: TimeWindow | None = None,
        limit: int = DEFAULT_LIMIT,
        *,
        embedding: Embedding | None = None,
        scene_id: str | None = None,
    ) -> list[WorldState]:
        """Retrieve remembered world states near a 3D/4D region.

        Args:
            xyz: Region centre. ``None`` searches by time / embedding only.
            radius: Search radius around *xyz*; defaults to the instance radius.
            time_window: Optional ``(start, end)`` absolute time range.
            limit: Maximum number of states to return.
            embedding: Optional query vector. When omitted, matches are
                ordered by distance to *xyz* (then recency).
            scene_id: Optional scene filter.

        Returns:
            Matching :class:`~loci.schema.WorldState` objects.
        """
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        search_radius = self.radius if radius is None else float(radius)
        if xyz is not None and search_radius <= 0:
            raise ValueError(f"radius must be positive, got {search_radius}")

        vector: list[float] | None = None if embedding is None else _as_vector(embedding)
        dim = len(vector) if vector is not None else (self._vector_size or DEFAULT_VECTOR_SIZE)
        client = self._ensure_client(dim)

        bounds = None
        query_xyz: tuple[float, float, float] | None = None
        store_xyz = None
        if xyz is not None:
            query_xyz = _as_xyz(xyz)
            store_xyz = self._to_store_xyz(xyz)
            bounds = self._store_bounds(store_xyz, search_radius)

        window = None if time_window is None else self._parse_window(time_window)
        query_vector = vector if vector is not None else _uniform_vector(dim)
        fetch_limit = limit if vector is not None else max(limit * _RECALL_OVERFETCH, 50)

        extra_filter = {"scene_id": scene_id} if scene_id is not None else None
        query_scored = getattr(client, "query_scored", None)
        hits: list[WorldState]
        if callable(query_scored):
            scored = query_scored(
                vector=query_vector,
                spatial_bounds=bounds,
                time_window_ms=window,
                limit=fetch_limit,
                _extra_payload_filter=extra_filter,
            )
            hits = [item.state for item in scored]
        else:
            hits = list(
                client.query(
                    vector=query_vector,
                    spatial_bounds=bounds,
                    time_window_ms=window,
                    limit=fetch_limit,
                )
            )
            if scene_id is not None:
                hits = [state for state in hits if state.scene_id == scene_id]

        if query_xyz is not None:
            hits = [
                state
                for state in hits
                if self._distance_to(state, query_xyz) <= search_radius + 1e-12
            ]
            if vector is None:
                hits.sort(
                    key=lambda state: (self._distance_to(state, query_xyz), -state.timestamp_ms)
                )
        elif vector is None:
            hits.sort(key=lambda state: state.timestamp_ms, reverse=True)

        return hits[:limit]

    def where(
        self,
        label: str,
        *,
        scene_id: str | None = None,
        limit: int = DEFAULT_LIMIT,
        scan_limit: int = 10_000,
    ) -> list[WorldState]:
        """Recall remembered states whose ``metadata["label"]`` equals *label*.

        Results are newest-first. This is the SDK analogue of asking
        ``where("mug")``: the top hit is the locus an agent would act on.
        """
        if not isinstance(label, str) or not label:
            raise ValueError(f"label must be a non-empty string, got {label!r}")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        if scan_limit <= 0:
            raise ValueError(f"scan_limit must be positive, got {scan_limit}")

        indexed = self._label_index.get(label)
        hits: list[WorldState] = []
        if indexed is not None and (scene_id is None or indexed.scene_id == scene_id):
            hits.append(indexed)

        scanned = self.recall(limit=scan_limit, scene_id=scene_id)
        seen_ids = {state.id for state in hits if state.id}
        for state in scanned:
            if str(state.metadata.get("label", "")) != label:
                continue
            if state.id and state.id in seen_ids:
                continue
            hits.append(state)
            if state.id:
                seen_ids.add(state.id)
        hits.sort(key=lambda state: state.timestamp_ms, reverse=True)
        if hits:
            self._label_index[label] = hits[0]
        return hits[:limit]

    def diff(
        self,
        t1: Any,
        t2: Any,
        threshold: float = 0.1,
        **kwargs: Any,
    ) -> Any:
        """Compare two time windows via the underlying client's ``diff()``."""
        client = self.client
        diff = getattr(client, "diff", None)
        if not callable(diff):
            raise TypeError("underlying client does not support diff()")
        return diff(t1, t2, threshold=threshold, **kwargs)

    def is_novel(self, score: float, threshold: float | None = None) -> bool:
        """Return whether *score* is novel under this instance's threshold."""
        decision = self.novelty_threshold if threshold is None else float(threshold)
        return is_novel(score, decision)

    def _ensure_client(self, vector_size: int) -> Any:
        if vector_size <= 0:
            raise ValueError(f"embedding dimension must be positive, got {vector_size}")
        if self._vector_size is None:
            self._vector_size = vector_size
        elif vector_size != self._vector_size:
            raise ValueError(f"embedding dimension {vector_size} != configured {self._vector_size}")

        if self._client is None:
            self._client = LocalLociClient(
                epoch_size_ms=self._epoch_size_ms,
                spatial_resolution=self.spatial_resolution,
                vector_size=self._vector_size,
                decay_lambda=self._decay_lambda,
                distance=self._distance,
            )
        return self._client

    def _to_store_xyz(self, xyz: XYZ) -> tuple[float, float, float]:
        x, y, z = _as_xyz(xyz)
        if self._world_bounds is None:
            return x, y, z
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = self._world_bounds
        return (
            _normalize_axis(x, xmin, xmax, "x"),
            _normalize_axis(y, ymin, ymax, "y"),
            _normalize_axis(z, zmin, zmax, "z"),
        )

    def _axis_store_radii(self, radius: float) -> tuple[float, float, float]:
        if self._world_bounds is None:
            r = float(radius)
            return (r, r, r)
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = self._world_bounds
        r = float(radius)
        return (r / (xmax - xmin), r / (ymax - ymin), r / (zmax - zmin))

    def _store_search_radius(self, radius: float) -> float:
        # predict_and_retrieve takes one isotropic radius; use the largest
        # per-axis normalised half-width so the box still covers the ball.
        return max(self._axis_store_radii(radius))

    def _store_bounds(
        self, store_xyz: tuple[float, float, float], radius: float
    ) -> dict[str, float]:
        rx, ry, rz = self._axis_store_radii(radius)
        x, y, z = store_xyz
        return {
            "x_min": max(0.0, x - rx),
            "x_max": min(1.0, x + rx),
            "y_min": max(0.0, y - ry),
            "y_max": min(1.0, y + ry),
            "z_min": max(0.0, z - rz),
            "z_max": min(1.0, z + rz),
        }

    def _state_xyz(self, state: WorldState) -> tuple[float, float, float]:
        stored = state.metadata.get("xyz_world")
        if (
            self._world_bounds is not None
            and isinstance(stored, (list, tuple))
            and len(stored) == 3
        ):
            return (float(stored[0]), float(stored[1]), float(stored[2]))
        if self._world_bounds is None:
            return (state.x, state.y, state.z)
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = self._world_bounds
        return (
            xmin + state.x * (xmax - xmin),
            ymin + state.y * (ymax - ymin),
            zmin + state.z * (zmax - zmin),
        )

    def _distance_to(self, state: WorldState, xyz: tuple[float, float, float]) -> float:
        sx, sy, sz = self._state_xyz(state)
        return math.sqrt((sx - xyz[0]) ** 2 + (sy - xyz[1]) ** 2 + (sz - xyz[2]) ** 2)

    def _novelty_window(
        self,
        t: Timestamp,
        timestamp_ms: int,
        time_window: TimeWindow | None,
    ) -> tuple[int, int] | None:
        if time_window is not None:
            return self._parse_window(time_window)
        if t is None:
            return None
        return (0, timestamp_ms)

    def _parse_window(self, window: TimeWindow) -> tuple[int, int]:
        start_raw, end_raw = window
        start = 0 if start_raw is None else _as_timestamp_ms(start_raw)
        end = _as_timestamp_ms(end_raw) if end_raw is not None else _as_timestamp_ms(None)
        if end < start:
            raise ValueError(f"time_window end ({end}) < start ({start})")
        return (start, end)


def _as_xyz(xyz: XYZ) -> tuple[float, float, float]:
    values = _as_sequence(xyz)
    if len(values) != 3:
        raise ValueError(f"xyz must have length 3, got {len(values)}")
    return (float(values[0]), float(values[1]), float(values[2]))


def _as_vector(embedding: Embedding) -> list[float]:
    values = _as_sequence(embedding)
    if not values:
        raise ValueError("embedding must be a non-empty vector")
    vector = [float(v) for v in values]
    if not all(math.isfinite(v) for v in vector):
        raise ValueError("embedding must contain only finite floats")
    return vector


def _as_sequence(value: Any) -> list[Any]:
    if value is None:
        raise ValueError("expected a sequence, got None")
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (str, bytes)):
        raise ValueError("expected a numeric sequence")
    try:
        seq = list(value)
    except TypeError as exc:
        raise ValueError(f"expected a numeric sequence, got {type(value)!r}") from exc
    if seq and isinstance(seq[0], (list, tuple)):
        if len(seq) == 1:
            seq = list(seq[0])
        else:
            raise ValueError("expected a 1-D vector")
    return seq


def _as_timestamp_ms(t: Timestamp) -> int:
    if t is None:
        return int(time.time() * 1000)
    if isinstance(t, datetime):
        return int(t.timestamp() * 1000)
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise ValueError(f"t must be a timestamp, datetime, or None, got {type(t)!r}")
    value = float(t)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"t must be a non-negative finite timestamp, got {t}")
    if value < _SECONDS_VS_MS_CUTOFF:
        value *= 1000.0
    return int(value)


def _validate_world_bounds(bounds: WorldBounds | None) -> WorldBounds | None:
    if bounds is None:
        return None
    if len(bounds) != 3:
        raise ValueError("world_bounds must be ((xmin, xmax), (ymin, ymax), (zmin, zmax))")
    cleaned: list[tuple[float, float]] = []
    for axis, pair in zip(("x", "y", "z"), bounds, strict=True):
        lo, hi = float(pair[0]), float(pair[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            raise ValueError(f"world_bounds {axis} must satisfy min < max, got {(lo, hi)}")
        cleaned.append((lo, hi))
    return (cleaned[0], cleaned[1], cleaned[2])


def _normalize_axis(value: float, lo: float, hi: float, axis: str) -> float:
    mapped = (float(value) - lo) / (hi - lo)
    if mapped < 0.0 or mapped > 1.0:
        raise ValueError(f"{axis}={value} is outside world_bounds [{lo}, {hi}]")
    return mapped


def _clamped_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += float(x) * float(y)
        na += float(x) * float(x)
        nb += float(y) * float(y)
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


def _best_cosine(vector: Sequence[float], matches: Sequence[WorldState]) -> float:
    if not matches:
        return 0.0
    return max(_clamped_cosine(vector, state.vector) for state in matches)


def _uniform_vector(dim: int) -> list[float]:
    scale = 1.0 / math.sqrt(dim)
    return [scale] * dim
