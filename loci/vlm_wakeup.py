"""Novelty-triggered VLM wakeup gate built on LOCI spatiotemporal memory.

Uses :class:`LocalLociClient` and :class:`PredictThenRetrieve` to score
incoming observations against stored scene memory and invoke a VLM callback
only when a meaningful change occurs.
"""

from __future__ import annotations

import inspect
import logging
import math
import numbers
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypeGuard

from loci.local_client import LocalLociClient
from loci.retrieval.predict import PredictThenRetrieve
from loci.retrieval.similarity import best_clamped_cosine
from loci.schema import WorldState

logger = logging.getLogger(__name__)

NoveltyMode = Literal["latest", "historical"]
CallbackErrorPolicy = Literal["raise", "suppress"]
GateReason = Literal[
    "triggered",
    "below_threshold",
    "hysteresis",
    "debounce",
    "cooldown",
    "cell_cooldown",
    "warmup",
]

_GLOBAL_CELL_KEY: tuple[int, int, int] = (-1, -1, -1)
_VALID_NOVELTY_MODES = ("latest", "historical")
_VALID_ERROR_POLICIES = ("raise", "suppress")
_VALID_SCALE_LEVELS = ("patch", "frame", "sequence")


def _identity_predictor(embedding: list[float]) -> list[float]:
    return embedding


def _is_real_int(value: Any) -> TypeGuard[numbers.Integral]:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _validate_xyz(xyz: Any) -> tuple[float, float, float]:
    if isinstance(xyz, (str, bytes, bytearray, Mapping)) or not hasattr(xyz, "__len__"):
        raise ValueError("xyz must be a length-3 sequence of finite floats in [0, 1]")
    if len(xyz) != 3:
        raise ValueError(f"xyz must have length 3, got {len(xyz)}")
    coords: list[float] = []
    for axis, raw in zip(("x", "y", "z"), xyz, strict=True):
        if isinstance(raw, (bool, complex)):
            raise ValueError(f"{axis} must be a real finite float in [0, 1], got {raw!r}")
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{axis} must be a real finite float in [0, 1], got {raw!r}") from None
        if not math.isfinite(val):
            raise ValueError(f"{axis} must be finite, got {raw!r}")
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{axis} must be in [0, 1], got {val}")
        coords.append(val)
    return (coords[0], coords[1], coords[2])


def _validate_t(t: Any) -> int:
    if not _is_real_int(t):
        raise ValueError(f"t must be a non-negative int (not bool), got {t!r}")
    val = int(t)
    if val < 0:
        raise ValueError(f"t must be >= 0, got {val}")
    return val


def _validate_embedding(embedding: Any, expected_size: int | None) -> list[float]:
    if (
        isinstance(embedding, (str, bytes, bytearray, Mapping))
        or not hasattr(embedding, "__len__")
        or not hasattr(embedding, "__iter__")
    ):
        raise ValueError("embedding must be a non-empty sequence of finite floats")
    if len(embedding) == 0:
        raise ValueError("embedding must be non-empty")
    if expected_size is not None and len(embedding) != expected_size:
        raise ValueError(f"embedding must have length {expected_size}, got {len(embedding)}")
    values: list[float] = []
    for idx, raw in enumerate(embedding):
        if isinstance(raw, (bool, complex)):
            raise ValueError(f"embedding[{idx}] must be a real finite float, got {raw!r}")
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"embedding[{idx}] must be a real finite float, got {raw!r}") from None
        if not math.isfinite(val):
            raise ValueError(f"embedding[{idx}] must be finite, got {raw!r}")
        values.append(val)
    return values


def _cell_for_xyz(xyz: tuple[float, float, float], resolution: int) -> tuple[int, int, int]:
    x, y, z = xyz
    limit = resolution - 1
    return (
        min(limit, max(0, int(x * resolution))),
        min(limit, max(0, int(y * resolution))),
        min(limit, max(0, int(z * resolution))),
    )


def _derive_roi(cell: tuple[int, int, int], resolution: int) -> ROI:
    ix, iy, iz = cell
    inv = 1.0 / resolution
    return ROI(
        x_min=ix * inv,
        x_max=min(1.0, (ix + 1) * inv),
        y_min=iy * inv,
        y_max=min(1.0, (iy + 1) * inv),
        z_min=iz * inv,
        z_max=min(1.0, (iz + 1) * inv),
        cell=cell,
    )


@dataclass(frozen=True)
class ROI:
    """Axis-aligned spatial region of interest for a triggered cell."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    cell: tuple[int, int, int]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation."""
        return {
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "z_min": self.z_min,
            "z_max": self.z_max,
            "cell": list(self.cell),
        }


@dataclass
class GateConfig:
    """Configuration for :class:`NoveltyVLMGate`."""

    trigger_threshold: float = 0.25
    reset_threshold: float = 0.15
    cooldown_ms: int = 0
    cooldown_frames: int = 0
    cell_cooldown_ms: int = 0
    cell_cooldown_frames: int = 0
    min_consecutive_frames: int = 1
    spatial_radius: float = 0.15
    cell_resolution: int = 8
    novelty_mode: NoveltyMode = "latest"
    warmup_frames: int = 0
    remember_on_wakeup: bool = True
    remember_familiar: bool = False
    derive_roi: bool = True
    per_cell_state: bool = True
    callback_error_policy: CallbackErrorPolicy = "raise"
    scene_id: str = "default"
    scale_level: str = "frame"
    vector_size: int | None = None
    retrieval_limit: int = 5
    latency_window: int = 10_000
    predictor_fn: Callable[[list[float]], list[float]] | None = None
    calibrator: Any = None

    def __post_init__(self) -> None:
        if (
            not _is_real_number(self.trigger_threshold)
            or not math.isfinite(float(self.trigger_threshold))
            or not (0.0 < float(self.trigger_threshold) <= 1.0)
        ):
            raise ValueError(
                f"trigger_threshold must be finite in (0, 1], got {self.trigger_threshold!r}"
            )
        if (
            not _is_real_number(self.reset_threshold)
            or not math.isfinite(float(self.reset_threshold))
            or not (0.0 <= float(self.reset_threshold) <= float(self.trigger_threshold))
        ):
            raise ValueError(
                f"reset_threshold must be finite in [0, trigger_threshold], "
                f"got {self.reset_threshold!r}"
            )
        for name in (
            "cooldown_ms",
            "cooldown_frames",
            "cell_cooldown_ms",
            "cell_cooldown_frames",
            "warmup_frames",
        ):
            value = getattr(self, name)
            if not _is_real_int(value) or int(value) < 0:
                raise ValueError(f"{name} must be an int >= 0, got {value!r}")
        for name in (
            "min_consecutive_frames",
            "cell_resolution",
            "retrieval_limit",
            "latency_window",
        ):
            value = getattr(self, name)
            if not _is_real_int(value) or int(value) < 1:
                raise ValueError(f"{name} must be an int >= 1, got {value!r}")
        if (
            not _is_real_number(self.spatial_radius)
            or not math.isfinite(float(self.spatial_radius))
            or not (0.0 < float(self.spatial_radius) <= 1.0)
        ):
            raise ValueError(
                f"spatial_radius must be finite in (0, 1], got {self.spatial_radius!r}"
            )
        if self.novelty_mode not in _VALID_NOVELTY_MODES:
            raise ValueError(
                f"novelty_mode must be one of {_VALID_NOVELTY_MODES}, got {self.novelty_mode!r}"
            )
        if self.callback_error_policy not in _VALID_ERROR_POLICIES:
            raise ValueError(
                f"callback_error_policy must be one of {_VALID_ERROR_POLICIES}, "
                f"got {self.callback_error_policy!r}"
            )
        if self.scale_level not in _VALID_SCALE_LEVELS:
            raise ValueError(
                f"scale_level must be one of {_VALID_SCALE_LEVELS}, got {self.scale_level!r}"
            )
        if self.vector_size is not None and (
            not _is_real_int(self.vector_size) or int(self.vector_size) < 1
        ):
            raise ValueError(f"vector_size must be an int >= 1 or None, got {self.vector_size!r}")
        if self.predictor_fn is not None and not callable(self.predictor_fn):
            raise TypeError("predictor_fn must be callable or None")


@dataclass(frozen=True)
class GateDecision:
    """Result returned by :meth:`NoveltyVLMGate.observe` and ``observe_async``."""

    triggered: bool
    reason: GateReason
    novelty_score: float
    latency_ms: float
    xyz: tuple[float, float, float]
    t: int
    frame_index: int
    cell: tuple[int, int, int]
    roi: ROI | None
    callback_result: Any = None
    callback_error: Exception | None = None


@dataclass
class GateStats:
    """Running telemetry for :class:`NoveltyVLMGate`."""

    frames_seen: int = 0
    vlm_calls: int = 0
    calls_saved: int = 0
    warmup_frames: int = 0
    suppressed_below_threshold: int = 0
    suppressed_by_hysteresis: int = 0
    suppressed_by_debounce: int = 0
    suppressed_by_cooldown: int = 0
    suppressed_by_cell_cooldown: int = 0
    callback_errors: int = 0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=10_000))

    @property
    def savings_pct(self) -> float:
        """Percentage of observed frames that did not wake the VLM."""
        if self.frames_seen == 0:
            return 0.0
        return (self.calls_saved / self.frames_seen) * 100.0

    def _percentile(self, q: float) -> float:
        ordered = sorted(self.latencies_ms)
        n = len(ordered)
        if n == 0:
            return 0.0
        if n == 1:
            return ordered[0]
        pos = (n - 1) * q
        lo = math.floor(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        return ordered[lo] + frac * (ordered[hi] - ordered[lo])

    @property
    def latency_p50_ms(self) -> float:
        """Median gate decision latency in milliseconds."""
        return self._percentile(0.50)

    @property
    def latency_p99_ms(self) -> float:
        """99th-percentile gate decision latency in milliseconds."""
        return self._percentile(0.99)

    @property
    def latency_mean_ms(self) -> float:
        """Mean gate decision latency in milliseconds."""
        if not self.latencies_ms:
            return 0.0
        return sum(self.latencies_ms) / len(self.latencies_ms)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of gate statistics."""
        return {
            "frames_seen": self.frames_seen,
            "vlm_calls": self.vlm_calls,
            "calls_saved": self.calls_saved,
            "warmup_frames": self.warmup_frames,
            "suppressed_below_threshold": self.suppressed_below_threshold,
            "suppressed_by_hysteresis": self.suppressed_by_hysteresis,
            "suppressed_by_debounce": self.suppressed_by_debounce,
            "suppressed_by_cooldown": self.suppressed_by_cooldown,
            "suppressed_by_cell_cooldown": self.suppressed_by_cell_cooldown,
            "callback_errors": self.callback_errors,
            "savings_pct": self.savings_pct,
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p99_ms": self.latency_p99_ms,
            "latency_mean_ms": self.latency_mean_ms,
        }


@dataclass
class _CellState:
    armed: bool = True
    consecutive_novel: int = 0
    last_trigger_t: int | None = None
    last_trigger_frame: int | None = None
    last_learned_t: int | None = None


@dataclass
class _PreparedObservation:
    xyz: tuple[float, float, float]
    t: int
    embedding: list[float]
    cell: tuple[int, int, int]
    state: _CellState
    frame_index: int
    novelty_score: float
    triggered: bool
    reason: GateReason
    roi: ROI | None
    latency_ms: float


class NoveltyVLMGate:
    """Gate VLM invocations behind LOCI spatiotemporal novelty detection.

    Args:
        client: Optional LOCI client (defaults to a lazily created
            :class:`LocalLociClient` sized from the first valid observation).
        on_novelty: Optional callback invoked on trigger as
            ``on_novelty(frame, xyz, t, novelty_score, roi)``.
        config: Optional :class:`GateConfig`.
        **config_overrides: Keyword overrides applied to *config* (or used to
            construct a new :class:`GateConfig` when *config* is ``None``).
    """

    def __init__(
        self,
        client: Any = None,
        on_novelty: Callable[..., Any] | None = None,
        config: GateConfig | None = None,
        **config_overrides: Any,
    ) -> None:
        if config is None:
            self._config = GateConfig(**config_overrides)
        elif config_overrides:
            self._config = replace(config, **config_overrides)
        else:
            self._config = config

        if on_novelty is not None and not callable(on_novelty):
            raise TypeError("on_novelty must be callable or None")

        self._client = client
        self._on_novelty = on_novelty
        self._ptr: PredictThenRetrieve | None = None
        self._ptr_uncalibrated: PredictThenRetrieve | None = None
        self._stats = GateStats(latencies_ms=deque(maxlen=self._config.latency_window))
        self._cell_states: dict[tuple[int, int, int], _CellState] = {}
        self._frame_index = 0
        self._last_trigger_t: int | None = None
        self._last_trigger_frame: int | None = None

        if self._client is not None:
            self._init_retrievers()

    @property
    def client(self) -> Any:
        """Underlying LOCI client, or ``None`` before lazy initialization."""
        return self._client

    @property
    def config(self) -> GateConfig:
        """Active gate configuration."""
        return self._config

    @property
    def stats(self) -> GateStats:
        """Running gate statistics."""
        return self._stats

    def reset_stats(self) -> None:
        """Reset telemetry counters and latency history."""
        self._stats = GateStats(latencies_ms=deque(maxlen=self._config.latency_window))

    def observe(
        self,
        frame: Any,
        xyz: Any,
        t: Any,
        embedding: Any,
        *,
        roi: ROI | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GateDecision:
        """Evaluate an observation synchronously and invoke ``on_novelty`` if triggered."""
        prep = self._evaluate(xyz, t, embedding, roi=roi)
        if not prep.triggered:
            return self._finalize_suppressed(prep, metadata=metadata)

        callback_result: Any = None
        callback_error: Exception | None = None
        if self._on_novelty is not None:
            try:
                raw_result = self._on_novelty(frame, prep.xyz, prep.t, prep.novelty_score, prep.roi)
            except Exception as exc:
                if self._config.callback_error_policy == "raise":
                    self._record_raised_callback_error(prep)
                    raise
                logger.warning("on_novelty callback failed: %s", exc)
                self._stats.callback_errors += 1
                callback_error = exc
            else:
                if inspect.isawaitable(raw_result):
                    if inspect.iscoroutine(raw_result):
                        raw_result.close()
                    raise TypeError(
                        "on_novelty returned an awaitable; use observe_async() instead of observe()"
                    )
                callback_result = raw_result

        return self._finalize_triggered(
            prep,
            callback_result=callback_result,
            callback_error=callback_error,
            metadata=metadata,
        )

    async def observe_async(
        self,
        frame: Any,
        xyz: Any,
        t: Any,
        embedding: Any,
        *,
        roi: ROI | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GateDecision:
        """Evaluate an observation asynchronously, awaiting async ``on_novelty`` callbacks."""
        prep = self._evaluate(xyz, t, embedding, roi=roi)
        if not prep.triggered:
            return self._finalize_suppressed(prep, metadata=metadata)

        callback_result: Any = None
        callback_error: Exception | None = None
        if self._on_novelty is not None:
            try:
                raw_result = self._on_novelty(frame, prep.xyz, prep.t, prep.novelty_score, prep.roi)
                if inspect.isawaitable(raw_result):
                    callback_result = await raw_result
                else:
                    callback_result = raw_result
            except Exception as exc:
                if self._config.callback_error_policy == "raise":
                    self._record_raised_callback_error(prep)
                    raise
                logger.warning("on_novelty callback failed: %s", exc)
                self._stats.callback_errors += 1
                callback_error = exc

        return self._finalize_triggered(
            prep,
            callback_result=callback_result,
            callback_error=callback_error,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _init_retrievers(self) -> None:
        self._ptr = PredictThenRetrieve(self._client, calibrator=self._config.calibrator)
        self._ptr_uncalibrated = (
            PredictThenRetrieve(self._client, calibrator=None)
            if self._config.calibrator is not None
            else self._ptr
        )

    def _expected_vector_size(self) -> int | None:
        if self._config.vector_size is not None:
            return int(self._config.vector_size)
        if self._client is not None:
            client_size = getattr(self._client, "_vector_size", None)
            if _is_real_int(client_size):
                return int(client_size)
        return None

    def _ensure_client(self, vector_size: int) -> None:
        if self._client is None:
            self._client = LocalLociClient(vector_size=vector_size)
            self._init_retrievers()

    def _get_cell_state(self, cell: tuple[int, int, int]) -> _CellState:
        key = cell if self._config.per_cell_state else _GLOBAL_CELL_KEY
        state = self._cell_states.get(key)
        if state is None:
            state = _CellState()
            self._cell_states[key] = state
        return state

    def _compute_novelty(
        self,
        xyz: tuple[float, float, float],
        t: int,
        embedding: list[float],
        state: _CellState,
    ) -> float:
        assert self._ptr is not None and self._ptr_uncalibrated is not None
        predictor = self._config.predictor_fn or _identity_predictor

        if self._config.novelty_mode == "historical":
            result = self._ptr.retrieve(
                context_vector=embedding,
                predictor_fn=predictor,
                future_horizon_ms=0,
                current_position=xyz,
                current_timestamp_ms=t,
                spatial_search_radius=self._config.spatial_radius,
                limit=self._config.retrieval_limit,
                alpha=1.0,
                search_time_window_ms=None,
            )
            return float(result.prediction_novelty)

        # novelty_mode == "latest"
        if state.last_learned_t is not None:
            result = self._ptr.retrieve(
                context_vector=embedding,
                predictor_fn=predictor,
                future_horizon_ms=0,
                current_position=xyz,
                current_timestamp_ms=t,
                spatial_search_radius=self._config.spatial_radius,
                limit=self._config.retrieval_limit,
                alpha=1.0,
                search_time_window_ms=(state.last_learned_t, state.last_learned_t),
            )
            return float(result.prediction_novelty)

        # Cold cell state: search without a time window so pre-populated
        # memory is discovered, then compare only against the newest returned
        # candidate(s) and record their timestamp.
        result = self._ptr_uncalibrated.retrieve(
            context_vector=embedding,
            predictor_fn=predictor,
            future_horizon_ms=0,
            current_position=xyz,
            current_timestamp_ms=t,
            spatial_search_radius=self._config.spatial_radius,
            limit=self._config.retrieval_limit,
            alpha=1.0,
            return_prediction=True,
            search_time_window_ms=None,
        )
        if result.results:
            newest_t = max(ws.timestamp_ms for ws in result.results)
            state.last_learned_t = newest_t
            predicted = (
                result.predicted_vector if result.predicted_vector is not None else embedding
            )
            best_score = best_clamped_cosine(
                predicted, [ws.vector for ws in result.results if ws.timestamp_ms == newest_t]
            )
        else:
            best_score = 0.0

        calibrator = self._config.calibrator
        if calibrator is not None:
            novelty = float(calibrator.calibrated_novelty(best_score))
            calibrator.observe(best_score)
            return novelty
        return max(0.0, min(1.0, 1.0 - best_score))

    def _global_cooldown_active(self, t: int, frame_index: int) -> bool:
        if (
            self._config.cooldown_ms > 0
            and self._last_trigger_t is not None
            and 0 <= (t - self._last_trigger_t) < self._config.cooldown_ms
        ):
            return True
        return (
            self._config.cooldown_frames > 0
            and self._last_trigger_frame is not None
            and (frame_index - self._last_trigger_frame) < self._config.cooldown_frames
        )

    def _cell_cooldown_active(self, state: _CellState, t: int, frame_index: int) -> bool:
        if (
            self._config.cell_cooldown_ms > 0
            and state.last_trigger_t is not None
            and 0 <= (t - state.last_trigger_t) < self._config.cell_cooldown_ms
        ):
            return True
        return (
            self._config.cell_cooldown_frames > 0
            and state.last_trigger_frame is not None
            and (frame_index - state.last_trigger_frame) < self._config.cell_cooldown_frames
        )

    def _evaluate(
        self,
        xyz: Any,
        t: Any,
        embedding: Any,
        *,
        roi: ROI | None,
    ) -> _PreparedObservation:
        xyz_val = _validate_xyz(xyz)
        t_val = _validate_t(t)
        emb_val = _validate_embedding(embedding, self._expected_vector_size())
        self._ensure_client(len(emb_val))

        t0 = time.perf_counter()
        cell = _cell_for_xyz(xyz_val, self._config.cell_resolution)
        state = self._get_cell_state(cell)
        frame_index = self._frame_index
        novelty_score = self._compute_novelty(xyz_val, t_val, emb_val, state)

        triggered = False
        reason: GateReason

        if frame_index < self._config.warmup_frames:
            state.consecutive_novel = 0
            reason = "warmup"
        elif not state.armed:
            state.consecutive_novel = 0
            if novelty_score <= self._config.reset_threshold:
                state.armed = True
                reason = "below_threshold"
            else:
                reason = "hysteresis"
        elif novelty_score < self._config.trigger_threshold:
            state.consecutive_novel = 0
            reason = "below_threshold"
        elif self._global_cooldown_active(t_val, frame_index):
            state.consecutive_novel = 0
            reason = "cooldown"
        elif self._cell_cooldown_active(state, t_val, frame_index):
            state.consecutive_novel = 0
            reason = "cell_cooldown"
        else:
            next_consecutive = state.consecutive_novel + 1
            if next_consecutive < self._config.min_consecutive_frames:
                state.consecutive_novel = next_consecutive
                reason = "debounce"
            else:
                triggered = True
                reason = "triggered"

        decision_roi = roi
        if decision_roi is None and triggered and self._config.derive_roi:
            decision_roi = _derive_roi(cell, self._config.cell_resolution)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _PreparedObservation(
            xyz=xyz_val,
            t=t_val,
            embedding=emb_val,
            cell=cell,
            state=state,
            frame_index=frame_index,
            novelty_score=novelty_score,
            triggered=triggered,
            reason=reason,
            roi=decision_roi,
            latency_ms=latency_ms,
        )

    def _remember(
        self,
        xyz: tuple[float, float, float],
        t: int,
        embedding: list[float],
        state: _CellState,
        metadata: dict[str, Any] | None,
    ) -> None:
        ws = WorldState(
            x=xyz[0],
            y=xyz[1],
            z=xyz[2],
            timestamp_ms=t,
            vector=embedding,
            scene_id=self._config.scene_id,
            scale_level=self._config.scale_level,
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._client.insert(ws)
        if state.last_learned_t is None or t >= state.last_learned_t:
            state.last_learned_t = t

    def _record_raised_callback_error(self, prep: _PreparedObservation) -> None:
        self._stats.frames_seen += 1
        self._stats.callback_errors += 1
        self._stats.latencies_ms.append(prep.latency_ms)
        self._frame_index += 1

    def _finalize_suppressed(
        self,
        prep: _PreparedObservation,
        *,
        metadata: dict[str, Any] | None,
    ) -> GateDecision:
        if prep.reason == "warmup" or (
            prep.reason == "below_threshold" and self._config.remember_familiar
        ):
            self._remember(prep.xyz, prep.t, prep.embedding, prep.state, metadata)

        self._stats.frames_seen += 1
        self._stats.calls_saved += 1
        self._stats.latencies_ms.append(prep.latency_ms)
        if prep.reason == "warmup":
            self._stats.warmup_frames += 1
        elif prep.reason == "below_threshold":
            self._stats.suppressed_below_threshold += 1
        elif prep.reason == "hysteresis":
            self._stats.suppressed_by_hysteresis += 1
        elif prep.reason == "debounce":
            self._stats.suppressed_by_debounce += 1
        elif prep.reason == "cooldown":
            self._stats.suppressed_by_cooldown += 1
        elif prep.reason == "cell_cooldown":
            self._stats.suppressed_by_cell_cooldown += 1
        self._frame_index += 1

        return GateDecision(
            triggered=False,
            reason=prep.reason,
            novelty_score=prep.novelty_score,
            latency_ms=prep.latency_ms,
            xyz=prep.xyz,
            t=prep.t,
            frame_index=prep.frame_index,
            cell=prep.cell,
            roi=prep.roi,
        )

    def _finalize_triggered(
        self,
        prep: _PreparedObservation,
        *,
        callback_result: Any,
        callback_error: Exception | None,
        metadata: dict[str, Any] | None,
    ) -> GateDecision:
        prep.state.consecutive_novel = 0
        prep.state.last_trigger_t = prep.t
        prep.state.last_trigger_frame = prep.frame_index
        self._last_trigger_t = prep.t
        self._last_trigger_frame = prep.frame_index

        if self._config.remember_on_wakeup:
            self._remember(prep.xyz, prep.t, prep.embedding, prep.state, metadata)
        else:
            prep.state.armed = False

        self._stats.frames_seen += 1
        self._stats.vlm_calls += 1
        self._stats.latencies_ms.append(prep.latency_ms)
        self._frame_index += 1

        return GateDecision(
            triggered=True,
            reason="triggered",
            novelty_score=prep.novelty_score,
            latency_ms=prep.latency_ms,
            xyz=prep.xyz,
            t=prep.t,
            frame_index=prep.frame_index,
            cell=prep.cell,
            roi=prep.roi,
            callback_result=callback_result,
            callback_error=callback_error,
        )


__all__ = [
    "GateConfig",
    "GateDecision",
    "GateStats",
    "NoveltyVLMGate",
    "ROI",
]
