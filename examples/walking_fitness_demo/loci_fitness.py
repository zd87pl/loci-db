"""Real LOCI predict-then-retrieve novelty tracker for quadruped exploration.

Uses :class:`loci.LocalLociClient`, :class:`loci.PredictThenRetrieve`,
:class:`loci.WorldState`, and :class:`loci.QueryStats` directly (zero mocks).
Each RL episode gets a fresh episodic ``LocalLociClient`` while lifetime
retrieval counts, stored ``WorldState`` totals, and latency statistics are
accumulated across all episodes.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from loci import LocalLociClient, PredictThenRetrieve, QueryStats, WorldState

from .robot_scene import normalize_pos, room_id_at

# Embedding layout indices shared with env.py (32-D unit-normalized vector):
#   [0:16]  world-frame ray rangefinders (heading-invariant)
#   [16:18] symmetric arena coordinates (nx_sym, ny_sym) in [-1, 1]
#   [18:22] coarse room landmark proximity features (4 rooms)
#   [22:26] scaled velocity & heading (vx, vy, sin_yaw, cos_yaw)
#   [26:32] spatial Fourier features on normalized (nx, ny) in [0, 1]
_POS_X_IDX = 16
_POS_Y_IDX = 17
_VEL_X_IDX = 22
_VEL_Y_IDX = 23
_VEL_HEAD_SCALE = 0.10
_POS_SCALE = 0.35
_FOURIER_FREQ_HI = 10.0 * math.pi
_PRED_GAIN = 0.80
_MAX_PRED_DELTA_NORM = 0.04
_ARENA_SPAN_M = 8.4
_MAX_STORED_LATENCIES = 50_000
_BASE_TIMESTAMP_OFFSET = 1_000_000


@dataclass
class Breadcrumb:
    """A 3D memory marker visualizing LOCI novelty decay in the arena."""

    x: float
    y: float
    z: float
    initial_novelty: float
    current_novelty: float
    visits: int
    step_idx: int


def novelty_to_rgba(novelty: float) -> tuple[float, float, float, float]:
    """Map novelty in ``[0, 1]`` from dim slate gray to glowing electric cyan."""
    t = max(0.0, min(1.0, float(novelty)))
    s = t * t * (3.0 - 2.0 * t)
    low = (0.30, 0.36, 0.44, 0.40)
    high = (0.05, 0.96, 1.0, 0.92)
    return (
        low[0] + (high[0] - low[0]) * s,
        low[1] + (high[1] - low[1]) * s,
        low[2] + (high[2] - low[2]) * s,
        low[3] + (high[3] - low[3]) * s,
    )


@dataclass
class LociNoveltyConfig:
    """Hyperparameters for episodic LOCI predict-then-retrieve novelty scoring."""

    vector_size: int = 32
    epoch_size_ms: int = 5000
    spatial_resolution: int = 4
    spatial_search_radius: float = 0.085
    limit: int = 8
    alpha: float = 0.8
    beta: float = 0.40
    future_horizon_ms: int = 500
    revisit_merge_dist_m: float = 0.48
    decay_lambda: float = 0.0


@dataclass
class NoveltyStep:
    """Per-step LOCI retrieval novelty signal and memory telemetry."""

    novelty: float
    weighted_bonus: float
    retrieval_latency_ms: float
    query_candidates: int
    stored_states_episode: int
    total_stored_states: int
    breadcrumb_count: int


def _linear_forward_predictor(
    context_vector: list[float],
    future_horizon_ms: int,
    vector_size: int,
) -> list[float]:
    """Deterministically extrapolate position & Fourier features forward.

    Uses zero randomness and always returns a finite list of length
    ``vector_size`` suitable for :class:`loci.PredictThenRetrieve`.
    """
    vec = np.asarray(context_vector, dtype=np.float64)
    if vec.shape[0] != vector_size:
        raise ValueError(f"Expected vector of length {vector_size}, got {vec.shape[0]}")

    out = vec.copy()
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    if vector_size >= 32:
        horizon_s = max(0.0, float(future_horizon_ms)) / 1000.0
        vx = max(-1.0, min(1.0, float(out[_VEL_X_IDX]) / _VEL_HEAD_SCALE))
        vy = max(-1.0, min(1.0, float(out[_VEL_Y_IDX]) / _VEL_HEAD_SCALE))
        dx_norm = max(
            -_MAX_PRED_DELTA_NORM,
            min(_MAX_PRED_DELTA_NORM, _PRED_GAIN * vx * horizon_s / _ARENA_SPAN_M),
        )
        dy_norm = max(
            -_MAX_PRED_DELTA_NORM,
            min(_MAX_PRED_DELTA_NORM, _PRED_GAIN * vy * horizon_s / _ARENA_SPAN_M),
        )

        # Extrapolate scaled arena coordinates in [-1, 1] and rotate Fourier pairs.
        out[_POS_X_IDX] += _POS_SCALE * 2.0 * dx_norm
        out[_POS_Y_IDX] += _POS_SCALE * 2.0 * dy_norm

        sx, cx = float(out[26]), float(out[27])
        sy, cy = float(out[28]), float(out[29])
        cdx = math.cos(_FOURIER_FREQ_HI * dx_norm)
        sdx = math.sin(_FOURIER_FREQ_HI * dx_norm)
        cdy = math.cos(_FOURIER_FREQ_HI * dy_norm)
        sdy = math.sin(_FOURIER_FREQ_HI * dy_norm)
        out[26] = sx * cdx + cx * sdx
        out[27] = cx * cdx - sx * sdx
        out[28] = sy * cdy + cy * sdy
        out[29] = cy * cdy - sy * sdy

    norm = float(np.linalg.norm(out))
    if norm > 1e-12 and math.isfinite(norm):
        out /= norm
    return [float(x) if math.isfinite(x) else 0.0 for x in out]


class LociNoveltyTracker:
    """Episodic LOCI memory tracker producing spatial-prediction novelty bonuses.

    On each :meth:`reset_episode`, a fresh :class:`loci.LocalLociClient` is
    created so novelty measures within-episode exploration while cumulative
    metrics track total queries, stored states, candidates, and latencies
    across the full training run.
    """

    def __init__(self, config: LociNoveltyConfig | None = None) -> None:
        self.config = config if config is not None else LociNoveltyConfig()
        self._episode_idx = 0
        self._step_idx = 0
        self._episode_stored_states = 0
        self._episode_novelty_sum = 0.0
        self._episode_novelty_count = 0
        self._episode_recorded = True

        # Lifetime metrics across episodes.
        self._total_queries = 0
        self._total_stored_states = 0
        self._total_candidates = 0
        self._peak_client_states = 0
        self._novelty_sum = 0.0
        self._novelty_count = 0
        self._latency_sum_ms = 0.0
        self._latency_max_ms = 0.0
        self._latency_count = 0
        self._latencies_sample: list[float] = []
        self._reservoir_rng = random.Random(0)
        self._episode_stored_states_history: list[int] = []
        self._per_episode_mean_novelty: list[float] = []

        self.breadcrumbs: list[Breadcrumb] = []
        self._client = self._new_client()
        self._ptr = PredictThenRetrieve(self._client)

    def _new_client(self) -> LocalLociClient:
        return LocalLociClient(
            epoch_size_ms=self.config.epoch_size_ms,
            spatial_resolution=self.config.spatial_resolution,
            vector_size=self.config.vector_size,
            decay_lambda=self.config.decay_lambda,
            distance="cosine",
        )

    @property
    def client(self) -> LocalLociClient:
        """Active episodic :class:`loci.LocalLociClient`."""
        return self._client

    @property
    def total_queries(self) -> int:
        """Cumulative count of LOCI predict-then-retrieve queries."""
        return self._total_queries

    @property
    def total_stored_states(self) -> int:
        """Cumulative count of inserted :class:`loci.WorldState` records."""
        return self._total_stored_states

    @property
    def episode_stored_states(self) -> int:
        """Number of :class:`loci.WorldState` records stored in the active episode."""
        return self._episode_stored_states

    @property
    def latencies_ms(self) -> list[float]:
        """Exact (or reservoir-sampled if >50k) per-query latencies in milliseconds."""
        return list(self._latencies_sample)

    def _flush_episode_history(self) -> None:
        if self._episode_recorded or self._episode_stored_states == 0:
            return
        self._episode_stored_states_history.append(self._episode_stored_states)
        mean_nov = (
            self._episode_novelty_sum / self._episode_novelty_count
            if self._episode_novelty_count > 0
            else 0.0
        )
        self._per_episode_mean_novelty.append(mean_nov)
        self._episode_recorded = True

    def reset_episode(self, episode_idx: int) -> None:
        """Start a fresh episodic LOCI store while keeping cumulative telemetry."""
        self._flush_episode_history()
        self._episode_idx = int(episode_idx)
        self._step_idx = 0
        self._episode_stored_states = 0
        self._episode_novelty_sum = 0.0
        self._episode_novelty_count = 0
        self._episode_recorded = False
        self.breadcrumbs = []
        self._client = self._new_client()
        self._ptr = PredictThenRetrieve(self._client)

    def _record_latency(self, latency_ms: float) -> None:
        self._latency_count += 1
        self._latency_sum_ms += latency_ms
        if latency_ms > self._latency_max_ms:
            self._latency_max_ms = latency_ms
        if len(self._latencies_sample) < _MAX_STORED_LATENCIES:
            self._latencies_sample.append(latency_ms)
        else:
            j = self._reservoir_rng.randrange(self._latency_count)
            if j < _MAX_STORED_LATENCIES:
                self._latencies_sample[j] = latency_ms

    def _update_breadcrumbs(self, wx: float, wy: float, wz: float, novelty: float) -> None:
        merge_dist = self.config.revisit_merge_dist_m
        best_idx = -1
        best_dist = merge_dist
        for idx, bc in enumerate(self.breadcrumbs):
            dist = math.hypot(wx - bc.x, wy - bc.y)
            if dist <= best_dist:
                best_dist = dist
                best_idx = idx

        if best_idx >= 0:
            bc = self.breadcrumbs[best_idx]
            faded = 0.25 * bc.current_novelty + 0.75 * novelty
            bc.current_novelty = min(bc.current_novelty, faded)
            bc.visits += 1
        else:
            self.breadcrumbs.append(
                Breadcrumb(
                    x=float(wx),
                    y=float(wy),
                    z=float(wz),
                    initial_novelty=novelty,
                    current_novelty=novelty,
                    visits=1,
                    step_idx=self._step_idx,
                )
            )

    def observe(
        self,
        embedding: Sequence[float] | np.ndarray,
        wx: float,
        wy: float,
        wz: float,
        sim_time_ms: int,
    ) -> NoveltyStep:
        """Query LOCI for prediction novelty, insert the current state, update breadcrumbs."""
        vec_arr = np.asarray(embedding, dtype=np.float64)
        if vec_arr.ndim != 1 or vec_arr.shape[0] != self.config.vector_size:
            raise ValueError(
                f"Expected 1-D embedding of size {self.config.vector_size}, got {vec_arr.shape}"
            )
        if not np.all(np.isfinite(vec_arr)):
            vec_arr = np.nan_to_num(vec_arr, nan=0.0, posinf=0.0, neginf=0.0)
        vec_list = [float(v) for v in vec_arr]

        nx, ny, nz = normalize_pos(wx, wy, wz)
        timestamp_ms = max(0, self._episode_idx * _BASE_TIMESTAMP_OFFSET + int(sim_time_ms))
        horizon_ms = self.config.future_horizon_ms
        vec_size = self.config.vector_size

        result = self._ptr.retrieve(
            context_vector=vec_list,
            predictor_fn=lambda ctx: _linear_forward_predictor(ctx, horizon_ms, vec_size),
            future_horizon_ms=horizon_ms,
            current_position=(nx, ny, nz),
            current_timestamp_ms=timestamp_ms,
            spatial_search_radius=self.config.spatial_search_radius,
            limit=self.config.limit,
            alpha=self.config.alpha,
            return_prediction=False,
        )

        stats: QueryStats | None = self._client.last_query_stats
        candidates = int(stats.total_candidates) if stats is not None else 0
        latency_ms = float(
            stats.elapsed_ms
            if stats is not None and stats.elapsed_ms > 0.0
            else result.retrieval_latency_ms
        )
        novelty = max(0.0, min(1.0, float(result.prediction_novelty)))
        weighted_bonus = float(self.config.beta * novelty)

        self._client.insert(
            WorldState(
                x=nx,
                y=ny,
                z=nz,
                timestamp_ms=timestamp_ms,
                vector=vec_list,
                scene_id=f"ep_{self._episode_idx}",
                scale_level="patch",
                confidence=1.0,
                metadata={"room": room_id_at(wx, wy), "step": self._step_idx},
            )
        )

        self._total_queries += 1
        self._total_stored_states += 1
        self._total_candidates += candidates
        self._episode_stored_states += 1
        self._episode_recorded = False
        if self._episode_stored_states > self._peak_client_states:
            self._peak_client_states = self._episode_stored_states
        self._novelty_sum += novelty
        self._novelty_count += 1
        self._episode_novelty_sum += novelty
        self._episode_novelty_count += 1
        self._record_latency(latency_ms)

        self._update_breadcrumbs(wx, wy, wz, novelty)
        self._step_idx += 1

        return NoveltyStep(
            novelty=novelty,
            weighted_bonus=weighted_bonus,
            retrieval_latency_ms=latency_ms,
            query_candidates=candidates,
            stored_states_episode=self._episode_stored_states,
            total_stored_states=self._total_stored_states,
            breadcrumb_count=len(self.breadcrumbs),
        )

    def summary(self) -> dict[str, Any]:
        """Return cumulative JSON-serializable telemetry across all observed episodes."""
        ep_states = list(self._episode_stored_states_history)
        ep_novelty = list(self._per_episode_mean_novelty)
        if not self._episode_recorded and self._episode_stored_states > 0:
            ep_states.append(self._episode_stored_states)
            ep_novelty.append(
                self._episode_novelty_sum / self._episode_novelty_count
                if self._episode_novelty_count > 0
                else 0.0
            )

        if self._latencies_sample:
            arr = np.asarray(self._latencies_sample, dtype=np.float64)
            p50_ms = float(np.percentile(arr, 50))
            p95_ms = float(np.percentile(arr, 95))
        else:
            p50_ms = 0.0
            p95_ms = 0.0

        mean_latency_ms = (
            self._latency_sum_ms / self._latency_count if self._latency_count > 0 else 0.0
        )
        mean_novelty = self._novelty_sum / self._novelty_count if self._novelty_count > 0 else 0.0
        mean_ep_states = float(sum(ep_states) / len(ep_states)) if ep_states else 0.0

        return {
            "total_queries": self._total_queries,
            "total_stored_states": self._total_stored_states,
            "total_candidates": self._total_candidates,
            "mean_episode_states": mean_ep_states,
            "peak_client_states": self._peak_client_states,
            "mean_novelty": mean_novelty,
            "mean_latency_ms": mean_latency_ms,
            "p50_latency_ms": p50_ms,
            "p95_latency_ms": p95_ms,
            "max_latency_ms": self._latency_max_ms,
            "episode_count": len(ep_states),
            "episode_stored_states_history": ep_states,
            "per_episode_mean_novelty": ep_novelty,
        }
