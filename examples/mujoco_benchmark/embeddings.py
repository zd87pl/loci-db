"""Visual/lidar feature extraction and real LOCI 4D spatial memory bridge."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from loci.local_client import LocalLociClient
from loci.retrieval.novelty import NoveltyCalibrator
from loci.retrieval.predict import PredictRetrieveResult
from loci.schema import WorldState
from loci.temporal.consolidation import ConsolidationPolicy

EMBEDDING_DIM = 96
ARENA_XYZ_BOUNDS: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
    (-4.0, 4.0),
    (-4.0, 4.0),
    (0.0, 2.0),
)

# Sub-block layout (sum == EMBEDDING_DIM == 96):
#   0..16  : saturation-weighted 16-bin Hue histogram
#   16..24 : 8-bin Saturation histogram
#   24..32 : 8-bin Value histogram
#   32..56 : 2x2 spatial grid RGB mean (12) + std (12)
#   56..80 : Sobel orientation histogram (8 angle bins x 3 vertical thirds)
#   80..96 : normalized 16-bin lidar range signature
_HUE_BINS = 16
_SAT_BINS = 8
_VAL_BINS = 8
_GRAD_BINS = 8
_GRAD_THIRDS = 3
_LIDAR_BINS = 16

# Block weights balance semantic color pop against spatial layout, geometry, and lidar.
_W_HUE = 1.25
_W_SAT = 0.50
_W_VAL = 0.35
_W_GRID_MEAN = 0.85
_W_GRID_STD = 1.90
_W_GRAD = 0.65
_W_LIDAR = 0.90

__all__ = [
    "ARENA_XYZ_BOUNDS",
    "EMBEDDING_DIM",
    "LociSpatialMemory",
    "ObservationRecord",
    "RecallResult",
    "denormalize_xyz",
    "extract_visual_embedding",
    "normalize_xyz",
    "persistence_predictor",
]


def _clamp01(value: float) -> float:
    return 0.0 if value <= 0.0 else (1.0 if value >= 1.0 else value)


def _validate_bounds(
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> None:
    if len(bounds) != 3:
        raise ValueError(f"bounds must contain 3 (min, max) pairs, got {len(bounds)}")
    for axis, pair in zip(("x", "y", "z"), bounds, strict=True):
        lo, hi = float(pair[0]), float(pair[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            raise ValueError(f"Invalid bounds for {axis}: ({lo}, {hi})")


def normalize_xyz(
    x: float,
    y: float,
    z: float,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = ARENA_XYZ_BOUNDS,
) -> tuple[float, float, float]:
    """Map world ``(x, y, z)`` coordinates into ``[0.0, 1.0]^3`` (clamped)."""
    _validate_bounds(bounds)
    (x0, x1), (y0, y1), (z0, z1) = bounds
    return (
        _clamp01((float(x) - x0) / (x1 - x0)),
        _clamp01((float(y) - y0) / (y1 - y0)),
        _clamp01((float(z) - z0) / (z1 - z0)),
    )


def denormalize_xyz(
    nx: float,
    ny: float,
    nz: float,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = ARENA_XYZ_BOUNDS,
) -> tuple[float, float, float]:
    """Map normalized ``[0.0, 1.0]^3`` coordinates back into world ``(x, y, z)``."""
    _validate_bounds(bounds)
    (x0, x1), (y0, y1), (z0, z1) = bounds
    return (
        x0 + float(nx) * (x1 - x0),
        y0 + float(ny) * (y1 - y0),
        z0 + float(nz) * (z1 - z0),
    )


def _to_float_rgb(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB(A) image array to finite float64 in ``[0.0, 1.0]``."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty HxWx3 RGB image, got shape {arr.shape}")
    img = arr[:, :, :3]
    if np.issubdtype(img.dtype, np.integer):
        out = img.astype(np.float64) / 255.0
    else:
        out = img.astype(np.float64, copy=True)
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
        if float(out.max()) > 1.0:
            out /= 255.0
    return np.clip(out, 0.0, 1.0)


def _rgb_to_hsv(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy RGB -> HSV conversion returning H, S, V in ``[0.0, 1.0]``."""
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nonzero = delta > 1e-8
    safe_delta = np.where(nonzero, delta, 1.0)

    mask_r = nonzero & (cmax == r)
    mask_g = nonzero & (cmax == g) & ~mask_r
    mask_b = nonzero & ~mask_r & ~mask_g

    h[mask_r] = np.mod((g[mask_r] - b[mask_r]) / safe_delta[mask_r], 6.0)
    h[mask_g] = (b[mask_g] - r[mask_g]) / safe_delta[mask_g] + 2.0
    h[mask_b] = (r[mask_b] - g[mask_b]) / safe_delta[mask_b] + 4.0
    h /= 6.0

    s = np.where(cmax > 1e-8, delta / np.maximum(cmax, 1e-8), 0.0)
    v = cmax
    return h, s, v


def _hsv_block(img: np.ndarray) -> np.ndarray:
    """32-d block: saturation-weighted Hue (16) + Sat (8) + Val (8)."""
    h, s, v = _rgb_to_hsv(img)
    n_pixels = float(img.shape[0] * img.shape[1])

    hue_idx = np.clip((h * _HUE_BINS).astype(np.int64), 0, _HUE_BINS - 1).ravel()
    # Cube saturation so vivid semantic objects (s~0.75-0.95) dramatically
    # outweigh mildly tinted floors/walls (s~0.1-0.2) while v suppresses shadows.
    hue_weights = ((s**3.0) * (0.20 + 0.80 * v)).ravel()
    hue_hist = np.bincount(hue_idx, weights=hue_weights, minlength=_HUE_BINS).astype(np.float64)
    # Soft denominator floor keeps neutral rooms quiet while letting even a small
    # colored object (~2% of FOV) produce a strong hue spike.
    hue_denom = float(hue_hist.sum()) + 0.010 * n_pixels
    hue_feat = np.sqrt(hue_hist / hue_denom)

    sat_idx = np.clip((s * _SAT_BINS).astype(np.int64), 0, _SAT_BINS - 1).ravel()
    sat_hist = np.bincount(sat_idx, minlength=_SAT_BINS).astype(np.float64) / n_pixels
    sat_feat = np.sqrt(sat_hist)

    val_idx = np.clip((v * _VAL_BINS).astype(np.int64), 0, _VAL_BINS - 1).ravel()
    val_hist = np.bincount(val_idx, minlength=_VAL_BINS).astype(np.float64) / n_pixels
    val_feat = np.sqrt(val_hist)

    return np.concatenate([_W_HUE * hue_feat, _W_SAT * sat_feat, _W_VAL * val_feat])


def _spatial_grid_block(img: np.ndarray) -> np.ndarray:
    """24-d block: 2x2 spatial grid RGB mean (12) + std (12)."""
    height, width, _ = img.shape
    mid_h = max(1, height // 2)
    mid_w = max(1, width // 2)
    row_slices = (slice(0, mid_h), slice(height - mid_h, height))
    col_slices = (slice(0, mid_w), slice(width - mid_w, width))

    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    for r_sl in row_slices:
        for c_sl in col_slices:
            patch = img[r_sl, c_sl, :]
            means.append(patch.mean(axis=(0, 1)))
            stds.append(patch.std(axis=(0, 1)))

    mean_vec = np.concatenate(means) / math.sqrt(12.0)
    std_vec = np.concatenate(stds) / math.sqrt(3.0)
    return np.concatenate([_W_GRID_MEAN * mean_vec, _W_GRID_STD * std_vec])


def _sobel_orientation_block(img: np.ndarray) -> np.ndarray:
    """24-d block: Sobel gradient orientation histogram (8 bins x 3 thirds)."""
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    padded = np.pad(gray, pad_width=1, mode="edge")

    gx = (
        -padded[:-2, :-2]
        + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2]
        + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2]
        + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2]
        - 2.0 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
        + padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + padded[2:, 2:]
    )

    mag = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), 2.0 * np.pi)
    bin_idx = np.clip((angle * (_GRAD_BINS / (2.0 * np.pi))).astype(np.int64), 0, _GRAD_BINS - 1)

    mag_thirds = np.array_split(mag, _GRAD_THIRDS, axis=1)
    bin_thirds = np.array_split(bin_idx, _GRAD_THIRDS, axis=1)

    feats: list[np.ndarray] = []
    for m_part, b_part in zip(mag_thirds, bin_thirds, strict=True):
        if m_part.size == 0:
            feats.append(np.zeros(_GRAD_BINS, dtype=np.float64))
            continue
        hist = np.bincount(b_part.ravel(), weights=m_part.ravel(), minlength=_GRAD_BINS).astype(
            np.float64
        )
        # Soft denominator keeps flat uniform thirds quiet while normalizing strong edges.
        denom = float(hist.sum()) + 0.05 * float(m_part.size)
        feats.append(np.sqrt(hist / denom))

    return (_W_GRAD / math.sqrt(_GRAD_THIRDS)) * np.concatenate(feats)


def _lidar_block(ray_ranges: np.ndarray | None, max_range: float) -> np.ndarray:
    """16-d block: normalized lidar range signature resampled to 16 bins."""
    if ray_ranges is None:
        return np.zeros(_LIDAR_BINS, dtype=np.float64)
    arr = np.asarray(ray_ranges, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.zeros(_LIDAR_BINS, dtype=np.float64)

    safe_max = max(float(max_range), 1e-6)
    arr = np.nan_to_num(arr, nan=safe_max, posinf=safe_max, neginf=0.0)
    arr = np.clip(arr, 0.0, safe_max) / safe_max

    if arr.size == 1:
        resampled = np.full(_LIDAR_BINS, arr[0], dtype=np.float64)
    elif arr.size != _LIDAR_BINS:
        src = np.linspace(0.0, 1.0, arr.size)
        dst = np.linspace(0.0, 1.0, _LIDAR_BINS)
        resampled = np.interp(dst, src, arr)
    else:
        resampled = arr

    return _W_LIDAR * (resampled / math.sqrt(_LIDAR_BINS))


def _unit_fallback(size: int) -> np.ndarray:
    vec = np.zeros(size, dtype=np.float64)
    vec[0] = 1.0
    return vec


def extract_visual_embedding(
    rgb: np.ndarray,
    ray_ranges: np.ndarray | None = None,
    *,
    max_range: float = 6.5,
) -> np.ndarray:
    """Extract a deterministic L2-normalized 96-d float64 RGB + lidar embedding.

    Layout:
        - 32 dims: saturation-weighted 16-bin Hue + 8-bin Sat + 8-bin Val histograms
        - 24 dims: 2x2 spatial grid RGB mean (12) + std (12)
        - 24 dims: Sobel gradient orientation histogram (8 angle bins x 3 vertical thirds)
        - 16 dims: normalized lidar range signature (zeros when ``ray_ranges`` is None)
    """
    img = _to_float_rgb(rgb)
    raw = np.concatenate(
        [
            _hsv_block(img),
            _spatial_grid_block(img),
            _sobel_orientation_block(img),
            _lidar_block(ray_ranges, max_range),
        ]
    ).astype(np.float64, copy=False)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(raw))
    if not math.isfinite(norm) or norm <= 1e-12:
        return _unit_fallback(EMBEDDING_DIM)
    return raw / norm


def persistence_predictor(context_vector: list[float]) -> list[float]:
    """Deterministic identity-persistence world-model predictor.

    Returns a new finite L2-normalized copy satisfying
    :class:`~loci.retrieval.predict.PredictThenRetrieve` validation.
    """
    arr = np.asarray(context_vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("context_vector must be a non-empty 1D sequence of floats")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("context_vector contains non-finite values (NaN/inf)")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return _unit_fallback(int(arr.size)).tolist()
    return (arr / norm).tolist()


def _clamped_cosine_np(a: np.ndarray, b: list[float] | np.ndarray) -> float:
    vb = np.asarray(b, dtype=np.float64)
    if a.shape != vb.shape or a.size == 0:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(vb))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    sim = float(np.dot(a, vb) / (na * nb))
    if not math.isfinite(sim):
        return 0.0
    return _clamp01(sim)


@dataclass
class ObservationRecord:
    """Single robot observation evaluated against and stored in LOCI memory."""

    state_id: str | None
    novelty: float
    raw_cosine_novelty: float
    pose: tuple[float, float, float, float]
    timestamp_ms: int
    vector: np.ndarray
    matches: list[WorldState]
    retrieval_latency_ms: float
    hilbert_ids_in_filter: int
    total_candidates: int
    shards_searched: int
    novelty_samples: int


@dataclass
class RecallResult:
    """Result of querying LOCI 4D memory for where an object was last seen."""

    object_label: str
    pose_xyz: tuple[float, float, float]
    normalized_xyz: tuple[float, float, float]
    timestamp_ms: int
    room: str
    state_id: str
    confidence: float
    elapsed_ms: float
    total_candidates: int
    hilbert_ids_in_filter: int
    metadata: dict[str, Any]


class LociSpatialMemory:
    """Thin bridge wrapping the real :class:`~loci.local_client.LocalLociClient`."""

    def __init__(
        self,
        *,
        vector_size: int = EMBEDDING_DIM,
        epoch_size_ms: int = 10_000,
        spatial_resolution: int = 4,
        resolutions: list[int] | None = None,
        use_calibrator: bool = False,
        calibrator_window: int = 120,
        calibrator_min_samples: int = 8,
        bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
            ARENA_XYZ_BOUNDS
        ),
        consolidation_policy: ConsolidationPolicy | None = None,
        decay_lambda: float = 0.0,
    ) -> None:
        _validate_bounds(bounds)
        self._vector_size = vector_size
        self._epoch_size_ms = epoch_size_ms
        self._spatial_resolution = spatial_resolution
        self._resolutions = list(resolutions) if resolutions is not None else None
        self._use_calibrator = use_calibrator
        self._calibrator_window = calibrator_window
        self._calibrator_min_samples = calibrator_min_samples
        self._bounds = bounds
        self._consolidation_policy = consolidation_policy
        # Default decay_lambda=0.0 avoids wall-clock coupling inside
        # LocalLociClient.query_scored for reproducible simulation runs.
        self._decay_lambda = decay_lambda

        self._client: LocalLociClient
        self._calibrator: NoveltyCalibrator | None
        self._total_queries = 0
        self._latencies_ms: list[float] = []
        self._hilbert_ids: list[int] = []
        self._candidates: list[int] = []
        self._stored_states = 0
        self.reset()

    @property
    def client(self) -> LocalLociClient:
        """Underlying real :class:`~loci.local_client.LocalLociClient`."""
        return self._client

    @property
    def calibrator(self) -> NoveltyCalibrator | None:
        """Underlying :class:`~loci.retrieval.novelty.NoveltyCalibrator`, if enabled."""
        return self._calibrator

    def reset(self) -> None:
        """Clear client storage, calibrator history, and running statistics."""
        self._client = LocalLociClient(
            epoch_size_ms=self._epoch_size_ms,
            spatial_resolution=self._spatial_resolution,
            vector_size=self._vector_size,
            decay_lambda=self._decay_lambda,
            resolutions=self._resolutions,
            consolidation_policy=self._consolidation_policy,
        )
        self._calibrator = (
            NoveltyCalibrator(
                window_size=self._calibrator_window,
                min_samples=self._calibrator_min_samples,
            )
            if self._use_calibrator
            else None
        )
        self._total_queries = 0
        self._latencies_ms = []
        self._hilbert_ids = []
        self._candidates = []
        self._stored_states = 0

    def observe_and_store(
        self,
        pose: tuple[float, float, float, float],
        rgb: np.ndarray,
        ray_ranges: np.ndarray | None,
        timestamp_ms: int,
        *,
        scene_id: str = "robot",
        scale_level: str = "frame",
        metadata: dict[str, Any] | None = None,
        query_novelty: bool = True,
        search_time_window_ms: tuple[int, int] | None = None,
        spatial_radius: float = 0.16,
        limit: int = 8,
        store: bool = True,
    ) -> ObservationRecord:
        """Embed an observation, score novelty via ``predict_and_retrieve``, and store it."""
        px, py, pz, yaw = float(pose[0]), float(pose[1]), float(pose[2]), float(pose[3])
        nx, ny, nz = normalize_xyz(px, py, pz, self._bounds)
        ts_ms = int(timestamp_ms)
        vec = extract_visual_embedding(rgb, ray_ranges)
        vec_list = vec.tolist()

        if query_novelty:
            ptr = self._client.predict_and_retrieve(
                context_vector=vec_list,
                predictor_fn=persistence_predictor,
                current_position=(nx, ny, nz),
                current_timestamp_ms=ts_ms,
                spatial_search_radius=spatial_radius,
                limit=limit,
                calibrator=self._calibrator,
                search_time_window_ms=search_time_window_ms,
            )
            if not isinstance(ptr, PredictRetrieveResult):
                raise TypeError(f"Expected PredictRetrieveResult, got {type(ptr).__name__}")
            stats = self._client.last_query_stats
            hilbert_ids = stats.hilbert_ids_in_filter if stats is not None else 0
            total_candidates = stats.total_candidates if stats is not None else 0
            shards_searched = stats.shards_searched if stats is not None else 0

            matches = ptr.results
            if matches:
                best_cos = max(_clamped_cosine_np(vec, m.vector) for m in matches)
                raw_cosine_novelty = _clamp01(1.0 - best_cos)
            else:
                raw_cosine_novelty = 1.0

            novelty = float(ptr.prediction_novelty)
            retrieval_latency_ms = float(ptr.retrieval_latency_ms)
            novelty_samples = int(ptr.novelty_samples)

            self._total_queries += 1
            self._latencies_ms.append(retrieval_latency_ms)
            self._hilbert_ids.append(hilbert_ids)
            self._candidates.append(total_candidates)
        else:
            matches = []
            novelty = 1.0
            raw_cosine_novelty = 1.0
            retrieval_latency_ms = 0.0
            hilbert_ids = 0
            total_candidates = 0
            shards_searched = 0
            novelty_samples = len(self._calibrator) if self._calibrator is not None else 0

        state_id: str | None = None
        if store:
            meta_copy = dict(metadata) if metadata is not None else {}
            state = WorldState(
                x=nx,
                y=ny,
                z=nz,
                timestamp_ms=ts_ms,
                vector=vec_list,
                scene_id=scene_id,
                scale_level=scale_level,
                confidence=1.0,
                metadata=meta_copy,
            )
            state_id = self._client.insert(state)
            self._stored_states += 1

        return ObservationRecord(
            state_id=state_id,
            novelty=novelty,
            raw_cosine_novelty=raw_cosine_novelty,
            pose=(px, py, pz, yaw),
            timestamp_ms=ts_ms,
            vector=vec,
            matches=matches,
            retrieval_latency_ms=retrieval_latency_ms,
            hilbert_ids_in_filter=hilbert_ids,
            total_candidates=total_candidates,
            shards_searched=shards_searched,
            novelty_samples=novelty_samples,
        )

    def recall_object(
        self,
        object_label: str,
        *,
        before_ms: int | None = None,
        room_hint: str | None = None,
        query_vector: list[float] | np.ndarray | None = None,
        limit: int = 10,
    ) -> RecallResult | None:
        """Query LOCI memory via ``query_scored`` for the latest sighting of ``object_label``.

        Because ``MemoryStore`` only filters top-level payload fields and cannot
        match inside ``metadata["visible_objects"]`` lists directly, this
        retrieves candidates through ``client.query_scored`` with an overfetch
        budget covering the store, filters metadata in Python, and returns the
        most recent matching observation along with the real ``QueryStats``.
        """
        if before_ms is not None and int(before_ms) < 0:
            return None

        if query_vector is None:
            q_vec = _unit_fallback(self._vector_size).tolist()
        else:
            q_vec = persistence_predictor(np.asarray(query_vector, dtype=np.float64).tolist())

        time_window = (0, int(before_ms)) if before_ms is not None else None
        arena_bounds = {
            "x_min": 0.0,
            "x_max": 1.0,
            "y_min": 0.0,
            "y_max": 1.0,
            "z_min": 0.0,
            "z_max": 1.0,
        }
        fetch_limit = max(int(limit), self._client.store.total_points, 1)

        scored_hits = self._client.query_scored(
            vector=q_vec,
            spatial_bounds=arena_bounds,
            time_window_ms=time_window,
            limit=fetch_limit,
        )
        stats = self._client.last_query_stats
        elapsed_ms = float(stats.elapsed_ms) if stats is not None else 0.0
        total_candidates = int(stats.total_candidates) if stats is not None else 0
        hilbert_ids = int(stats.hilbert_ids_in_filter) if stats is not None else 0

        self._total_queries += 1
        self._latencies_ms.append(elapsed_ms)
        self._hilbert_ids.append(hilbert_ids)
        self._candidates.append(total_candidates)

        matching: list[tuple[int, float, WorldState]] = []
        for hit in scored_hits:
            meta = hit.state.metadata or {}
            visible = meta.get("visible_objects")
            label_match = (
                isinstance(visible, (list, tuple, set)) and object_label in visible
            ) or meta.get("object_label") == object_label
            if not label_match:
                continue
            if room_hint is not None and meta.get("room") != room_hint:
                continue
            matching.append((hit.state.timestamp_ms, float(hit.score), hit.state))

        if not matching:
            return None

        # Return the latest sighting (breaking timestamp ties by retrieval score).
        matching.sort(key=lambda item: (item[0], item[1]), reverse=True)
        _, _, best_state = matching[0]
        norm_xyz = (best_state.x, best_state.y, best_state.z)
        world_xyz = denormalize_xyz(*norm_xyz, bounds=self._bounds)
        meta_out = dict(best_state.metadata or {})

        return RecallResult(
            object_label=object_label,
            pose_xyz=world_xyz,
            normalized_xyz=norm_xyz,
            timestamp_ms=int(best_state.timestamp_ms),
            room=str(meta_out.get("room", "")),
            state_id=best_state.id,
            confidence=float(best_state.confidence),
            elapsed_ms=elapsed_ms,
            total_candidates=total_candidates,
            hilbert_ids_in_filter=hilbert_ids,
            metadata=meta_out,
        )

    def get_trajectory(
        self,
        state_id: str,
        steps_back: int = 5,
        steps_forward: int = 5,
    ) -> list[WorldState]:
        """Delegate causal trajectory reconstruction to ``LocalLociClient.get_trajectory``."""
        return self._client.get_trajectory(
            state_id,
            steps_back=steps_back,
            steps_forward=steps_forward,
        )

    def summary_stats(self) -> dict[str, float | int]:
        """Aggregate query latency, candidate counts, Hilbert stats, and stored states."""
        n = self._total_queries
        return {
            "total_queries": n,
            "mean_retrieval_ms": float(sum(self._latencies_ms) / n) if n else 0.0,
            "mean_hilbert_ids": float(sum(self._hilbert_ids) / n) if n else 0.0,
            "mean_candidates": float(sum(self._candidates) / n) if n else 0.0,
            "stored_states": self._stored_states,
        }
