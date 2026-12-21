"""Pure-Python LOCI glue for ROS 2 pose + camera observations.

This module never imports ``rclpy``. Convert odometry / images into
:class:`~loci.schema.WorldState` values, store them in
:class:`~loci.local_client.LocalLociClient`, and run recall / novelty.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from loci.encoders.base import VisualEncoder, as_embedding_list
from loci.local_client import LocalLociClient
from loci.retrieval.predict import PredictRetrieveResult
from loci.schema import ScoredWorldState, WorldState

try:
    from .descriptor import OfflineDescriptorEncoder, make_encoder
except ImportError:  # script / ament py_modules layout
    from descriptor import OfflineDescriptorEncoder, make_encoder

XYZ = tuple[float, float, float]
MapExtent = tuple[float, float]
DEFAULT_SCENE_ID = "ros2"
DEFAULT_SPATIAL_RADIUS = 0.16

# Room-scale defaults matching examples/ros2_novelty_node.py.
DEFAULT_MAP_EXTENTS: tuple[MapExtent, MapExtent, MapExtent] = (
    (-10.0, 10.0),
    (-10.0, 10.0),
    (0.0, 3.0),
)

_RGB_ENCODINGS = {
    "rgb8": ("rgb", 3),
    "bgr8": ("bgr", 3),
    "rgba8": ("rgba", 4),
    "bgra8": ("bgra", 4),
    "mono8": ("mono", 1),
    "8uc1": ("mono", 1),
    "8uc3": ("rgb", 3),
}


@dataclass(frozen=True)
class MapExtents:
    """Axis-aligned map bounds in metres used to normalise pose into ``[0, 1]``."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def as_tuple(self) -> tuple[MapExtent, MapExtent, MapExtent]:
        return (
            (self.x_min, self.x_max),
            (self.y_min, self.y_max),
            (self.z_min, self.z_max),
        )

    @classmethod
    def from_sequence(
        cls,
        extents: MapExtents | Sequence[Sequence[float]] | None = None,
    ) -> MapExtents:
        if extents is None:
            extents = DEFAULT_MAP_EXTENTS
        if isinstance(extents, MapExtents):
            parsed = extents
        else:
            if len(extents) != 3:
                raise ValueError(f"map extents must contain 3 (min, max) pairs, got {len(extents)}")
            parsed = cls(
                x_min=float(extents[0][0]),
                x_max=float(extents[0][1]),
                y_min=float(extents[1][0]),
                y_max=float(extents[1][1]),
                z_min=float(extents[2][0]),
                z_max=float(extents[2][1]),
            )
        parsed.validate()
        return parsed

    def validate(self) -> None:
        for axis, lo, hi in (
            ("x", self.x_min, self.x_max),
            ("y", self.y_min, self.y_max),
            ("z", self.z_min, self.z_max),
        ):
            if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
                raise ValueError(f"invalid map extents for {axis}: ({lo}, {hi})")


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def normalize_xyz(
    x: float,
    y: float,
    z: float,
    extents: MapExtents | Sequence[Sequence[float]] | None = None,
) -> XYZ:
    """Map metre coordinates into ``[0, 1]^3`` against *extents* (clamped)."""
    bounds = MapExtents.from_sequence(extents)
    return (
        _clamp01((float(x) - bounds.x_min) / (bounds.x_max - bounds.x_min)),
        _clamp01((float(y) - bounds.y_min) / (bounds.y_max - bounds.y_min)),
        _clamp01((float(z) - bounds.z_min) / (bounds.z_max - bounds.z_min)),
    )


def denormalize_xyz(
    nx: float,
    ny: float,
    nz: float,
    extents: MapExtents | Sequence[Sequence[float]] | None = None,
) -> XYZ:
    """Map normalised ``[0, 1]^3`` coordinates back into metres."""
    bounds = MapExtents.from_sequence(extents)
    return (
        bounds.x_min + float(nx) * (bounds.x_max - bounds.x_min),
        bounds.y_min + float(ny) * (bounds.y_max - bounds.y_min),
        bounds.z_min + float(nz) * (bounds.z_max - bounds.z_min),
    )


def stamp_to_ms(sec: int, nanosec: int = 0) -> int:
    """Convert a ROS ``builtin_interfaces/Time`` stamp to ``timestamp_ms``."""
    if int(sec) < 0 or int(nanosec) < 0:
        raise ValueError(f"stamp must be non-negative, got sec={sec} nanosec={nanosec}")
    return int(sec) * 1000 + int(nanosec) // 1_000_000


def decode_image_buffer(
    height: int,
    width: int,
    encoding: str,
    data: bytes | bytearray | memoryview | Sequence[int] | np.ndarray,
    step: int | None = None,
) -> np.ndarray:
    """Decode a ``sensor_msgs/Image`` payload into a contiguous HxWx3 uint8 RGB array."""
    if height <= 0 or width <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")
    key = encoding.strip().lower()
    if key not in _RGB_ENCODINGS:
        supported = ", ".join(sorted(_RGB_ENCODINGS))
        raise ValueError(f"unsupported image encoding {encoding!r}; expected one of: {supported}")
    layout, channels = _RGB_ENCODINGS[key]
    row_bytes = int(step) if step is not None else width * channels
    if row_bytes < width * channels:
        raise ValueError(f"step {row_bytes} is smaller than width*channels {width * channels}")

    if isinstance(data, np.ndarray):
        raw = np.asarray(data, dtype=np.uint8).reshape(-1)
    else:
        raw = np.frombuffer(data, dtype=np.uint8)
    expected = height * row_bytes
    if raw.size < expected:
        raise ValueError(f"image buffer has {raw.size} bytes, expected at least {expected}")
    packed = raw[:expected].reshape(height, row_bytes)[:, : width * channels]
    image = packed.reshape(height, width, channels)

    if layout == "rgb":
        rgb = image
    elif layout == "bgr":
        rgb = image[:, :, ::-1]
    elif layout == "rgba":
        rgb = image[:, :, :3]
    elif layout == "bgra":
        rgb = image[:, :, 2::-1]
    else:
        rgb = np.repeat(image, 3, axis=2)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def pose_from_odometry(msg: Any) -> tuple[XYZ, int, str]:
    """Extract ``(xyz_metres, timestamp_ms, frame_id)`` from a duck-typed Odometry message."""
    pose = msg.pose.pose.position
    stamp = msg.header.stamp
    xyz = (float(pose.x), float(pose.y), float(pose.z))
    return xyz, stamp_to_ms(int(stamp.sec), int(stamp.nanosec)), str(msg.header.frame_id)


def pose_from_transform(transform: Any, stamp: Any, frame_id: str = "map") -> tuple[XYZ, int, str]:
    """Extract pose from a duck-typed ``geometry_msgs/TransformStamped`` lookup."""
    translation = transform.transform.translation
    xyz = (float(translation.x), float(translation.y), float(translation.z))
    return xyz, stamp_to_ms(int(stamp.sec), int(stamp.nanosec)), str(frame_id)


def persistence_predictor(context_vector: list[float]) -> list[float]:
    """Identity world-model predictor used by novelty scoring."""
    arr = np.asarray(context_vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("context_vector must be a non-empty 1D sequence of floats")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("context_vector contains non-finite values (NaN/inf)")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        fallback = np.zeros(int(arr.size), dtype=np.float64)
        fallback[0] = 1.0
        return fallback.tolist()
    return (arr / norm).tolist()


def observation_to_world_state(
    xyz_m: Sequence[float],
    image: Any,
    timestamp_ms: int,
    *,
    encoder: VisualEncoder | None = None,
    extents: MapExtents | Sequence[Sequence[float]] | None = None,
    metadata: Mapping[str, Any] | None = None,
    scene_id: str = DEFAULT_SCENE_ID,
    scale_level: str = "frame",
    confidence: float = 1.0,
) -> WorldState:
    """Embed *image* and pack a 4D :class:`~loci.schema.WorldState`.

    ``(x, y, z)`` are normalised to ``[0, 1]`` against *extents*. Raw metres
    stay in ``metadata`` as ``x_m`` / ``y_m`` / ``z_m``.
    """
    if len(xyz_m) != 3:
        raise ValueError(f"xyz_m must have length 3, got {len(xyz_m)}")
    encoder = encoder if encoder is not None else OfflineDescriptorEncoder()
    bounds = MapExtents.from_sequence(extents)
    x_m, y_m, z_m = float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2])
    nx, ny, nz = normalize_xyz(x_m, y_m, z_m, bounds)
    payload = dict(metadata) if metadata is not None else {}
    payload.setdefault("x_m", x_m)
    payload.setdefault("y_m", y_m)
    payload.setdefault("z_m", z_m)
    payload.setdefault("encoder", encoder.name)
    payload.setdefault(
        "map_extents",
        {
            "x_min": bounds.x_min,
            "x_max": bounds.x_max,
            "y_min": bounds.y_min,
            "y_max": bounds.y_max,
            "z_min": bounds.z_min,
            "z_max": bounds.z_max,
        },
    )
    vector = as_embedding_list(encoder.encode_image(image))
    if len(vector) != encoder.dim:
        raise ValueError(f"encoder returned dim {len(vector)}, expected {encoder.dim}")
    return WorldState(
        x=nx,
        y=ny,
        z=nz,
        timestamp_ms=int(timestamp_ms),
        vector=vector,
        scene_id=scene_id,
        scale_level=scale_level,
        confidence=confidence,
        metadata=payload,
    )


def metres_bounds_to_normalized(
    bounds_m: Mapping[str, float],
    extents: MapExtents | Sequence[Sequence[float]] | None = None,
) -> dict[str, float]:
    """Convert a metre AABB into the normalised ``spatial_bounds`` dict LOCI expects."""
    parsed = MapExtents.from_sequence(extents)
    x0, y0, z0 = normalize_xyz(
        float(bounds_m.get("x_min", parsed.x_min)),
        float(bounds_m.get("y_min", parsed.y_min)),
        float(bounds_m.get("z_min", parsed.z_min)),
        parsed,
    )
    x1, y1, z1 = normalize_xyz(
        float(bounds_m.get("x_max", parsed.x_max)),
        float(bounds_m.get("y_max", parsed.y_max)),
        float(bounds_m.get("z_max", parsed.z_max)),
        parsed,
    )
    return {
        "x_min": min(x0, x1),
        "x_max": max(x0, x1),
        "y_min": min(y0, y1),
        "y_max": max(y0, y1),
        "z_min": min(z0, z1),
        "z_max": max(z0, z1),
    }


def world_state_to_dict(state: WorldState) -> dict[str, Any]:
    """JSON-serialisable view of a stored observation."""
    return {
        "id": state.id,
        "x": state.x,
        "y": state.y,
        "z": state.z,
        "timestamp_ms": state.timestamp_ms,
        "scene_id": state.scene_id,
        "metadata": dict(state.metadata),
    }


class LociRosMemory:
    """In-process LOCI memory used by the ROS 2 node, demo, and unit tests."""

    def __init__(
        self,
        *,
        encoder: VisualEncoder | None = None,
        encoder_name: str = "offline",
        onnx_path: str | None = None,
        extents: MapExtents | Sequence[Sequence[float]] | None = None,
        scene_id: str = DEFAULT_SCENE_ID,
        epoch_size_ms: int = 10_000,
        spatial_resolution: int = 4,
        decay_lambda: float = 0.0,
        spatial_radius: float = DEFAULT_SPATIAL_RADIUS,
    ) -> None:
        self.encoder: VisualEncoder = (
            encoder if encoder is not None else make_encoder(encoder_name, onnx_path=onnx_path)
        )
        self.extents = MapExtents.from_sequence(extents)
        self.scene_id = scene_id
        self.spatial_radius = float(spatial_radius)
        self.client = LocalLociClient(
            epoch_size_ms=epoch_size_ms,
            spatial_resolution=spatial_resolution,
            vector_size=int(self.encoder.dim),
            decay_lambda=decay_lambda,
        )

    def observation_to_world_state(
        self,
        xyz_m: Sequence[float],
        image: Any,
        timestamp_ms: int,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> WorldState:
        return observation_to_world_state(
            xyz_m,
            image,
            timestamp_ms,
            encoder=self.encoder,
            extents=self.extents,
            metadata=metadata,
            scene_id=self.scene_id,
        )

    def insert_observation(
        self,
        xyz_m: Sequence[float],
        image: Any,
        timestamp_ms: int,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[str, WorldState]:
        """Convert one observation and store it with ``LocalLociClient.insert``."""
        state = self.observation_to_world_state(xyz_m, image, timestamp_ms, metadata=metadata)
        state_id = self.client.insert(state)
        return state_id, state

    def insert_observations(
        self,
        observations: Sequence[tuple[Sequence[float], Any, int, Mapping[str, Any] | None]],
    ) -> list[str]:
        """Convert a batch of observations and store them with ``insert_batch``."""
        states = [
            self.observation_to_world_state(xyz_m, image, timestamp_ms, metadata=metadata)
            for xyz_m, image, timestamp_ms, metadata in observations
        ]
        return self.client.insert_batch(states)

    def _query_vector(
        self,
        *,
        image: Any | None = None,
        vector: Sequence[float] | None = None,
    ) -> list[float]:
        if vector is not None:
            values = [float(v) for v in vector]
            if len(values) != self.encoder.dim:
                raise ValueError(
                    f"query vector has dimension {len(values)}, expected {self.encoder.dim}"
                )
            return values
        if image is None:
            raise ValueError("recall requires an image or an embedding vector")
        return as_embedding_list(self.encoder.encode_image(image))

    def recall(
        self,
        *,
        image: Any | None = None,
        vector: Sequence[float] | None = None,
        spatial_bounds: dict[str, float] | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
        scored: bool = False,
        bounds_in_metres: bool = False,
    ) -> list[WorldState] | list[ScoredWorldState]:
        """Recall stored observations via ``query`` / ``query_scored``."""
        query_vector = self._query_vector(image=image, vector=vector)
        bounds = spatial_bounds
        if bounds is not None and bounds_in_metres:
            bounds = metres_bounds_to_normalized(bounds, self.extents)
        if scored:
            return self.client.query_scored(
                query_vector,
                spatial_bounds=bounds,
                time_window_ms=time_window_ms,
                limit=limit,
            )
        return self.client.query(
            query_vector,
            spatial_bounds=bounds,
            time_window_ms=time_window_ms,
            limit=limit,
        )

    def novelty(
        self,
        xyz_m: Sequence[float],
        image: Any,
        timestamp_ms: int,
        *,
        spatial_search_radius: float | None = None,
        limit: int = 8,
        search_time_window_ms: tuple[int, int] | None = None,
    ) -> PredictRetrieveResult:
        """Score how new this observation is with ``predict_and_retrieve``."""
        state = self.observation_to_world_state(xyz_m, image, timestamp_ms)
        result = self.client.predict_and_retrieve(
            context_vector=state.vector,
            predictor_fn=persistence_predictor,
            current_position=(state.x, state.y, state.z),
            current_timestamp_ms=int(timestamp_ms),
            spatial_search_radius=(
                self.spatial_radius
                if spatial_search_radius is None
                else float(spatial_search_radius)
            ),
            limit=limit,
            return_prediction=True,
            search_time_window_ms=search_time_window_ms,
        )
        if not isinstance(result, PredictRetrieveResult):
            raise TypeError(f"expected PredictRetrieveResult, got {type(result).__name__}")
        return result

    def observe(
        self,
        xyz_m: Sequence[float],
        image: Any,
        timestamp_ms: int,
        *,
        metadata: Mapping[str, Any] | None = None,
        score_novelty: bool = True,
    ) -> dict[str, Any]:
        """Score novelty against prior memory, then insert the observation."""
        novelty_score: float | None = None
        novelty_result: PredictRetrieveResult | None = None
        if score_novelty:
            novelty_result = self.novelty(xyz_m, image, timestamp_ms)
            novelty_score = float(novelty_result.prediction_novelty)
        state_id, state = self.insert_observation(xyz_m, image, timestamp_ms, metadata=metadata)
        payload: dict[str, Any] = {
            "id": state_id,
            "state": world_state_to_dict(state),
            "novelty": novelty_score,
        }
        if novelty_result is not None:
            payload["novelty_matches"] = len(novelty_result.results)
        return payload
