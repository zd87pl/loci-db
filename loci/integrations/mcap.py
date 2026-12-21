"""Offline Foxglove / MCAP importer for LOCI.

Read pose / odometry topics and image / embedding topics from a ``.mcap``
recording, align each frame to the nearest pose by timestamp, normalise
``(x, y, z)`` into ``[0, 1]``, embed the frame, and batch-insert
:class:`~loci.schema.WorldState` records into a
:class:`~loci.local_client.LocalLociClient`.

``mcap`` is optional. Importing this module never imports ``mcap``; reading
a recording without the extra installed raises :class:`ImportError` with
``pip install "loci-stdb[mcap]"``.
"""

from __future__ import annotations

import base64
import bisect
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from loci.local_client import LocalLociClient
from loci.schema import WorldState

INSTALL_HINT = 'MCAP import requires the mcap package. Install with: pip install "loci-stdb[mcap]"'

_DEFAULT_VECTOR_SIZE = 32
_DEFAULT_BATCH_SIZE = 256
_NS_PER_MS = 1_000_000

_POSE_TOPIC_HINTS = (
    "pose",
    "odom",
    "odometry",
    "/tf",
    "tf2",
    "localization",
    "gps",
    "navsat",
)
_FRAME_TOPIC_HINTS = (
    "image",
    "camera",
    "rgb",
    "compressed",
    "embedding",
    "descriptor",
    "feature",
)
_VECTOR_KEYS = ("vector", "embedding", "descriptor", "features", "values")
_IMAGE_HINT_KEYS = ("encoding", "format", "width", "height", "step")

WorldBounds = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
PoseExtractor = Callable[["DecodedMcapMessage"], tuple[float, float, float] | None]
FrameExtractor = Callable[["DecodedMcapMessage"], "McapFrame | None"]
Embedder = Any


def require_mcap() -> Any:
    """Import and return the ``mcap`` package, or raise a clear install hint."""
    try:
        import mcap
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc
    return mcap


def _as_path(path: str | Path) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _ns_to_ms(timestamp_ns: int) -> int:
    if timestamp_ns <= 0:
        return 0
    return int(timestamp_ns // _NS_PER_MS)


def _normalize_xyz(
    xyz: tuple[float, float, float],
    bounds: WorldBounds | None,
) -> tuple[float, float, float]:
    x, y, z = xyz
    if bounds is None:
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= z <= 1.0:
            return (x, y, z)
        return (_clamp01(x), _clamp01(y), _clamp01(z))
    mapped: list[float] = []
    for value, (lo, hi) in zip((x, y, z), bounds, strict=True):
        span = hi - lo
        mapped.append(_clamp01((value - lo) / span if span else 0.0))
    return (mapped[0], mapped[1], mapped[2])


def _world_bounds_from_poses(
    poses: Sequence[tuple[float, float, float]],
) -> WorldBounds | None:
    if not poses:
        return None
    xs = [pose[0] for pose in poses]
    ys = [pose[1] for pose in poses]
    zs = [pose[2] for pose in poses]
    if (
        min(xs) >= 0.0
        and max(xs) <= 1.0
        and min(ys) >= 0.0
        and max(ys) <= 1.0
        and min(zs) >= 0.0
        and max(zs) <= 1.0
    ):
        return None

    def _axis(values: list[float]) -> tuple[float, float]:
        lo, hi = min(values), max(values)
        if hi <= lo:
            return (lo - 0.5, hi + 0.5)
        pad = 0.01 * (hi - lo)
        return (lo - pad, hi + pad)

    return (_axis(xs), _axis(ys), _axis(zs))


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


def default_descriptor(payload: bytes, dim: int = _DEFAULT_VECTOR_SIZE) -> list[float]:
    """Deterministic unit embedding derived from raw message bytes."""
    if dim <= 0:
        raise ValueError(f"vector size must be positive, got {dim}")
    digest = hashlib.sha256(payload).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=dim).astype(np.float64)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 0.0:
        vector = np.zeros(dim, dtype=np.float64)
        vector[0] = 1.0
        return [float(v) for v in vector]
    return [float(v) for v in (vector / norm)]


def _as_bytes(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        try:
            return base64.b64decode(value, validate=False)
        except (ValueError, TypeError):
            return value.encode("utf-8")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        try:
            return bytes(int(v) & 0xFF for v in value)
        except (TypeError, ValueError):
            return None
    return None


def _as_vector(value: Any) -> list[float] | None:
    if isinstance(value, Sequence) and value and not isinstance(value, (str, bytes, bytearray)):
        try:
            vector = [_finite_float(v) for v in value]
        except TypeError:
            return None
        if vector:
            return vector
    return None


def _decode_payload(data: bytes, encoding: str) -> Any:
    enc = (encoding or "").lower()
    if enc in {"json", "jsonschema", "utf8", "utf-8", ""}:
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            if enc in {"json", "jsonschema"}:
                return data
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    stripped = text.lstrip()
    if stripped[:1] in "{[":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return data
    return data


def _xyz_from_mapping(payload: Mapping[str, Any]) -> tuple[float, float, float] | None:
    if (
        "w" in payload
        and all(k in payload for k in ("x", "y", "z"))
        and "position" not in payload
        and "translation" not in payload
    ):
        # Quaternion, not a position.
        return None
    if all(k in payload for k in ("x", "y", "z")) and not isinstance(payload.get("x"), Mapping):
        return (
            _finite_float(payload["x"]),
            _finite_float(payload["y"]),
            _finite_float(payload["z"]),
        )
    return None


def extract_xyz(payload: Any) -> tuple[float, float, float] | None:
    """Pull ``(x, y, z)`` from JSON / Foxglove / ROS-style pose payloads."""
    if payload is None:
        return None
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray, Mapping)):
        if len(payload) >= 3 and all(isinstance(v, (int, float)) for v in payload[:3]):
            return (
                _finite_float(payload[0]),
                _finite_float(payload[1]),
                _finite_float(payload[2]),
            )
        return None
    if not isinstance(payload, Mapping):
        return None

    direct = _xyz_from_mapping(payload)
    if direct is not None:
        return direct

    for key in ("position", "translation", "pose", "transform"):
        nested = payload.get(key)
        found = extract_xyz(nested)
        if found is not None:
            return found

    transforms = payload.get("transforms")
    if isinstance(transforms, Sequence) and not isinstance(transforms, (str, bytes)):
        for item in transforms:
            found = extract_xyz(item)
            if found is not None:
                return found

    if "latitude" in payload and "longitude" in payload:
        altitude = payload.get("altitude", payload.get("alt", 0.0))
        return (
            _finite_float(payload["longitude"]),
            _finite_float(payload["latitude"]),
            _finite_float(altitude),
        )
    return None


def extract_embedding(payload: Any) -> list[float] | None:
    """Pull a precomputed embedding from a JSON payload, if present."""
    if isinstance(payload, Mapping):
        for key in _VECTOR_KEYS:
            vector = _as_vector(payload.get(key))
            if vector is not None:
                return vector
        nested = payload.get("data")
        # A JSON list of floats is an embedding; a list of bytes is image data.
        if (
            isinstance(nested, Sequence)
            and nested
            and not isinstance(nested, (str, bytes, bytearray))
            and all(isinstance(v, float) or (isinstance(v, int) and abs(v) > 255) for v in nested)
        ):
            return _as_vector(nested)
    return _as_vector(payload)


def _looks_like_image(payload: Any) -> bool:
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return True
    if not isinstance(payload, Mapping):
        return False
    if any(key in payload for key in _IMAGE_HINT_KEYS) and "data" in payload:
        return True
    data = payload.get("data")
    return isinstance(data, (bytes, bytearray, str)) and any(
        key in payload for key in ("format", "encoding", "width")
    )


def image_from_payload(payload: Any) -> Any | None:
    """Decode a Foxglove / ROS image payload into an encoder-friendly input."""
    if payload is None:
        return None
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload)
    if not isinstance(payload, Mapping):
        return None

    raw = _as_bytes(payload.get("data"))
    encoding = str(payload.get("encoding") or payload.get("format") or "").lower()
    width = int(_finite_float(payload.get("width"), 0.0))
    height = int(_finite_float(payload.get("height"), 0.0))

    if raw and encoding in {"jpeg", "jpg", "png", "webp", "avif"}:
        return raw
    if raw and width > 0 and height > 0:
        channels = 1
        if encoding in {"rgb8", "bgr8", "8uc3"}:
            channels = 3
        elif encoding in {"rgba8", "bgra8"}:
            channels = 4
        expected = width * height * channels
        if len(raw) >= expected:
            array = np.frombuffer(raw[:expected], dtype=np.uint8)
            if channels == 1:
                return array.reshape(height, width)
            image = array.reshape(height, width, channels)
            if encoding in {"bgr8", "bgra8"}:
                return image[..., :3][:, :, ::-1]
            if encoding == "rgba8":
                return image[..., :3]
            return image
    if raw:
        return raw
    return None


def default_pose_extractor(message: DecodedMcapMessage) -> tuple[float, float, float] | None:
    """Default pose extractor for JSON, Foxglove, and ROS-style payloads."""
    return extract_xyz(message.payload)


def default_frame_extractor(message: DecodedMcapMessage) -> McapFrame | None:
    """Default image / embedding extractor for JSON, Foxglove, and ROS payloads."""
    vector = extract_embedding(message.payload)
    image = image_from_payload(message.payload) if _looks_like_image(message.payload) else None
    if (
        vector is None
        and image is None
        and not isinstance(message.payload, (bytes, bytearray, Mapping))
    ):
        return None
    label = ""
    metadata: dict[str, Any] = {}
    if isinstance(message.payload, Mapping):
        raw_label = message.payload.get("label") or message.payload.get("frame_id")
        if isinstance(raw_label, str):
            label = raw_label
        header = message.payload.get("header")
        if not label and isinstance(header, Mapping) and isinstance(header.get("frame_id"), str):
            label = str(header["frame_id"])
        if label:
            metadata["label"] = label
    return McapFrame(
        timestamp_ms=message.timestamp_ms,
        topic=message.topic,
        payload=message.payload,
        raw=message.data,
        vector=vector,
        image=image,
        label=label,
        metadata=metadata,
    )


def _topic_matches(topic: str, hints: Sequence[str]) -> bool:
    lowered = topic.lower()
    return any(hint in lowered for hint in hints)


def _classify_topic(topic: str) -> str | None:
    if _topic_matches(topic, _POSE_TOPIC_HINTS):
        return "pose"
    if _topic_matches(topic, _FRAME_TOPIC_HINTS):
        return "frame"
    return None


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecodedMcapMessage:
    """One decoded MCAP message passed to pose / frame extractors."""

    topic: str
    timestamp_ms: int
    log_time_ns: int
    publish_time_ns: int
    encoding: str
    schema_name: str
    data: bytes
    payload: Any


@dataclass
class McapFrame:
    """One image or embedding sample extracted from an MCAP recording."""

    timestamp_ms: int
    topic: str
    payload: Any
    raw: bytes
    vector: list[float] | None = None
    image: Any | None = None
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PoseSample:
    """One pose sample with its message timestamp."""

    timestamp_ms: int
    xyz: tuple[float, float, float]
    topic: str


@dataclass
class McapImportSummary:
    """Outcome of ingesting an ``.mcap`` recording into LOCI."""

    path: str
    frames_ingested: int
    poses_seen: int
    skipped_unaligned: int
    elapsed_ms: float
    scene_id: str = "mcap"
    world_bounds: WorldBounds | None = None
    pose_topics: list[str] = field(default_factory=list)
    frame_topics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        bounds = None
        if self.world_bounds is not None:
            bounds = [list(axis) for axis in self.world_bounds]
        return {
            "path": self.path,
            "frames_ingested": self.frames_ingested,
            "poses_seen": self.poses_seen,
            "skipped_unaligned": self.skipped_unaligned,
            "elapsed_ms": self.elapsed_ms,
            "scene_id": self.scene_id,
            "world_bounds": bounds,
            "pose_topics": list(self.pose_topics),
            "frame_topics": list(self.frame_topics),
        }


def format_import_report(summary: McapImportSummary) -> str:
    """Human-readable summary printed by ``loci import-mcap``."""
    lines = [
        f"LOCI import-mcap  {summary.path}",
        f"  frames ingested:    {summary.frames_ingested}",
        f"  poses seen:         {summary.poses_seen}",
        f"  skipped unaligned:  {summary.skipped_unaligned}",
        f"  elapsed:            {summary.elapsed_ms:.2f} ms",
        f"  scene_id:           {summary.scene_id}",
    ]
    if summary.pose_topics:
        lines.append(f"  pose topics:        {', '.join(summary.pose_topics)}")
    if summary.frame_topics:
        lines.append(f"  frame topics:       {', '.join(summary.frame_topics)}")
    if summary.world_bounds is not None:
        axes = ", ".join(f"[{lo:.3f}, {hi:.3f}]" for lo, hi in summary.world_bounds)
        lines.append(f"  world bounds:       {axes}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _message_timestamp_ms(message: Any) -> tuple[int, int, int]:
    log_time = int(getattr(message, "log_time", 0) or 0)
    publish_time = int(getattr(message, "publish_time", 0) or 0)
    stamp = log_time or publish_time
    return _ns_to_ms(stamp), log_time, publish_time


def iter_decoded_messages(path: str | Path) -> list[DecodedMcapMessage]:
    """Read every message from ``path`` using the optional ``mcap`` extra."""
    recording_path = _as_path(path)
    if not recording_path.is_file():
        raise FileNotFoundError(f"recording not found: {recording_path}")
    require_mcap()
    from mcap.reader import make_reader

    decoded: list[DecodedMcapMessage] = []
    with recording_path.open("rb") as stream:
        reader = make_reader(stream)
        for schema, channel, message in reader.iter_messages():
            data = bytes(message.data)
            encoding = str(getattr(channel, "message_encoding", "") or "")
            schema_name = str(getattr(schema, "name", "") or "") if schema is not None else ""
            timestamp_ms, log_time_ns, publish_time_ns = _message_timestamp_ms(message)
            decoded.append(
                DecodedMcapMessage(
                    topic=str(channel.topic),
                    timestamp_ms=timestamp_ms,
                    log_time_ns=log_time_ns,
                    publish_time_ns=publish_time_ns,
                    encoding=encoding,
                    schema_name=schema_name,
                    data=data,
                    payload=_decode_payload(data, encoding),
                )
            )
    decoded.sort(key=lambda item: (item.timestamp_ms, item.topic))
    return decoded


def _select_topics(
    messages: Sequence[DecodedMcapMessage],
    pose_topics: Sequence[str] | None,
    frame_topics: Sequence[str] | None,
    pose_extractor: PoseExtractor,
    frame_extractor: FrameExtractor,
) -> tuple[list[str], list[str]]:
    topics = sorted({message.topic for message in messages})
    if pose_topics:
        selected_pose = [topic for topic in pose_topics]
    else:
        selected_pose = [topic for topic in topics if _classify_topic(topic) == "pose"]
    if frame_topics:
        selected_frame = [topic for topic in frame_topics]
    else:
        selected_frame = [topic for topic in topics if _classify_topic(topic) == "frame"]

    if not selected_pose:
        for topic in topics:
            sample = next((msg for msg in messages if msg.topic == topic), None)
            if sample is not None and pose_extractor(sample) is not None:
                selected_pose.append(topic)
    if not selected_frame:
        pose_set = set(selected_pose)
        for topic in topics:
            if topic in pose_set:
                continue
            sample = next((msg for msg in messages if msg.topic == topic), None)
            if sample is not None and frame_extractor(sample) is not None:
                selected_frame.append(topic)
    return selected_pose, selected_frame


def nearest_pose(
    poses: Sequence[PoseSample],
    timestamp_ms: int,
) -> PoseSample | None:
    """Return the pose whose timestamp is closest to ``timestamp_ms``."""
    if not poses:
        return None
    times = [pose.timestamp_ms for pose in poses]
    index = bisect.bisect_left(times, timestamp_ms)
    if index <= 0:
        return poses[0]
    if index >= len(poses):
        return poses[-1]
    before = poses[index - 1]
    after = poses[index]
    if abs(timestamp_ms - before.timestamp_ms) <= abs(after.timestamp_ms - timestamp_ms):
        return before
    return after


def _embed_frame(
    frame: McapFrame,
    *,
    embedder: Embedder | None,
    vector_size: int,
) -> list[float]:
    if frame.vector:
        return list(frame.vector)
    if embedder is not None and frame.image is not None:
        encode = getattr(embedder, "encode_image", None)
        if not callable(encode):
            raise TypeError("embedder must provide encode_image(image)")
        encoded = encode(frame.image)
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        vector = _as_vector(encoded)
        if vector is None:
            raise ValueError("embedder.encode_image returned an empty embedding")
        return vector
    return default_descriptor(frame.raw, dim=vector_size)


def _client_vector_size(client: LocalLociClient | None, fallback: int) -> int:
    if client is None:
        return fallback
    size = getattr(client, "_vector_size", None)
    if isinstance(size, int) and size > 0:
        return size
    return fallback


# ---------------------------------------------------------------------------
# Importer
# ---------------------------------------------------------------------------


def import_mcap(
    path: str | Path,
    client: LocalLociClient | None = None,
    *,
    pose_topics: Sequence[str] | None = None,
    frame_topics: Sequence[str] | None = None,
    pose_extractor: PoseExtractor | None = None,
    frame_extractor: FrameExtractor | None = None,
    world_bounds: WorldBounds | None = None,
    max_dt_ms: int | None = None,
    embedder: Embedder | None = None,
    vector_size: int = _DEFAULT_VECTOR_SIZE,
    scene_id: str = "mcap",
    batch_size: int = _DEFAULT_BATCH_SIZE,
    max_frames: int | None = None,
) -> tuple[LocalLociClient, McapImportSummary, list[WorldState]]:
    """Ingest a ``.mcap`` recording into an in-process LOCI client.

    Pose / odometry messages supply ``(x, y, z)``. Each image or embedding
    frame is aligned to the nearest pose by timestamp, normalised into
    ``[0, 1]``, embedded, and written with :meth:`LocalLociClient.insert_batch`.

    Returns the client, a :class:`McapImportSummary`, and the stored states.
    """
    started = time.perf_counter()
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_frames is not None and max_frames < 0:
        raise ValueError(f"max_frames must be non-negative, got {max_frames}")
    if max_dt_ms is not None and max_dt_ms < 0:
        raise ValueError(f"max_dt_ms must be non-negative, got {max_dt_ms}")
    if vector_size <= 0:
        raise ValueError(f"vector_size must be positive, got {vector_size}")

    bounds = _validate_world_bounds(world_bounds)
    pose_fn = pose_extractor or default_pose_extractor
    frame_fn = frame_extractor or default_frame_extractor
    messages = iter_decoded_messages(path)
    selected_pose, selected_frame = _select_topics(
        messages, pose_topics, frame_topics, pose_fn, frame_fn
    )
    pose_topic_set = set(selected_pose)
    frame_topic_set = set(selected_frame)

    poses: list[PoseSample] = []
    frames: list[McapFrame] = []
    for message in messages:
        if message.topic in pose_topic_set:
            xyz = pose_fn(message)
            if xyz is not None:
                poses.append(
                    PoseSample(
                        timestamp_ms=message.timestamp_ms,
                        xyz=xyz,
                        topic=message.topic,
                    )
                )
        if message.topic in frame_topic_set:
            frame = frame_fn(message)
            if frame is not None:
                frames.append(frame)

    poses.sort(key=lambda item: item.timestamp_ms)
    frames.sort(key=lambda item: (item.timestamp_ms, item.topic))
    if max_frames is not None:
        frames = frames[:max_frames]

    if frames and not poses:
        raise ValueError(
            "no pose/odometry messages found; pass pose_topics=... or a pose_extractor"
        )

    aligned: list[tuple[McapFrame, PoseSample]] = []
    skipped = 0
    for frame in frames:
        pose = nearest_pose(poses, frame.timestamp_ms)
        if pose is None:
            skipped += 1
            continue
        dt = abs(frame.timestamp_ms - pose.timestamp_ms)
        if max_dt_ms is not None and dt > max_dt_ms:
            skipped += 1
            continue
        aligned.append((frame, pose))

    if bounds is None:
        source_poses = [pose.xyz for _, pose in aligned] or [pose.xyz for pose in poses]
        bounds = _world_bounds_from_poses(source_poses)

    inferred_size = vector_size
    if aligned:
        probe = _embed_frame(aligned[0][0], embedder=embedder, vector_size=vector_size)
        inferred_size = len(probe)
    resolved_size = _client_vector_size(client, inferred_size)
    memory = client or LocalLociClient(
        vector_size=resolved_size,
        decay_lambda=0.0,
        spatial_resolution=8,
    )

    pending: list[WorldState] = []
    stored: list[WorldState] = []

    def _flush() -> None:
        if not pending:
            return
        ids = memory.insert_batch(pending)
        for state, state_id in zip(pending, ids, strict=True):
            stored.append(
                WorldState(
                    x=state.x,
                    y=state.y,
                    z=state.z,
                    timestamp_ms=state.timestamp_ms,
                    vector=list(state.vector),
                    scene_id=state.scene_id,
                    scale_level=state.scale_level,
                    confidence=state.confidence,
                    metadata=dict(state.metadata),
                    id=str(state_id),
                )
            )
        pending.clear()

    for frame, pose in aligned:
        raw_xyz = pose.xyz
        xyz = _normalize_xyz(raw_xyz, bounds)
        vector = _embed_frame(frame, embedder=embedder, vector_size=resolved_size)
        if len(vector) != resolved_size:
            raise ValueError(
                f"embedding dimension {len(vector)} != configured vector size {resolved_size}"
            )
        metadata = dict(frame.metadata)
        metadata.setdefault("label", frame.label or frame.topic)
        metadata["xyz_world"] = [raw_xyz[0], raw_xyz[1], raw_xyz[2]]
        metadata["xyz_m"] = [raw_xyz[0], raw_xyz[1], raw_xyz[2]]
        metadata["pose_topic"] = pose.topic
        metadata["frame_topic"] = frame.topic
        metadata["pose_timestamp_ms"] = pose.timestamp_ms
        metadata["dt_ms"] = abs(frame.timestamp_ms - pose.timestamp_ms)
        if embedder is not None:
            encoder_name = getattr(embedder, "name", type(embedder).__name__)
            metadata.setdefault("encoder", str(encoder_name))
        pending.append(
            WorldState(
                x=xyz[0],
                y=xyz[1],
                z=xyz[2],
                timestamp_ms=frame.timestamp_ms,
                vector=vector,
                scene_id=scene_id,
                scale_level="frame",
                metadata=metadata,
            )
        )
        if len(pending) >= batch_size:
            _flush()
    _flush()

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    summary = McapImportSummary(
        path=str(_as_path(path)),
        frames_ingested=len(stored),
        poses_seen=len(poses),
        skipped_unaligned=skipped,
        elapsed_ms=elapsed_ms,
        scene_id=scene_id,
        world_bounds=bounds,
        pose_topics=list(selected_pose),
        frame_topics=list(selected_frame),
    )
    return memory, summary, stored
