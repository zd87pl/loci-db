"""Load LeRobot-shaped episodes and convert each frame into a ``WorldState``.

``lerobot`` is optional. The conversion helpers accept any mapping with the
usual sample keys, so tests and the offline quickstart never download a
dataset. Install ``loci-stdb[lerobot]`` (Python 3.12+) to open a Hub repo.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from examples.lerobot_memory.embeddings import (
    DESCRIPTOR_DIM,
    as_numpy,
    encode_image,
    state_descriptor,
)
from loci.schema import WorldState

# Prefer end-effector / environment poses when a dataset exposes them, then
# the packed proprioceptive ``observation.state`` vector.
POSITION_KEYS = (
    "observation.ee_pos",
    "observation.eef_pos",
    "observation.end_effector",
    "observation.environment_state",
    "observation.state",
)
IMAGE_KEY_PREFIXES = ("observation.images.",)
IMAGE_KEYS = ("observation.image", "observation.images")

# Documented fallback when a dataset has no usable position: the centre of
# the normalised LOCI cube. Raw absence is recorded in metadata.
FALLBACK_XYZ = (0.5, 0.5, 0.5)
FALLBACK_SOURCE = "fallback_center"


@dataclass(frozen=True)
class PositionBounds:
    """Per-axis min/max used to map raw robot coordinates onto ``[0, 1]``."""

    mins: tuple[float, float, float]
    maxs: tuple[float, float, float]
    present: tuple[bool, bool, bool]


def _scalar_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    array = as_numpy(value).reshape(-1)
    if array.size == 0:
        return default
    return int(array[0])


def _scalar_float(value: Any) -> float | None:
    if value is None:
        return None
    array = as_numpy(value).reshape(-1)
    if array.size == 0:
        return None
    return float(array[0])


def dataset_fps(dataset: Any, default: float = 10.0) -> float:
    """Read FPS from a LeRobot dataset object, with a documented default."""
    fps = getattr(dataset, "fps", None)
    if fps is None:
        meta = getattr(dataset, "meta", None)
        fps = getattr(meta, "fps", None) if meta is not None else None
        if fps is None:
            info = getattr(dataset, "info", None)
            if info is None and meta is not None:
                info = getattr(meta, "info", None)
            if isinstance(info, Mapping) and "fps" in info:
                fps = info["fps"]
    if fps is None:
        return float(default)
    value = float(fps)
    if value <= 0:
        raise ValueError(f"dataset fps must be positive, got {value}")
    return value


def timestamp_ms_from_frame(frame_index: int, fps: float) -> int:
    """``timestamp_ms`` from frame index and dataset FPS (issue #104)."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if frame_index < 0:
        raise ValueError(f"frame_index must be non-negative, got {frame_index}")
    return int(round(frame_index * 1000.0 / float(fps)))


def episode_scene_id(episode_index: int | str, dataset_id: str = "") -> str:
    """Episode identifier stored as ``WorldState.scene_id`` for trajectory replay."""
    episode = str(episode_index)
    if dataset_id:
        return f"{dataset_id}/episode_{episode}"
    return f"episode_{episode}"


def find_image_key(sample: Mapping[str, Any]) -> str | None:
    """Return the first camera key present on a LeRobot sample."""
    for key in IMAGE_KEYS:
        if key in sample and sample[key] is not None:
            return key
    for key in sample:
        if sample[key] is not None and any(
            str(key).startswith(prefix) for prefix in IMAGE_KEY_PREFIXES
        ):
            return str(key)
    return None


def find_position_key(sample: Mapping[str, Any]) -> str | None:
    """Return the first position / state key present on a LeRobot sample."""
    for key in POSITION_KEYS:
        if key in sample and sample[key] is not None:
            return key
    return None


def extract_raw_position(sample: Mapping[str, Any]) -> tuple[list[float | None], str, str | None]:
    """Read up to three raw coordinates from the sample.

    Returns ``(raw_xyz, source, key)``. Missing axes are ``None``. When no
    position key exists, ``source`` is ``fallback_center``.
    """
    key = find_position_key(sample)
    if key is None:
        return [None, None, None], FALLBACK_SOURCE, None
    values = as_numpy(sample[key]).astype(np.float64).reshape(-1)
    raw: list[float | None] = [None, None, None]
    n = min(3, int(values.size))
    for i in range(n):
        raw[i] = float(values[i])
    if n >= 3:
        source = "end_effector" if key != "observation.state" else "state_xyz"
    elif n == 2:
        source = "planar_xy"
    elif n == 1:
        source = "scalar_x"
    else:
        source = FALLBACK_SOURCE
    return raw, source, key


def compute_position_bounds(samples: Sequence[Mapping[str, Any]]) -> PositionBounds:
    """Dataset-wide min/max of the raw coordinates that will be normalised."""
    mins = [np.inf, np.inf, np.inf]
    maxs = [-np.inf, -np.inf, -np.inf]
    present = [False, False, False]
    for sample in samples:
        raw, _, _ = extract_raw_position(sample)
        for axis in range(3):
            value = raw[axis]
            if value is None or not np.isfinite(value):
                continue
            present[axis] = True
            mins[axis] = min(mins[axis], value)
            maxs[axis] = max(maxs[axis], value)
    for axis in range(3):
        if not present[axis]:
            mins[axis] = 0.0
            maxs[axis] = 1.0
    return PositionBounds(
        mins=(float(mins[0]), float(mins[1]), float(mins[2])),
        maxs=(float(maxs[0]), float(maxs[1]), float(maxs[2])),
        present=(present[0], present[1], present[2]),
    )


def normalize_axis(value: float | None, lo: float, hi: float, *, present: bool) -> float:
    """Min-max a raw coordinate onto ``[0, 1]``. Missing / constant axes map to 0.5."""
    if not present or value is None or not np.isfinite(value):
        return 0.5
    span = hi - lo
    if span <= 1e-12:
        return 0.5
    scaled = (float(value) - lo) / span
    return float(min(1.0, max(0.0, scaled)))


def normalize_position(
    raw: Sequence[float | None],
    bounds: PositionBounds,
) -> tuple[float, float, float]:
    """Normalise ``raw`` xyz with ``bounds``; missing axes use the 0.5 fallback."""
    coords = []
    for axis in range(3):
        coords.append(
            normalize_axis(
                raw[axis] if axis < len(raw) else None,
                bounds.mins[axis],
                bounds.maxs[axis],
                present=bounds.present[axis],
            )
        )
    return coords[0], coords[1], coords[2]


def _jsonable_raw(raw: Sequence[float | None]) -> list[float | None]:
    out: list[float | None] = []
    for value in raw:
        if value is None:
            out.append(None)
        else:
            out.append(float(value))
    return out


def frame_to_world_state(
    sample: Mapping[str, Any],
    *,
    fps: float,
    bounds: PositionBounds | None = None,
    encoder: Any | None = None,
    vector_size: int = DESCRIPTOR_DIM,
    dataset_id: str = "",
) -> WorldState:
    """Convert one LeRobot-shaped frame into a LOCI ``WorldState``.

    Args:
        sample: Mapping with LeRobot keys (``observation.image``,
            ``observation.state``, ``episode_index``, ``frame_index``, ...).
        fps: Dataset frames per second, used for ``timestamp_ms``.
        bounds: Optional dataset-wide position bounds. When omitted, bounds
            are computed from this single frame (constant axes become 0.5).
        encoder: Optional learned image encoder. ``None`` uses the offline
            deterministic descriptor.
        vector_size: Descriptor width when ``encoder`` is ``None``.
        dataset_id: Optional prefix for ``scene_id``.
    """
    frame_index = _scalar_int(sample.get("frame_index"), default=_scalar_int(sample.get("index")))
    episode_index = sample.get("episode_index", 0)
    if hasattr(episode_index, "item"):
        episode_index = episode_index.item()
    raw, source, position_key = extract_raw_position(sample)
    if bounds is None:
        bounds = compute_position_bounds([sample])
    x, y, z = normalize_position(raw, bounds)

    image_key = find_image_key(sample)
    if image_key is not None:
        vector = encode_image(sample[image_key], encoder=encoder, dim=vector_size)
        embedding_name = (
            getattr(encoder, "name", "offline_descriptor") if encoder else "offline_descriptor"
        )
    elif find_position_key(sample) is not None:
        vector = state_descriptor(sample[find_position_key(sample)], dim=vector_size)
        embedding_name = "state_descriptor"
    else:
        vector = np.zeros(vector_size if encoder is None else int(encoder.dim), dtype=np.float32)
        vector[0] = 1.0
        embedding_name = "empty_fallback"

    metadata: dict[str, Any] = {
        "episode_index": int(episode_index) if str(episode_index).isdigit() else str(episode_index),
        "frame_index": int(frame_index),
        "fps": float(fps),
        "raw_position": _jsonable_raw(raw),
        "position_source": source,
        "position_key": position_key,
        "image_key": image_key,
        "embedding": embedding_name,
        "dataset_timestamp_s": _scalar_float(sample.get("timestamp")),
    }
    if source == FALLBACK_SOURCE:
        metadata["position_fallback"] = (
            "no robot / end-effector position on this frame; "
            "xyz set to the normalised cube centre (0.5, 0.5, 0.5)"
        )
    elif source == "planar_xy":
        metadata["position_fallback"] = (
            "dataset has 2-D state only; z held at 0.5 after normalising x and y"
        )
    elif source == "scalar_x":
        metadata["position_fallback"] = (
            "dataset has 1-D state only; y and z held at 0.5 after normalising x"
        )

    return WorldState(
        x=x,
        y=y,
        z=z,
        timestamp_ms=timestamp_ms_from_frame(int(frame_index), fps),
        vector=[float(v) for v in vector.tolist()],
        scene_id=episode_scene_id(episode_index, dataset_id=dataset_id),
        scale_level="frame",
        confidence=1.0,
        metadata=metadata,
    )


def iter_samples(dataset: Any, *, max_frames: int | None = None) -> Iterator[Mapping[str, Any]]:
    """Yield LeRobot-shaped samples from a dataset, sequence, or iterable."""
    if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        count = len(dataset)
        if max_frames is not None:
            count = min(count, max_frames)
        for index in range(count):
            yield dataset[index]
        return
    for i, sample in enumerate(dataset):
        if max_frames is not None and i >= max_frames:
            break
        yield sample


def frames_to_world_states(
    samples: Iterable[Mapping[str, Any]],
    *,
    fps: float,
    encoder: Any | None = None,
    vector_size: int = DESCRIPTOR_DIM,
    dataset_id: str = "",
    bounds: PositionBounds | None = None,
) -> list[WorldState]:
    """Convert an iterable of frames, sharing one set of position bounds."""
    materialised = list(samples)
    if bounds is None:
        bounds = compute_position_bounds(materialised)
    return [
        frame_to_world_state(
            sample,
            fps=fps,
            bounds=bounds,
            encoder=encoder,
            vector_size=vector_size,
            dataset_id=dataset_id,
        )
        for sample in materialised
    ]


def load_world_states(
    dataset: Any,
    *,
    fps: float | None = None,
    encoder: Any | None = None,
    vector_size: int = DESCRIPTOR_DIM,
    dataset_id: str = "",
    max_frames: int | None = None,
) -> list[WorldState]:
    """Iterate a LeRobot-like dataset and return ``WorldState`` frames."""
    resolved_fps = float(fps) if fps is not None else dataset_fps(dataset)
    repo = dataset_id or str(getattr(dataset, "repo_id", "") or "")
    samples = list(iter_samples(dataset, max_frames=max_frames))
    return frames_to_world_states(
        samples,
        fps=resolved_fps,
        encoder=encoder,
        vector_size=vector_size,
        dataset_id=repo,
    )


def _import_lerobot_dataset() -> Any:
    """Import ``LeRobotDataset`` from the optional ``lerobot`` package."""
    try:
        from lerobot.datasets import LeRobotDataset

        return LeRobotDataset
    except ImportError:
        pass
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset
    except ImportError as exc:
        raise ImportError(
            "Loading a Hub LeRobot dataset requires the optional 'lerobot' package. "
            'Install it with: pip install "loci-stdb[lerobot]"  '
            "(Python 3.12+) or: pip install 'lerobot[dataset]'"
        ) from exc


def open_lerobot_dataset(
    repo_id: str,
    *,
    episodes: Sequence[int] | None = None,
    root: str | None = None,
) -> Any:
    """Open a public or local LeRobot dataset. Requires optional ``lerobot``."""
    dataset_cls = _import_lerobot_dataset()
    kwargs: dict[str, Any] = {}
    if episodes is not None:
        kwargs["episodes"] = list(episodes)
    if root is not None:
        kwargs["root"] = root
    return dataset_cls(repo_id, **kwargs)
