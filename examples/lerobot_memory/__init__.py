"""LeRobot dataset loader and policy-memory example for LOCI."""

from examples.lerobot_memory.embeddings import (
    DESCRIPTOR_DIM,
    encode_image,
    offline_image_descriptor,
)
from examples.lerobot_memory.fixture import (
    SyntheticLeRobotDataset,
    build_synthetic_dataset,
)
from examples.lerobot_memory.loader import (
    FALLBACK_XYZ,
    PositionBounds,
    compute_position_bounds,
    episode_scene_id,
    frame_to_world_state,
    frames_to_world_states,
    load_world_states,
    open_lerobot_dataset,
    timestamp_ms_from_frame,
)

__all__ = [
    "DESCRIPTOR_DIM",
    "FALLBACK_XYZ",
    "PositionBounds",
    "SyntheticLeRobotDataset",
    "build_synthetic_dataset",
    "compute_position_bounds",
    "encode_image",
    "episode_scene_id",
    "frame_to_world_state",
    "frames_to_world_states",
    "load_world_states",
    "offline_image_descriptor",
    "open_lerobot_dataset",
    "timestamp_ms_from_frame",
]
