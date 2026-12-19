"""MuJoCo multi-room mobile robot benchmark suite for LOCI 4D spatial memory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .env import EnvConfig, MultiRoomRobotEnv
from .scene import (
    OBJECT_SPECS,
    PATROL_CHANGES,
    PATROL_LAYOUTS,
    PATROL_WAYPOINTS,
    ROOM_BOUNDS,
)

if TYPE_CHECKING:
    from .embeddings import LociSpatialMemory, extract_visual_embedding

__all__ = [
    "EnvConfig",
    "LociSpatialMemory",
    "MultiRoomRobotEnv",
    "OBJECT_SPECS",
    "PATROL_CHANGES",
    "PATROL_LAYOUTS",
    "PATROL_WAYPOINTS",
    "ROOM_BOUNDS",
    "extract_visual_embedding",
]


def __getattr__(name: str) -> Any:
    """Lazily re-export embedding helpers so env imports work standalone."""
    if name in ("extract_visual_embedding", "LociSpatialMemory"):
        from . import embeddings

        return getattr(embeddings, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
