"""Tiny synthetic dataset shaped like LeRobot samples.

Used by the offline quickstart and by unit tests so nothing downloads a
Hub dataset. Each item is a dict with the keys a ``LeRobotDataset`` frame
exposes: camera image, robot state, episode / frame indices, timestamp.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

DEFAULT_FPS = 10
IMAGE_SIZE = 8


def _solid_image(color: tuple[int, int, int], size: int = IMAGE_SIZE) -> np.ndarray:
    frame = np.zeros((3, size, size), dtype=np.uint8)  # CHW, like LeRobot tensors
    frame[0, :, :] = color[0]
    frame[1, :, :] = color[1]
    frame[2, :, :] = color[2]
    return frame


def make_sample(
    *,
    episode_index: int,
    frame_index: int,
    index: int,
    image: np.ndarray | None,
    state: Sequence[float] | None,
    fps: float = DEFAULT_FPS,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one LeRobot-shaped sample dict."""
    sample: dict[str, Any] = {
        "episode_index": np.int64(episode_index),
        "frame_index": np.int64(frame_index),
        "index": np.int64(index),
        "timestamp": np.float32(frame_index / float(fps)),
        "next.done": False,
    }
    if image is not None:
        sample["observation.image"] = image
    if state is not None:
        sample["observation.state"] = np.asarray(state, dtype=np.float32)
    if extra:
        sample.update(extra)
    return sample


class SyntheticLeRobotDataset:
    """Minimal ``LeRobotDataset`` stand-in: ``len``, ``__getitem__``, ``fps``."""

    def __init__(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        fps: float = DEFAULT_FPS,
        repo_id: str = "synthetic/lerobot_memory",
    ) -> None:
        self._samples = list(samples)
        self.fps = float(fps)
        self.repo_id = repo_id
        if self._samples:
            self._samples[-1] = dict(self._samples[-1])
            self._samples[-1]["next.done"] = True

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._samples[index]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        yield from self._samples


def build_synthetic_dataset(
    *,
    fps: float = DEFAULT_FPS,
    frames_per_episode: int = 4,
) -> SyntheticLeRobotDataset:
    """Three short episodes: two stored in memory, one held out for queries.

    Episode 0 and the held-out episode 2 share a red workspace so retrieval
    can find a past match. Episode 1 is a green distractor. Positions are
    in a robot-like range outside ``[0, 1]`` so normalisation is exercised.
    """
    if frames_per_episode < 2:
        raise ValueError("frames_per_episode must be >= 2")

    palette = {
        0: (210, 36, 36),
        1: (36, 170, 64),
        2: (200, 48, 40),
    }
    samples: list[dict[str, Any]] = []
    index = 0
    for episode in (0, 1, 2):
        for frame in range(frames_per_episode):
            t = frame / max(frames_per_episode - 1, 1)
            if episode == 1:
                state = (-0.4 + 0.1 * t, 0.35, 0.20 + 0.05 * t)
            else:
                # Held-out episode 2 revisits the episode-0 workspace.
                state = (0.10 + 0.40 * t, -0.20 + 0.10 * t, 0.30 + 0.05 * t)
            samples.append(
                make_sample(
                    episode_index=episode,
                    frame_index=frame,
                    index=index,
                    image=_solid_image(palette[episode]),
                    state=state,
                    fps=fps,
                )
            )
            index += 1
    return SyntheticLeRobotDataset(samples, fps=fps)


def build_no_position_dataset(*, fps: float = DEFAULT_FPS) -> SyntheticLeRobotDataset:
    """Two frames with images but no robot state, for the documented fallback."""
    samples = [
        make_sample(
            episode_index=0,
            frame_index=i,
            index=i,
            image=_solid_image((80, 80, 200)),
            state=None,
            fps=fps,
        )
        for i in range(2)
    ]
    return SyntheticLeRobotDataset(samples, fps=fps, repo_id="synthetic/no_position")


def build_planar_dataset(*, fps: float = DEFAULT_FPS) -> SyntheticLeRobotDataset:
    """PushT-like 2-D ``observation.state`` (x, y) with no z / end-effector."""
    samples = [
        make_sample(
            episode_index=0,
            frame_index=i,
            index=i,
            image=_solid_image((30, 30, 180)),
            state=(50.0 + 10.0 * i, 80.0 + 5.0 * i),
            fps=fps,
        )
        for i in range(3)
    ]
    return SyntheticLeRobotDataset(samples, fps=fps, repo_id="synthetic/planar")
