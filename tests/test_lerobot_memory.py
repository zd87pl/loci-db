"""Unit tests for the LeRobot → LOCI loader and policy-memory example.

All fixtures are synthetic LeRobot-shaped samples. Nothing here downloads a
Hub dataset or imports the optional ``lerobot`` package.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from examples.lerobot_memory.embeddings import (
    DESCRIPTOR_DIM,
    encode_image,
    offline_image_descriptor,
    rgb_hwc,
)
from examples.lerobot_memory.fixture import (
    DEFAULT_FPS,
    SyntheticLeRobotDataset,
    build_no_position_dataset,
    build_planar_dataset,
    build_synthetic_dataset,
    make_sample,
)
from examples.lerobot_memory.loader import (
    FALLBACK_SOURCE,
    compute_position_bounds,
    episode_scene_id,
    frame_to_world_state,
    load_world_states,
    open_lerobot_dataset,
    timestamp_ms_from_frame,
)
from examples.lerobot_memory.policy_memory import run_policy_memory
from loci import LocalLociClient
from loci.schema import WorldState

ROOT = Path(__file__).resolve().parents[1]


class _FakeTensor:
    """Stand-in for a torch tensor so tests stay torch-free."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array

    def item(self) -> int | float:
        return self._array.reshape(-1)[0].item()


def test_timestamp_ms_from_frame_index_and_fps() -> None:
    assert timestamp_ms_from_frame(0, 10) == 0
    assert timestamp_ms_from_frame(1, 10) == 100
    assert timestamp_ms_from_frame(5, 10) == 500
    assert timestamp_ms_from_frame(3, 30) == 100
    with pytest.raises(ValueError, match="fps"):
        timestamp_ms_from_frame(0, 0)


def test_episode_scene_id() -> None:
    assert episode_scene_id(2) == "episode_2"
    assert episode_scene_id(2, dataset_id="lerobot/pusht") == "lerobot/pusht/episode_2"


def test_offline_descriptor_is_deterministic_and_unit_norm() -> None:
    image = np.zeros((3, 8, 8), dtype=np.uint8)
    image[0] = 200
    first = offline_image_descriptor(image)
    second = offline_image_descriptor(image)
    assert first.shape == (DESCRIPTOR_DIM,)
    np.testing.assert_allclose(first, second)
    assert pytest.approx(float(np.linalg.norm(first)), abs=1e-5) == 1.0
    hwc = rgb_hwc(image)
    assert hwc.shape == (8, 8, 3)
    np.testing.assert_allclose(offline_image_descriptor(hwc), first)


def test_frame_to_world_state_maps_lerobot_fields() -> None:
    dataset = build_synthetic_dataset()
    sample = dataset[0]
    bounds = compute_position_bounds(list(dataset))
    state = frame_to_world_state(
        sample,
        fps=dataset.fps,
        bounds=bounds,
        dataset_id=dataset.repo_id,
    )

    assert isinstance(state, WorldState)
    assert len(state.vector) == DESCRIPTOR_DIM
    assert 0.0 <= state.x <= 1.0
    assert 0.0 <= state.y <= 1.0
    assert 0.0 <= state.z <= 1.0
    assert state.timestamp_ms == timestamp_ms_from_frame(0, DEFAULT_FPS)
    assert state.scene_id == episode_scene_id(0, dataset_id=dataset.repo_id)
    assert state.scale_level == "frame"
    assert state.metadata["episode_index"] == 0
    assert state.metadata["frame_index"] == 0
    assert state.metadata["fps"] == DEFAULT_FPS
    assert state.metadata["raw_position"] == pytest.approx([0.10, -0.20, 0.30])
    assert state.metadata["position_source"] == "state_xyz"
    assert state.metadata["image_key"] == "observation.image"
    # Raw robot coordinates sit outside [0, 1]; normalised xyz must still fit.
    assert state.metadata["raw_position"][1] < 0.0


def test_later_frame_timestamp_uses_index_and_fps() -> None:
    dataset = build_synthetic_dataset()
    sample = dataset[2]
    bounds = compute_position_bounds(list(dataset))
    state = frame_to_world_state(sample, fps=dataset.fps, bounds=bounds)
    assert sample["frame_index"] == 2
    assert state.timestamp_ms == 200
    assert state.scene_id.endswith("episode_0")


def test_chw_and_fake_tensor_samples_convert() -> None:
    image = np.zeros((3, 6, 6), dtype=np.uint8)
    image[1] = 180
    sample = make_sample(
        episode_index=4,
        frame_index=3,
        index=3,
        image=_FakeTensor(image),
        state=(0.2, 0.4, 0.6),
        fps=20,
    )
    sample["episode_index"] = _FakeTensor(np.asarray(4))
    sample["frame_index"] = _FakeTensor(np.asarray(3))
    state = frame_to_world_state(sample, fps=20.0)
    assert state.timestamp_ms == 150
    assert state.scene_id == "episode_4"
    assert state.metadata["raw_position"] == pytest.approx([0.2, 0.4, 0.6])
    np.testing.assert_allclose(state.vector, encode_image(image).tolist(), atol=1e-6)


def test_planar_state_fallback_sets_z_to_half() -> None:
    dataset = build_planar_dataset()
    states = load_world_states(dataset)
    assert len(states) == 3
    for state in states:
        assert 0.0 <= state.x <= 1.0
        assert 0.0 <= state.y <= 1.0
        assert state.z == 0.5
        assert state.metadata["position_source"] == "planar_xy"
        assert "2-D" in state.metadata["position_fallback"]
        assert len(state.metadata["raw_position"]) == 3
        assert state.metadata["raw_position"][2] is None


def test_missing_position_uses_cube_centre_fallback() -> None:
    dataset = build_no_position_dataset()
    states = load_world_states(dataset)
    assert len(states) == 2
    for i, state in enumerate(states):
        assert (state.x, state.y, state.z) == (0.5, 0.5, 0.5)
        assert state.metadata["position_source"] == FALLBACK_SOURCE
        assert "centre" in state.metadata["position_fallback"]
        assert state.timestamp_ms == timestamp_ms_from_frame(i, dataset.fps)
        assert state.scene_id.endswith("episode_0")


def test_load_world_states_covers_every_episode() -> None:
    dataset = build_synthetic_dataset(frames_per_episode=4)
    states = load_world_states(dataset)
    assert len(states) == 12
    scenes = {state.scene_id for state in states}
    assert scenes == {
        f"{dataset.repo_id}/episode_0",
        f"{dataset.repo_id}/episode_1",
        f"{dataset.repo_id}/episode_2",
    }
    episode0 = [state for state in states if state.scene_id.endswith("episode_0")]
    assert [state.timestamp_ms for state in episode0] == [0, 100, 200, 300]


def test_insert_batch_and_get_trajectory_replays_episode() -> None:
    dataset = build_synthetic_dataset()
    states = load_world_states(dataset)
    memory = [state for state in states if not state.scene_id.endswith("episode_2")]
    client = LocalLociClient(vector_size=DESCRIPTOR_DIM, decay_lambda=0.0)
    ids = client.insert_batch(memory)
    assert len(ids) == len(memory)

    traj = client.get_trajectory(ids[0], steps_back=0, steps_forward=10)
    assert traj
    assert all(item.scene_id == memory[0].scene_id for item in traj)
    assert [item.timestamp_ms for item in traj] == [
        item.timestamp_ms for item in memory[: len(traj)]
    ]
    assert traj[0].metadata["raw_position"] == memory[0].metadata["raw_position"]


def test_query_scored_and_predict_and_retrieve_on_holdout() -> None:
    dataset = build_synthetic_dataset()
    summary = run_policy_memory(dataset=dataset, probe_count=2, query_limit=3)
    assert summary["inserted"] == 8
    assert summary["holdout"] == 4
    assert summary["trajectory_len"] >= 1
    assert summary["probes"]
    first = summary["probes"][0]
    assert first["top_matches"]
    match = first["top_matches"][0]
    assert "episode_index" in match
    assert "timestamp_ms" in match
    assert "score" in match
    # Held-out episode 2 revisits the episode-0 workspace / red frames.
    assert match["episode_index"] == 0
    assert 0.0 <= first["novelty"] <= 1.0


def test_policy_memory_script_runs_offline() -> None:
    script = ROOT / "examples" / "lerobot_memory" / "policy_memory.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    out = proc.stdout
    assert "insert_batch" in out
    assert "query_scored" in out
    assert "predict_and_retrieve" in out
    assert "novelty=" in out
    assert "episode=" in out
    assert "get_trajectory" in out


def test_open_lerobot_dataset_requires_optional_package() -> None:
    try:
        import lerobot  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="lerobot"):
            open_lerobot_dataset("lerobot/pusht", episodes=[0])
    else:
        pytest.skip("lerobot is installed; skip the missing-extra assertion")


def test_synthetic_dataset_protocol() -> None:
    dataset = build_synthetic_dataset()
    assert isinstance(dataset, SyntheticLeRobotDataset)
    assert len(dataset) == 12
    assert dataset.fps == DEFAULT_FPS
    sample = dataset[0]
    assert sample["observation.image"].shape[0] == 3
    assert sample["observation.state"].shape == (3,)
