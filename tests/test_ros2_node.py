"""Unit tests for the ROS 2 LOCI memory glue (no rclpy required)."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from examples.ros2_node.descriptor import OfflineDescriptorEncoder, make_encoder
from examples.ros2_node.glue import (
    LociRosMemory,
    decode_image_buffer,
    normalize_xyz,
    observation_to_world_state,
    pose_from_odometry,
    pose_from_transform,
    stamp_to_ms,
)
from loci.encoders.base import BaseVisualEncoder
from loci.retrieval.predict import PredictRetrieveResult

ROOT = Path(__file__).resolve().parents[1]
T0 = 1_700_000_000_000
EXTENTS = ((-10.0, 10.0), (-10.0, 10.0), (0.0, 3.0))


def _solid(color: tuple[int, int, int], size: int = 16) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


class _StubEncoder(BaseVisualEncoder):
    """Tiny stand-in for an optional ``loci[vision]`` encoder."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
        self._name = "stub:vision"

    def encode_image(self, image: Any) -> np.ndarray:
        rgb = np.asarray(image, dtype=np.float32)
        mean = rgb.reshape(-1, rgb.shape[-1]).mean(axis=0) / 255.0
        padded = np.zeros(self._dim, dtype=np.float32)
        padded[: min(3, self._dim)] = mean[: min(3, self._dim)]
        norm = float(np.linalg.norm(padded))
        if norm <= 1e-12:
            padded[0] = 1.0
            return padded
        return (padded / norm).astype(np.float32)


def test_stamp_to_ms_uses_message_stamp() -> None:
    assert stamp_to_ms(1_700_000_000, 250_000_000) == 1_700_000_000_250
    with pytest.raises(ValueError, match="non-negative"):
        stamp_to_ms(-1, 0)


def test_normalize_xyz_clamps_to_unit_cube() -> None:
    nx, ny, nz = normalize_xyz(0.0, 0.0, 1.5, EXTENTS)
    assert nx == pytest.approx(0.5)
    assert ny == pytest.approx(0.5)
    assert nz == pytest.approx(0.5)
    assert normalize_xyz(-50.0, 50.0, -1.0, EXTENTS) == (0.0, 1.0, 0.0)


def test_decode_rgb8_and_bgr8_round_trip() -> None:
    rgb = _solid((10, 20, 30), size=4)
    decoded = decode_image_buffer(4, 4, "rgb8", rgb.tobytes(), step=12)
    np.testing.assert_array_equal(decoded, rgb)

    bgr = rgb[:, :, ::-1].copy()
    decoded_bgr = decode_image_buffer(4, 4, "bgr8", bgr.tobytes(), step=12)
    np.testing.assert_array_equal(decoded_bgr, rgb)

    padded = np.zeros((4, 16), dtype=np.uint8)
    packed = rgb.reshape(4, 12)
    padded[:, :12] = packed
    decoded_step = decode_image_buffer(4, 4, "rgb8", padded.tobytes(), step=16)
    np.testing.assert_array_equal(decoded_step, rgb)


def test_observation_to_world_state_normalizes_pose_and_keeps_metres() -> None:
    image = _solid((200, 10, 10))
    state = observation_to_world_state(
        (0.0, -5.0, 1.5),
        image,
        T0,
        extents=EXTENTS,
        metadata={"frame_id": "map"},
    )
    assert 0.0 <= state.x <= 1.0
    assert 0.0 <= state.y <= 1.0
    assert 0.0 <= state.z <= 1.0
    assert state.x == pytest.approx(0.5)
    assert state.y == pytest.approx(0.25)
    assert state.z == pytest.approx(0.5)
    assert state.timestamp_ms == T0
    assert state.metadata["x_m"] == 0.0
    assert state.metadata["y_m"] == -5.0
    assert state.metadata["z_m"] == 1.5
    assert state.metadata["frame_id"] == "map"
    assert state.metadata["encoder"] == "offline:mujoco-descriptor"
    assert len(state.vector) == OfflineDescriptorEncoder().dim


def test_offline_descriptor_is_deterministic() -> None:
    encoder = OfflineDescriptorEncoder()
    image = _solid((12, 34, 56))
    first = encoder.encode_image(image)
    second = encoder.encode_image(image.copy())
    np.testing.assert_allclose(first, second)
    other = encoder.encode_image(_solid((200, 10, 10)))
    assert not np.allclose(first, other)


def test_pose_helpers_read_odometry_and_tf_shapes() -> None:
    odom = SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=1_700_000_000, nanosec=5_000_000),
            frame_id="odom",
        ),
        pose=SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=1.0, y=2.0, z=0.3))),
    )
    xyz, t_ms, frame = pose_from_odometry(odom)
    assert xyz == (1.0, 2.0, 0.3)
    assert t_ms == 1_700_000_000_005
    assert frame == "odom"

    transform = SimpleNamespace(
        transform=SimpleNamespace(translation=SimpleNamespace(x=0.4, y=-0.2, z=0.1))
    )
    stamp = SimpleNamespace(sec=10, nanosec=0)
    xyz_tf, t_tf, frame_tf = pose_from_transform(transform, stamp, "map")
    assert xyz_tf == (0.4, -0.2, 0.1)
    assert t_tf == 10_000
    assert frame_tf == "map"


def test_insert_recall_honours_spatial_bounds_and_time_window() -> None:
    memory = LociRosMemory(extents=EXTENTS)
    red = _solid((220, 20, 20))
    blue = _solid((20, 20, 220))
    memory.insert_observation((-8.0, 0.0, 0.4), red, T0, metadata={"label": "red"})
    memory.insert_observation((8.0, 0.0, 0.4), blue, T0 + 5_000, metadata={"label": "blue"})

    hits = memory.recall(
        image=red,
        spatial_bounds={"x_min": 0.0, "x_max": 0.3, "y_min": 0.0, "y_max": 1.0},
        time_window_ms=(T0 - 10, T0 + 10),
        limit=5,
    )
    assert hits
    assert all(hit.metadata["label"] == "red" for hit in hits)
    assert all(hit.timestamp_ms == T0 for hit in hits)

    scored = memory.recall(image=blue, scored=True, limit=1)
    assert scored
    assert scored[0].state.metadata["label"] == "blue"
    assert scored[0].score > 0.0


def test_insert_batch_stores_every_observation() -> None:
    memory = LociRosMemory(extents=EXTENTS)
    ids = memory.insert_observations(
        [
            ((-2.0, 0.5, 0.4), _solid((200, 10, 10)), T0, {"step": 0}),
            ((-1.2, 0.5, 0.4), _solid((10, 200, 10)), T0 + 200, {"step": 1}),
        ]
    )
    assert len(ids) == 2
    hits = memory.recall(image=_solid((200, 10, 10)), limit=10)
    assert len(hits) == 2


def test_novelty_drops_when_the_same_view_is_revisited() -> None:
    memory = LociRosMemory(extents=EXTENTS)
    image = _solid((210, 30, 30))
    first = memory.observe((-2.0, 0.5, 0.4), image, T0)
    assert first["novelty"] == pytest.approx(1.0)

    memory.observe((-1.2, 0.5, 0.4), _solid((30, 180, 40)), T0 + 200)
    revisit = memory.novelty((-2.0, 0.5, 0.4), image, T0 + 400)
    assert isinstance(revisit, PredictRetrieveResult)
    assert revisit.prediction_novelty < first["novelty"]
    assert revisit.prediction_novelty < 0.2


def test_optional_encoder_injection_changes_vector_size() -> None:
    memory = LociRosMemory(encoder=_StubEncoder(dim=8), extents=EXTENTS)
    state_id, state = memory.insert_observation((0.0, 0.0, 0.5), _solid((9, 8, 7)), T0)
    assert state_id
    assert len(state.vector) == 8
    assert state.metadata["encoder"] == "stub:vision"
    hits = memory.recall(image=_solid((9, 8, 7)), limit=1)
    assert hits[0].id == state_id


def test_make_encoder_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown encoder"):
        make_encoder("not-a-real-encoder")
    encoder = make_encoder("offline")
    assert encoder.dim == OfflineDescriptorEncoder().dim


def test_glue_and_node_import_without_rclpy() -> None:
    glue = importlib.import_module("examples.ros2_node.glue")
    node = importlib.import_module("examples.ros2_node.node")
    demo = importlib.import_module("examples.ros2_node.demo")
    assert glue.LociRosMemory is LociRosMemory
    assert callable(node.main)
    assert callable(demo.run_offline)
    assert "rclpy" not in sys.modules


def test_offline_demo_runs_without_ros() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "ros2_node" / "demo.py")],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "offline replay" in proc.stdout
    assert "novelty=" in proc.stdout
    assert "recall" in proc.stdout
