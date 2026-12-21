"""Tests for the optional Foxglove / MCAP importer and ``loci import-mcap``.

Fixtures are synthetic ``.mcap`` files written with the ``mcap`` package.
No recordings are downloaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loci import LocalLociClient
from loci import cli as loci_cli
from loci.integrations.mcap import (
    INSTALL_HINT,
    DecodedMcapMessage,
    McapFrame,
    PoseSample,
    default_descriptor,
    extract_xyz,
    import_mcap,
    nearest_pose,
    require_mcap,
)

pytest.importorskip("mcap")

T0_MS = 1_700_000_000_000
DIM = 4


def _ms_to_ns(timestamp_ms: int) -> int:
    return int(timestamp_ms) * 1_000_000


def _basis(index: int, dim: int = DIM) -> list[float]:
    vector = [0.0] * dim
    vector[index] = 1.0
    return vector


def _write_mcap(
    path: Path,
    messages: list[tuple[str, int, dict[str, Any] | bytes, str]],
) -> Path:
    """Write ``(topic, timestamp_ms, payload, schema_name)`` rows to ``path``."""
    from mcap.writer import Writer

    schemas: dict[str, int] = {}
    channels: dict[str, int] = {}
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        for topic, timestamp_ms, payload, schema_name in messages:
            if schema_name not in schemas:
                schemas[schema_name] = writer.register_schema(
                    name=schema_name,
                    encoding="jsonschema",
                    data=b"{}",
                )
            if topic not in channels:
                encoding = "json" if isinstance(payload, dict) else "raw"
                channels[topic] = writer.register_channel(
                    schema_id=schemas[schema_name],
                    topic=topic,
                    message_encoding=encoding,
                )
            data = json.dumps(payload).encode("utf-8") if isinstance(payload, dict) else payload
            stamp = _ms_to_ns(timestamp_ms)
            writer.add_message(
                channel_id=channels[topic],
                log_time=stamp,
                data=data,
                publish_time=stamp,
            )
        writer.finish()
    return path


def _foxglove_pose(x: float, y: float, z: float) -> dict[str, Any]:
    return {
        "timestamp": {"sec": 0, "nsec": 0},
        "frame_id": "map",
        "pose": {
            "position": {"x": x, "y": y, "z": z},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
    }


def _ros_odometry(x: float, y: float, z: float) -> dict[str, Any]:
    return {
        "header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": "odom"},
        "child_frame_id": "base_link",
        "pose": {
            "pose": {
                "position": {"x": x, "y": y, "z": z},
                "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            }
        },
    }


def _embedding_frame(vector: list[float], label: str) -> dict[str, Any]:
    return {"label": label, "embedding": vector, "frame_id": "camera"}


def _patrol_messages() -> list[tuple[str, int, dict[str, Any] | bytes, str]]:
    return [
        ("/robot/pose", T0_MS, _foxglove_pose(0.0, 0.0, 0.0), "foxglove.PoseInFrame"),
        (
            "/camera/embedding",
            T0_MS + 10,
            _embedding_frame(_basis(0), "mug"),
            "loci.Embedding",
        ),
        ("/odom", T0_MS + 100, _ros_odometry(10.0, 0.0, 0.0), "nav_msgs/Odometry"),
        (
            "/camera/embedding",
            T0_MS + 90,
            _embedding_frame(_basis(1), "desk_chair"),
            "loci.Embedding",
        ),
        ("/robot/pose", T0_MS + 200, _foxglove_pose(10.0, 4.0, 2.0), "foxglove.PoseInFrame"),
        (
            "/camera/embedding",
            T0_MS + 180,
            _embedding_frame(_basis(0), "mug"),
            "loci.Embedding",
        ),
    ]


class ColorEncoder:
    """Tiny stub matching the vision encoder protocol."""

    dim = DIM
    name = "stub:color"

    def encode_image(self, image: Any) -> np.ndarray:
        array = np.asarray(image, dtype=np.float32)
        if array.ndim == 3:
            mean = array.reshape(-1, array.shape[-1]).mean(axis=0)
            rgb = np.zeros(3, dtype=np.float32)
            rgb[: min(3, mean.size)] = mean[:3] / 255.0
        else:
            rgb = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        vector = np.zeros(self.dim, dtype=np.float32)
        vector[:3] = rgb[:3]
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        return vector


class TestLazyImport:
    def test_require_mcap_error_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "mcap", None)
        with pytest.raises(ImportError, match=r'pip install "loci-stdb\[mcap\]"') as excinfo:
            require_mcap()
        assert INSTALL_HINT in str(excinfo.value)

    def test_importing_module_does_not_import_mcap(self) -> None:
        sys.modules.pop("mcap", None)
        sys.modules.pop("mcap.reader", None)
        import loci.integrations.mcap as mcap_mod

        assert "mcap.reader" not in sys.modules
        assert mcap_mod.import_mcap is import_mcap


class TestExtractors:
    def test_foxglove_and_ros_pose_payloads(self) -> None:
        assert extract_xyz(_foxglove_pose(1.5, 2.5, 3.5)) == (1.5, 2.5, 3.5)
        assert extract_xyz(_ros_odometry(4.0, 5.0, 6.0)) == (4.0, 5.0, 6.0)
        assert extract_xyz({"x": 0.1, "y": 0.2, "z": 0.3}) == (0.1, 0.2, 0.3)
        assert extract_xyz({"translation": {"x": 7.0, "y": 8.0, "z": 9.0}}) == (7.0, 8.0, 9.0)

    def test_nearest_pose_alignment(self) -> None:
        poses = [
            PoseSample(timestamp_ms=1000, xyz=(0.0, 0.0, 0.0), topic="/pose"),
            PoseSample(timestamp_ms=2000, xyz=(1.0, 0.0, 0.0), topic="/pose"),
            PoseSample(timestamp_ms=3000, xyz=(2.0, 0.0, 0.0), topic="/pose"),
        ]
        assert nearest_pose(poses, 1100) is poses[0]
        assert nearest_pose(poses, 1600) is poses[1]
        assert nearest_pose(poses, 2400) is poses[1]
        assert nearest_pose(poses, 2900) is poses[2]
        # Ties prefer the earlier pose.
        assert nearest_pose(poses, 1500) is poses[0]

    def test_default_descriptor_is_deterministic(self) -> None:
        first = default_descriptor(b"frame-a", dim=8)
        second = default_descriptor(b"frame-a", dim=8)
        other = default_descriptor(b"frame-b", dim=8)
        assert first == second
        assert first != other
        assert len(first) == 8


class TestMcapImport:
    def test_import_aligns_normalizes_and_stores_raw_metres(self, tmp_path: Path) -> None:
        recording = _write_mcap(tmp_path / "patrol.mcap", _patrol_messages())
        client, summary, states = import_mcap(recording, vector_size=DIM)

        assert summary.frames_ingested == 3
        assert summary.poses_seen == 3
        assert len(states) == 3
        assert [state.timestamp_ms for state in states] == [T0_MS + 10, T0_MS + 90, T0_MS + 180]
        # Frame at +10 ms aligns to pose at T0 (0, 0, 0).
        assert states[0].metadata["xyz_m"] == [0.0, 0.0, 0.0]
        assert states[0].metadata["pose_timestamp_ms"] == T0_MS
        # Frame at +90 ms is closer to odom at +100 ms (10, 0, 0).
        assert states[1].metadata["xyz_m"] == [10.0, 0.0, 0.0]
        assert states[1].metadata["dt_ms"] == 10
        # Frame at +180 ms is closer to pose at +200 ms (10, 4, 2).
        assert states[2].metadata["xyz_m"] == [10.0, 4.0, 2.0]
        for state in states:
            assert 0.0 <= state.x <= 1.0
            assert 0.0 <= state.y <= 1.0
            assert 0.0 <= state.z <= 1.0
            assert "xyz_world" in state.metadata
        # Auto-fit maps the metre-space corners toward the unit cube.
        assert states[0].x < states[1].x
        assert states[1].y < states[2].y
        recalled = client.query(vector=_basis(0), limit=2)
        labels = {hit.metadata.get("label") for hit in recalled}
        assert "mug" in labels

    def test_explicit_world_bounds(self, tmp_path: Path) -> None:
        recording = _write_mcap(tmp_path / "bounds.mcap", _patrol_messages())
        bounds = ((0.0, 10.0), (0.0, 4.0), (0.0, 2.0))
        _client, summary, states = import_mcap(
            recording,
            world_bounds=bounds,
            vector_size=DIM,
        )
        assert summary.world_bounds == bounds
        assert states[0].x == pytest.approx(0.0)
        assert states[0].y == pytest.approx(0.0)
        assert states[1].x == pytest.approx(1.0)
        assert states[2].x == pytest.approx(1.0)
        assert states[2].y == pytest.approx(1.0)
        assert states[2].z == pytest.approx(1.0)
        assert states[2].metadata["xyz_m"] == [10.0, 4.0, 2.0]

    def test_max_dt_skips_unaligned_frames(self, tmp_path: Path) -> None:
        recording = _write_mcap(
            tmp_path / "gap.mcap",
            [
                ("/pose", T0_MS, {"x": 0.2, "y": 0.3, "z": 0.4}, "geometry_msgs/Pose"),
                (
                    "/camera/embedding",
                    T0_MS + 5,
                    _embedding_frame(_basis(0), "near"),
                    "loci.Embedding",
                ),
                (
                    "/camera/embedding",
                    T0_MS + 500,
                    _embedding_frame(_basis(1), "far"),
                    "loci.Embedding",
                ),
            ],
        )
        _client, summary, states = import_mcap(
            recording,
            max_dt_ms=20,
            vector_size=DIM,
        )
        assert summary.frames_ingested == 1
        assert summary.skipped_unaligned == 1
        assert states[0].metadata["label"] == "near"

    def test_custom_extractors_and_existing_client(self, tmp_path: Path) -> None:
        recording = _write_mcap(
            tmp_path / "custom.mcap",
            [
                ("/custom/pose", T0_MS, {"robot": [0.25, 0.5, 0.75]}, "custom.Pose"),
                (
                    "/custom/frame",
                    T0_MS,
                    {"pixels": "abc", "tag": "box"},
                    "custom.Frame",
                ),
            ],
        )

        def pose_extractor(message: DecodedMcapMessage) -> tuple[float, float, float] | None:
            payload = message.payload
            if isinstance(payload, dict) and "robot" in payload:
                xyz = payload["robot"]
                return (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            return None

        def frame_extractor(message: DecodedMcapMessage) -> McapFrame | None:
            payload = message.payload
            if not isinstance(payload, dict):
                return None
            return McapFrame(
                timestamp_ms=message.timestamp_ms,
                topic=message.topic,
                payload=payload,
                raw=message.data,
                vector=_basis(2),
                label=str(payload.get("tag") or ""),
                metadata={"label": str(payload.get("tag") or "")},
            )

        client = LocalLociClient(vector_size=DIM, decay_lambda=0.0)
        memory, summary, states = import_mcap(
            recording,
            client,
            pose_topics=["/custom/pose"],
            frame_topics=["/custom/frame"],
            pose_extractor=pose_extractor,
            frame_extractor=frame_extractor,
        )
        assert memory is client
        assert summary.frames_ingested == 1
        assert states[0].x == pytest.approx(0.25)
        assert states[0].metadata["label"] == "box"
        hit = client.query(vector=_basis(2), limit=1)[0]
        assert hit.metadata["label"] == "box"

    def test_vision_embedder_encodes_raw_image(self, tmp_path: Path) -> None:
        width, height = 2, 2
        rgb = bytes([255, 0, 0] * (width * height))
        recording = _write_mcap(
            tmp_path / "image.mcap",
            [
                ("/pose", T0_MS, _foxglove_pose(0.1, 0.2, 0.3), "foxglove.PoseInFrame"),
                (
                    "/camera/image",
                    T0_MS,
                    {
                        "frame_id": "camera",
                        "width": width,
                        "height": height,
                        "encoding": "rgb8",
                        "step": width * 3,
                        "data": list(rgb),
                    },
                    "foxglove.RawImage",
                ),
            ],
        )
        encoder = ColorEncoder()
        _client, summary, states = import_mcap(
            recording,
            embedder=encoder,
            vector_size=DIM,
        )
        assert summary.frames_ingested == 1
        image = np.frombuffer(rgb, dtype=np.uint8).reshape(height, width, 3)
        expected = encoder.encode_image(image)
        assert states[0].vector == pytest.approx([float(v) for v in expected.tolist()], abs=1e-5)
        assert states[0].metadata["encoder"] == "stub:color"
        assert states[0].x == pytest.approx(0.1)

    def test_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError, match="recording not found"):
            import_mcap("does-not-exist.mcap")


class TestImportMcapCli:
    def test_cli_text_and_json(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        recording = _write_mcap(tmp_path / "patrol.mcap", _patrol_messages())
        loci_cli.main(["import-mcap", str(recording), "--vector-size", str(DIM)])
        text = capsys.readouterr().out
        assert "LOCI import-mcap" in text
        assert "frames ingested:    3" in text
        assert "poses seen:         3" in text

        loci_cli.main(
            [
                "import-mcap",
                str(recording),
                "--json",
                "--max-frames",
                "2",
                "--vector-size",
                str(DIM),
                "--world-bounds",
                "0,10,0,4,0,2",
            ]
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["frames_ingested"] == 2
        assert payload["world_bounds"] == [[0.0, 10.0], [0.0, 4.0], [0.0, 2.0]]

    def test_cli_missing_file(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            loci_cli.main(["import-mcap", "does-not-exist.mcap"])
        assert excinfo.value.code == 1
        assert "recording not found" in capsys.readouterr().err

    def test_cli_help_lists_import_mcap(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            loci_cli.main(["--help"])
        assert excinfo.value.code == 0
        assert "import-mcap" in capsys.readouterr().out
