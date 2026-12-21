"""Tests for the optional Rerun Viewer bridge and ``loci replay``.

These tests run without ``rerun-sdk`` installed: logging goes through an
injected recorder, and ``.rrd`` fixtures are synthetic JSON recordings plus a
pluggable frame extractor.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

from loci import LocalLociClient, Loci, SpatialDiffResult, WorldState
from loci import cli as loci_cli
from loci.integrations.rerun import (
    INSTALL_HINT,
    LociRerunBridge,
    RerunBridge,
    RrdFrame,
    attach_rerun_logging,
    extract_rrd_frames,
    ingest_rrd,
    replay_rrd,
    require_rerun,
)
from loci.retrieval.predict import PredictRetrieveResult
from loci.sdk import NoveltyResult
from loci.temporal.anchors import AnchorMemory, AnchorPolicy
from loci.vlm_wakeup import GateDecision

DIM = 4
T0 = 1_700_000_000_000


def _basis(index: int, dim: int = DIM) -> list[float]:
    vector = [0.0] * dim
    vector[index] = 1.0
    return vector


def _state(
    x: float,
    y: float,
    z: float,
    t: int,
    *,
    label: str,
    vector: list[float] | None = None,
) -> WorldState:
    return WorldState(
        x=x,
        y=y,
        z=z,
        timestamp_ms=t,
        vector=vector if vector is not None else _basis(0),
        scene_id="room",
        metadata={"label": label},
    )


class FakeRecorder:
    """In-memory stand-in for the Rerun logging backend."""

    def __init__(self) -> None:
        self.times: list[dict[str, int | None]] = []
        self.points: list[tuple[str, list[Any], list[str] | None]] = []
        self.lines: list[tuple[str, list[Any]]] = []
        self.scalars: list[tuple[str, float]] = []
        self.texts: list[tuple[str, str]] = []

    def set_time(self, *, timestamp_ms: int, frame: int | None) -> None:
        self.times.append({"timestamp_ms": timestamp_ms, "frame": frame})

    def log_points(
        self,
        entity_path: str,
        positions: list[Any],
        *,
        labels: list[str] | None = None,
        colors: list[Any] | None = None,
    ) -> None:
        self.points.append((entity_path, list(positions), None if labels is None else list(labels)))

    def log_line_strip(self, entity_path: str, positions: list[Any]) -> None:
        self.lines.append((entity_path, list(positions)))

    def log_scalar(self, entity_path: str, value: float) -> None:
        self.scalars.append((entity_path, float(value)))

    def log_text(self, entity_path: str, text: str) -> None:
        self.texts.append((entity_path, text))

    def paths(self) -> set[str]:
        found = {path for path, *_ in self.points}
        found.update(path for path, _ in self.lines)
        found.update(path for path, _ in self.scalars)
        return found


def _write_json_rrd(path: Path, frames: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"frames": frames}), encoding="utf-8")
    return path


def _patrol_frames() -> list[dict[str, Any]]:
    return [
        {
            "timestamp_ms": T0,
            "frame": 0,
            "entity_path": "loci/observations/points",
            "xyz": [0.22, 0.30, 0.45],
            "vector": _basis(0),
            "label": "mug",
        },
        {
            "timestamp_ms": T0 + 100,
            "frame": 1,
            "entity_path": "loci/observations/points",
            "xyz": [0.18, 0.20, 0.40],
            "vector": _basis(1),
            "label": "desk_chair",
        },
        {
            "timestamp_ms": T0 + 10_000,
            "frame": 2,
            "entity_path": "loci/observations/points",
            "xyz": [0.74, 0.62, 0.45],
            "vector": _basis(0),
            "label": "mug",
        },
        {
            "timestamp_ms": T0 + 10_100,
            "frame": 3,
            "entity_path": "robot/pose",
            "xyz": [0.50, 0.50, 0.10],
            "vector": _basis(2),
            "label": "robot",
        },
    ]


class TestLazyImport:
    def test_require_rerun_error_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "rerun", None)
        with pytest.raises(ImportError, match=r'pip install "loci-stdb\[rerun\]"') as excinfo:
            require_rerun()
        assert INSTALL_HINT in str(excinfo.value)

    def test_bridge_without_recorder_requires_rerun(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "rerun", None)
        with pytest.raises(ImportError, match=r"loci-stdb\[rerun\]"):
            RerunBridge()

    def test_importing_integrations_does_not_import_rerun(self) -> None:
        sys.modules.pop("rerun", None)
        import loci.integrations.rerun as rerun_mod

        assert "rerun" not in sys.modules
        assert rerun_mod.RerunBridge is RerunBridge


class TestRerunBridgeLogging:
    def test_alias_and_entity_paths(self) -> None:
        recorder = FakeRecorder()
        bridge = RerunBridge(recorder=recorder)
        assert LociRerunBridge is RerunBridge
        assert bridge.paths["observations"] == "loci/observations/points"
        assert bridge.paths["trajectory"] == "loci/trajectory"
        assert bridge.paths["anchors"] == "loci/anchors"
        assert bridge.paths["novelty"] == "loci/novelty/score"
        assert bridge.paths["vlm_gate"] == "loci/vlm_gate/triggered"
        assert bridge.paths["diffs_changed"] == "loci/diffs/changed"
        assert bridge.paths["diffs_relocated"] == "loci/diffs/relocated"

    def test_log_observation_and_trajectory(self) -> None:
        recorder = FakeRecorder()
        bridge = RerunBridge(recorder=recorder, entity_prefix="loci")
        first = _state(0.22, 0.30, 0.45, T0, label="mug")
        second = _state(0.74, 0.62, 0.45, T0 + 1000, label="mug")
        bridge.observe(first)
        bridge.log_observation(second, novelty=0.91)

        assert recorder.times[0] == {"timestamp_ms": T0, "frame": 0}
        assert recorder.times[1]["timestamp_ms"] == T0 + 1000
        assert recorder.times[1]["frame"] == 1
        obs = [item for item in recorder.points if item[0] == "loci/observations/points"]
        assert obs[0][1] == [(0.22, 0.30, 0.45)]
        assert obs[0][2] == ["mug"]
        assert any(path == "loci/trajectory" for path, _ in recorder.lines)
        assert ("loci/novelty/score", 0.91) in recorder.scalars

    def test_log_novelty_from_predict_and_sdk_results(self) -> None:
        recorder = FakeRecorder()
        bridge = RerunBridge(recorder=recorder)
        predicted = PredictRetrieveResult(
            results=[_state(0.3, 0.3, 0.3, T0, label="hit")],
            prediction_novelty=0.77,
        )
        score = bridge.log_novelty(predicted, frame=4)
        assert score == pytest.approx(0.77)

        sdk = NoveltyResult(
            score=0.12,
            latency_ms=0.1,
            is_novel=False,
            threshold=0.5,
            best_cosine=0.88,
            nearest=None,
            matches=(),
            xyz=(0.2, 0.2, 0.2),
            timestamp_ms=T0 + 5,
            radius=0.08,
        )
        bridge.log_novelty(sdk)
        scalars = [value for path, value in recorder.scalars if path == "loci/novelty/score"]
        assert scalars == [pytest.approx(0.77), pytest.approx(0.12)]

    def test_log_vlm_gate(self) -> None:
        recorder = FakeRecorder()
        bridge = RerunBridge(recorder=recorder)
        decision = GateDecision(
            triggered=True,
            reason="triggered",
            novelty_score=0.84,
            latency_ms=0.2,
            xyz=(0.4, 0.5, 0.6),
            t=T0,
            frame_index=7,
            cell=(1, 2, 3),
            roi=None,
        )
        bridge.log_vlm_gate(decision)
        assert ("loci/vlm_gate/triggered", 1.0) in recorder.scalars
        assert ("loci/novelty/score", 0.84) in recorder.scalars
        assert recorder.times[-1]["frame"] == 7

    def test_log_anchors(self) -> None:
        recorder = FakeRecorder()
        bridge = RerunBridge(recorder=recorder)
        memory = AnchorMemory(
            AnchorPolicy(min_hits=1, min_persist_ms=0, forget_threshold=0.0, auto_consolidate=True)
        )
        memory.observe(_state(0.2, 0.3, 0.4, T0, label="mug", vector=_basis(0)))
        memory.consolidate(now_ms=T0)
        count = bridge.log_anchors(memory, timestamp_ms=T0, frame=0)
        assert count >= 1
        anchor_logs = [item for item in recorder.points if item[0] == "loci/anchors"]
        assert anchor_logs
        assert anchor_logs[-1][1]

    def test_log_spatial_diff_changed_and_relocated(self) -> None:
        client = LocalLociClient(vector_size=DIM, decay_lambda=0.0, spatial_resolution=4)
        client.insert(_state(0.22, 0.30, 0.45, T0, label="mug", vector=_basis(0)))
        client.insert(_state(0.18, 0.20, 0.40, T0, label="desk_chair", vector=_basis(1)))
        client.insert(_state(0.74, 0.62, 0.45, T0 + 10_000, label="mug", vector=_basis(0)))
        client.insert(_state(0.18, 0.20, 0.40, T0 + 10_000, label="desk_chair", vector=_basis(1)))
        diff = client.diff(T0, T0 + 10_000, threshold=0.1)
        assert isinstance(diff, SpatialDiffResult)

        recorder = FakeRecorder()
        bridge = RerunBridge(recorder=recorder)
        bridge.log_scene_diff(diff, timestamp_ms=T0 + 10_000, frame=2)
        assert any(path == "loci/diffs/changed" for path, *_ in recorder.points)
        relocated = [item for item in recorder.points if item[0] == "loci/diffs/relocated"]
        assert relocated
        labels = relocated[-1][2] or []
        assert "mug" in labels

    def test_log_client_dump_and_attach(self) -> None:
        client = LocalLociClient(vector_size=DIM, decay_lambda=0.0)
        recorder = FakeRecorder()
        attach_rerun_logging(client, recorder=recorder)
        client.insert(_state(0.1, 0.2, 0.3, T0, label="a", vector=_basis(0)))
        client.insert(_state(0.4, 0.5, 0.6, T0 + 50, label="b", vector=_basis(1)))
        assert len([item for item in recorder.points if item[0] == "loci/observations/points"]) == 2

        dump = FakeRecorder()
        dumped = RerunBridge(recorder=dump).log_client(client)
        assert dumped == 2
        assert "loci/observations/points" in dump.paths()
        assert "loci/trajectory" in dump.paths()

        memory = Loci(vector_size=DIM)
        memory.observe((0.2, 0.3, 0.4), t=T0, embedding=_basis(0), metadata={"label": "mug"})
        sdk_dump = FakeRecorder()
        assert RerunBridge(recorder=sdk_dump).log_client(memory) == 1

        hook_recorder = FakeRecorder()
        hook = RerunBridge(recorder=hook_recorder).callback()
        hook(_state(0.5, 0.5, 0.5, T0, label="hook"))
        assert hook_recorder.points


class TestRrdIngestion:
    def test_json_fixture_and_entity_prefix(self, tmp_path: Path) -> None:
        recording = _write_json_rrd(tmp_path / "patrol.rrd", _patrol_frames())
        frames = extract_rrd_frames(recording, entity_prefix="loci")
        assert [frame.label for frame in frames] == ["mug", "desk_chair", "mug"]
        limited = extract_rrd_frames(recording, max_frames=2)
        assert len(limited) == 2

    def test_pluggable_extractor(self, tmp_path: Path) -> None:
        recording = tmp_path / "custom.rrd"
        recording.write_bytes(b"RRF2not-json")

        def extractor(path: Path) -> list[RrdFrame]:
            assert path == recording
            return [
                RrdFrame(
                    timestamp_ms=T0,
                    frame=0,
                    xyz=(0.1, 0.2, 0.3),
                    vector=_basis(0),
                    entity_path="custom/points",
                    label="box",
                )
            ]

        frames = extract_rrd_frames(recording, frame_extractor=extractor)
        assert len(frames) == 1
        assert frames[0].label == "box"

    def test_ingest_detects_novelty_and_relocation(self, tmp_path: Path) -> None:
        recording = _write_json_rrd(tmp_path / "patrol.rrd", _patrol_frames()[:3])
        _client, summary, states = ingest_rrd(recording, novelty_threshold=0.5)
        assert summary.frames_ingested == 3
        assert len(states) == 3
        labels = [spike["label"] for spike in summary.novelty_spikes]
        assert "desk_chair" in labels
        assert any(item["label"] == "mug" for item in summary.relocations)
        assert summary.elapsed_ms >= 0.0

    def test_replay_writes_json_and_sqlite(self, tmp_path: Path) -> None:
        recording = _write_json_rrd(tmp_path / "patrol.rrd", _patrol_frames()[:3])
        json_out = tmp_path / "out.json"
        summary = replay_rrd(recording, output=json_out)
        payload = json.loads(json_out.read_text(encoding="utf-8"))
        assert payload["frames_ingested"] == 3
        assert summary.output_path == str(json_out)
        assert len(payload["states"]) == 3

        db_out = tmp_path / "out.sqlite"
        replay_rrd(recording, output=db_out)
        connection = sqlite3.connect(db_out)
        try:
            count = connection.execute("SELECT COUNT(*) FROM world_states").fetchone()[0]
            spikes = connection.execute("SELECT COUNT(*) FROM novelty_spikes").fetchone()[0]
        finally:
            connection.close()
        assert count == 3
        assert spikes >= 1

    def test_spawn_viewer_uses_injected_recorder(self, tmp_path: Path) -> None:
        recording = _write_json_rrd(tmp_path / "patrol.rrd", _patrol_frames()[:2])
        recorder = FakeRecorder()
        replay_rrd(recording, spawn_viewer=True, recorder=recorder)
        assert recorder.points
        assert recorder.times


class TestReplayCli:
    def test_cli_replay_text_and_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        recording = _write_json_rrd(tmp_path / "patrol.rrd", _patrol_frames()[:3])
        loci_cli.main(["replay", str(recording)])
        text = capsys.readouterr().out
        assert "LOCI replay" in text
        assert "frames ingested: 3" in text
        assert "novelty spikes:" in text
        assert "relocations:" in text

        out = tmp_path / "cli.json"
        loci_cli.main(
            ["replay", str(recording), "--output", str(out), "--json", "--max-frames", "2"]
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["frames_ingested"] == 2
        assert out.is_file()

    def test_cli_replay_missing_file(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            loci_cli.main(["replay", "does-not-exist.rrd"])
        assert excinfo.value.code == 1
        assert "recording not found" in capsys.readouterr().err

    def test_cli_help_lists_replay(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            loci_cli.main(["--help"])
        assert excinfo.value.code == 0
        assert "replay" in capsys.readouterr().out
