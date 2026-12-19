"""Pure-Python tests for examples/humanoid_mug_demo (no Blender or ffmpeg required)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "examples" / "humanoid_mug_demo"
OUTPUT_DIR = DEMO_DIR / "output"

ALL_ROOMS = ("living_lounge", "kitchen_island", "home_office", "dining_nook")
EXPECTED_PAIRS = {(src, dst) for src in ALL_ROOMS for dst in ALL_ROOMS if src != dst}


def _load_demo_module(module_name: str, filename: str) -> Any:
    """Dynamically load a script module from examples/humanoid_mug_demo."""
    path = DEMO_DIR / filename
    if not path.exists():
        pytest.fail(f"Expected demo module missing: {path}")
    if str(DEMO_DIR) not in sys.path:
        sys.path.insert(0, str(DEMO_DIR))
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        pytest.fail(f"Failed to create import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bench_mod() -> Any:
    return _load_demo_module("humanoid_mug_loci_benchmark", "loci_benchmark.py")


@pytest.fixture(scope="module")
def compose_mod() -> Any:
    # compose_video.py renders charts with matplotlib, which CI does not install.
    pytest.importorskip("matplotlib")
    return _load_demo_module("humanoid_mug_compose_video", "compose_video.py")


@pytest.fixture(scope="module")
def benchmark_bundle(bench_mod: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = bench_mod.run_benchmark()
    if isinstance(raw, tuple):
        bench, featured_with_trace = raw
        return bench, featured_with_trace
    return raw, raw["featured"]


@pytest.fixture(scope="module")
def benchmark_result(benchmark_bundle: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    return benchmark_bundle[0]


@pytest.fixture(scope="module")
def trajectory_data(
    bench_mod: Any,
    benchmark_bundle: tuple[dict[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    _, featured_with_trace = benchmark_bundle
    traj: dict[str, Any] = bench_mod.build_trajectory(featured_with_trace)
    return traj


def _assert_finite_number(value: Any, label: str) -> float:
    assert isinstance(value, (int, float)), f"{label} is not numeric: {value!r}"
    fval = float(value)
    assert math.isfinite(fval), f"{label} is not finite: {value!r}"
    return fval


def _point_inside_padded_aabb(
    x: float,
    y: float,
    center: list[float],
    size: list[float],
    pad: float = 0.0,
) -> bool:
    half_x = float(size[0]) / 2.0 + pad
    half_y = float(size[1]) / 2.0 + pad
    return abs(x - float(center[0])) < half_x and abs(y - float(center[1])) < half_y


def _validate_trajectory_invariants(traj: dict[str, Any]) -> None:
    assert traj["fps"] == 30
    assert traj["total_frames"] == 750
    act1_end = int(traj["act1_end"])
    transition_end = int(traj["transition_end"])
    act2_end = int(traj["act2_end"])
    assert 0 < act1_end < transition_end < act2_end < 750

    loft_w, loft_h, loft_z = (_assert_finite_number(v, "loft_size_m") for v in traj["loft_size_m"])
    assert loft_w > 0 and loft_h > 0 and loft_z > 0

    mug_xyz = traj["mug_xyz"]
    assert len(mug_xyz) == 750
    for idx, pt in enumerate(mug_xyz):
        assert len(pt) == 3
        mx = _assert_finite_number(pt[0], f"mug_xyz[{idx}][0]")
        my = _assert_finite_number(pt[1], f"mug_xyz[{idx}][1]")
        mz = _assert_finite_number(pt[2], f"mug_xyz[{idx}][2]")
        assert 0.0 <= mx <= loft_w
        assert 0.0 <= my <= loft_h
        assert 0.0 <= mz <= loft_z

    furniture = traj["furniture"]
    assert len(furniture) >= 4
    blocking_types = {"island", "desk", "table", "sofa", "chair", "stool", "bookshelf"}
    expected_phase_order = ["act1", "transition", "act2", "hold"]

    for side in ("left", "right"):
        frames = traj[side]
        assert len(frames) == 750
        seen_phases: list[str] = []
        prev_arc = -1e-9
        for i, rec in enumerate(frames):
            assert rec["frame"] == i
            _assert_finite_number(rec["t_s"], f"{side}[{i}].t_s")
            x = _assert_finite_number(rec["x"], f"{side}[{i}].x")
            y = _assert_finite_number(rec["y"], f"{side}[{i}].y")
            _assert_finite_number(rec["yaw"], f"{side}[{i}].yaw")
            _assert_finite_number(rec["head_pan"], f"{side}[{i}].head_pan")
            speed = _assert_finite_number(rec["speed"], f"{side}[{i}].speed")
            arc_len = _assert_finite_number(rec["arc_len"], f"{side}[{i}].arc_len")
            novelty = _assert_finite_number(rec["novelty"], f"{side}[{i}].novelty")
            loci_ms = _assert_finite_number(rec["loci_latency_ms"], f"{side}[{i}].loci_latency_ms")

            assert 0.0 <= x <= loft_w, f"{side}[{i}] x out of bounds: {x}"
            assert 0.0 <= y <= loft_h, f"{side}[{i}] y out of bounds: {y}"
            assert speed >= 0.0
            assert arc_len >= prev_arc - 1e-6
            prev_arc = max(prev_arc, arc_len)
            assert novelty >= 0.0
            assert loci_ms >= 0.0

            phase = str(rec["phase"])
            if not seen_phases or seen_phases[-1] != phase:
                seen_phases.append(phase)

            # Confirm humanoid center stays clear of major solid furniture footprints.
            for item in furniture:
                item_type = str(item.get("type", "")).lower()
                if item_type in blocking_types:
                    center = item["center"]
                    size = item["size"]
                    assert not _point_inside_padded_aabb(x, y, center, size, pad=0.40), (
                        f"{side}[{i}] ({x:.2f}, {y:.2f}) violates clearance for {item['name']}"
                    )

        assert seen_phases == expected_phase_order, (
            f"{side} phases {seen_phases} != {expected_phase_order}"
        )

    # Discrete pulse events must align with Act 2.
    vlm_pulses_left = traj["vlm_pulses_left"]
    assert len(vlm_pulses_left) > 0
    for pulse in vlm_pulses_left:
        pframe = int(pulse["frame"])
        assert act1_end < pframe <= act2_end
        _assert_finite_number(pulse["x"], "vlm_pulse.x")
        _assert_finite_number(pulse["y"], "vlm_pulse.y")

    novelty_pulses_right = traj["novelty_pulses_right"]
    assert len(novelty_pulses_right) > 0
    valid_events = {"missing_mug", "found_mug", "match"}
    spike_events = []
    for pulse in novelty_pulses_right:
        pframe = int(pulse["frame"])
        assert act1_end < pframe <= act2_end
        assert pulse["event_type"] in valid_events
        _assert_finite_number(pulse["novelty"], "novelty_pulse.novelty")
        if pulse["event_type"] in {"missing_mug", "found_mug"}:
            spike_events.append(pulse)
    assert 1 <= len(spike_events) <= 2

    assert len(traj["memory_nodes"]) > 0
    for node in traj["memory_nodes"]:
        nx = _assert_finite_number(node["x"], "memory_node.x")
        ny = _assert_finite_number(node["y"], "memory_node.y")
        nz = _assert_finite_number(node["z"], "memory_node.z")
        assert 0.0 <= nx <= loft_w
        assert 0.0 <= ny <= loft_h
        assert 0.0 <= nz <= loft_z


def test_real_loci_0_4_0_imports() -> None:
    """Verify real loci 0.4.0 public symbols import cleanly without mocks."""
    import loci
    from loci import LocalLociClient, PredictThenRetrieve, QueryStats, WorldState

    assert loci.__version__ == "0.4.0"
    assert LocalLociClient is not None
    assert WorldState is not None
    assert PredictThenRetrieve is not None
    assert QueryStats is not None

    client = LocalLociClient(
        epoch_size_ms=5000,
        spatial_resolution=4,
        vector_size=16,
        distance="cosine",
    )
    vec = np.linspace(0.1, 1.0, 16, dtype=np.float32)
    vec = vec / np.linalg.norm(vec)
    state = WorldState(
        x=0.25,
        y=0.5,
        z=0.25,
        timestamp_ms=1000,
        vector=vec.tolist(),
        scene_id="g1-smoke",
    )
    client.insert(state)
    ptr = PredictThenRetrieve(client)
    res = ptr.retrieve(
        context_vector=vec.tolist(),
        predictor_fn=lambda v: v,
        future_horizon_ms=500,
        current_position=(0.25, 0.5, 0.25),
        current_timestamp_ms=1500,
        spatial_search_radius=0.25,
        limit=1,
    )
    assert res is not None
    stats = client.last_query_stats
    assert isinstance(stats, QueryStats)
    assert math.isfinite(stats.elapsed_ms)


def test_featured_scenario(benchmark_result: dict[str, Any]) -> None:
    """Featured kitchen_island -> home_office run hits novelty spikes & sub-5ms LOCI latency."""
    featured = benchmark_result["featured"]
    threshold = _assert_finite_number(
        benchmark_result["metadata"]["novelty_threshold"],
        "novelty_threshold",
    )
    assert featured["source_room"] == "kitchen_island"
    assert featured["dest_room"] == "home_office"
    assert featured["recall_correct"] is True
    assert featured["recalled_source_room"] == "kitchen_island"
    assert featured["dest_found"] is True

    proto_coords = featured["mug_prototype_query"]["retrieved_xyz_norm"]
    assert len(proto_coords) == 3
    for axis_val in proto_coords:
        assert 0.0 <= _assert_finite_number(axis_val, "retrieved_xyz_norm") <= 1.0

    loci_calls = int(featured["loci_vlm_calls"])
    vlm_only_calls = int(featured["vlm_only_calls"])
    assert 1 <= loci_calls <= 2
    assert vlm_only_calls > loci_calls * 5

    trace = featured["act2_trace"]
    assert len(trace) > 0
    spikes = [step for step in trace if step["novelty"] >= threshold]
    static_steps = [step for step in trace if step["novelty"] < threshold]
    assert 1 <= len(spikes) <= 2
    assert len(static_steps) > 0
    assert all(not step["is_spike"] for step in static_steps)
    assert trace[-1]["room"] == "home_office"
    assert trace[-1]["event_type"] == "found_mug"

    latencies = [
        _assert_finite_number(step["loci_latency_ms"], "loci_latency_ms") for step in trace
    ]
    assert all(0.0 < lat < 5.0 for lat in latencies), f"Unexpected latency range: {latencies}"


def test_static_control_zero_spikes(bench_mod: Any) -> None:
    """Static-unchanged control (mug not relocated) triggers 0 spikes and 0 VLM calls."""
    control: dict[str, Any] = bench_mod.run_static_control()
    assert control["mug_moved"] is False
    assert int(control["novelty_spikes"]) == 0
    assert int(control["vlm_calls"]) == 0
    max_novelty = _assert_finite_number(control["max_novelty"], "max_novelty")
    assert 0.0 <= max_novelty < 0.12


def test_full_12_trial_suite_and_normalized_coords(
    bench_mod: Any,
    benchmark_result: dict[str, Any],
) -> None:
    """All 12 ordered (source, dest) pairs succeed with >80% VLM savings and 100% recall."""
    metadata = benchmark_result["metadata"]
    assert metadata["loci_version"] == "0.4.0"
    assert int(metadata["vector_dim"]) == 128
    assert _assert_finite_number(metadata["modeled_vlm_latency_s_per_call"], "vlm_lat") == 1.2
    assert _assert_finite_number(metadata["modeled_vlm_cost_usd_per_call"], "vlm_cost") == 0.004

    loft_w, loft_h, loft_z = metadata["loft_size_m"]
    norm_corner = bench_mod.normalize_xyz(loft_w, loft_h, loft_z)
    assert all(0.0 <= float(c) <= 1.0 for c in norm_corner)

    trials = benchmark_result["trials"]
    assert len(trials) == 12
    pairs = {(t["source_room"], t["dest_room"]) for t in trials}
    assert pairs == EXPECTED_PAIRS

    for trial in trials:
        assert trial["recall_correct"] is True
        assert trial["dest_found"] is True
        assert 1 <= int(trial["loci_vlm_calls"]) <= 2
        assert int(trial["vlm_only_calls"]) > int(trial["loci_vlm_calls"])

    agg = benchmark_result["aggregate"]
    assert _assert_finite_number(agg["vlm_calls_saved_pct"], "vlm_calls_saved_pct") > 80.0
    assert _assert_finite_number(agg["recall_accuracy"], "recall_accuracy") == 1.0
    assert 0.0 < _assert_finite_number(agg["loci_latency_mean_ms"], "lat_mean") < 5.0
    assert 0.0 < _assert_finite_number(agg["loci_latency_p50_ms"], "lat_p50") < 5.0
    assert 0.0 < _assert_finite_number(agg["loci_latency_p95_ms"], "lat_p95") < 5.0
    assert int(agg["total_queries"]) > 0
    assert int(agg["total_world_states"]) > 0

    static_ctrl = benchmark_result["static_control"]
    assert int(static_ctrl["novelty_spikes"]) == 0
    assert int(static_ctrl["vlm_calls"]) == 0


def test_trajectory_live_invariants(trajectory_data: dict[str, Any]) -> None:
    """Live build_trajectory() output satisfies all timing, clearance, and pulse invariants."""
    _validate_trajectory_invariants(trajectory_data)


def test_trajectory_saved_output_if_present() -> None:
    """If output/trajectory.json exists on disk, validate it against the same invariants."""
    saved_path = OUTPUT_DIR / "trajectory.json"
    if not saved_path.exists():
        pytest.skip("output/trajectory.json not yet generated")
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    _validate_trajectory_invariants(saved)


def test_compose_video_helpers_on_synthetic_images(
    compose_mod: Any,
    benchmark_result: dict[str, Any],
    trajectory_data: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Test composite_frame() and generate_benchmark_chart() using synthetic 640x720 images."""
    left_img = Image.new("RGB", (640, 720), color=(34, 28, 22))
    right_img = Image.new("RGB", (640, 720), color=(18, 32, 42))

    # Exercise Act 1, Transition, Act 2 spike, and Summary banner frames.
    for frame_idx in (10, 180, 435, 700):
        composited = compose_mod.composite_frame(
            left_img,
            right_img,
            frame_idx,
            trajectory_data,
            benchmark_result,
        )
        assert isinstance(composited, Image.Image)
        assert composited.size == (1280, 720)
        assert composited.mode == "RGB"
        arr = np.asarray(composited)
        assert arr.std() > 1.0, f"Frame {frame_idx} appears blank/uniform"

    chart_path = tmp_path / "synthetic_benchmark_chart.png"
    compose_mod.generate_benchmark_chart(benchmark_result, chart_path)
    assert chart_path.exists()
    assert chart_path.stat().st_size > 10_000
    with Image.open(chart_path) as chart_img:
        assert chart_img.size == (2400, 1350)


def test_blender_render_syntax_and_cli_flags() -> None:
    """Validate blender_render.py parses cleanly and declares expected CLI flags without bpy."""
    blender_script = DEMO_DIR / "blender_render.py"
    assert blender_script.exists(), f"Missing {blender_script}"
    source = blender_script.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(blender_script))
    assert isinstance(tree, ast.Module)

    for flag in ("--preview-frame", "--hero", "--panel", "--engine"):
        assert flag in source, f"Expected CLI flag {flag!r} missing from blender_render.py"
