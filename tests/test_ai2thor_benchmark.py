"""Tests for the photorealistic AI2-THOR × LOCI 4D spatial memory benchmark."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# CI installs only the dev/mcp extras; skip this module when the optional AI2-THOR
# demo dependencies are not available instead of failing collection.
pytest.importorskip("ai2thor")
pytest.importorskip("cv2")
pytest.importorskip("matplotlib")

from examples.ai2thor_benchmark.contracts import (
    BASE_TS_MS,
    STEP_INTERVAL_MS,
    VECTOR_DIM,
    CapturedFrame,
    ObjectMutation,
    PatrolBenchmarkResult,
    SceneCapture,
    TopDownTransform,
    Waypoint,
)
from examples.ai2thor_benchmark.embeddings import (
    cosine_similarity,
    encode_frame,
    encode_patch,
    extract_view_patches,
)
from examples.ai2thor_benchmark.patrol_benchmark import (
    DEFAULT_NOVELTY_THRESHOLD,
    run_patrol_benchmark,
)
from examples.ai2thor_benchmark.recall_benchmark import (
    build_recall_queries,
    run_recall_benchmark,
)
from examples.ai2thor_benchmark.scene import (
    TOPDOWN_CENTER_X,
    TOPDOWN_CENTER_Z,
    TOPDOWN_ORTHO_SIZE,
    blind_sweep_path,
    build_grid_graph,
    capture_scene,
    normalize_position,
    path_length_m,
    shortest_grid_path,
)
from examples.ai2thor_benchmark.visualize import (
    render_closing_frame,
    render_hud_frame,
    render_recall_frame,
    render_title_frame,
    save_benchmark_chart,
    save_demo_video,
    save_keyframe_png,
)


def _make_kitchen_view(
    seed: int,
    *,
    width: int = 320,
    height: int = 240,
    objects: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]] | None = None,
) -> np.ndarray:
    """Create a deterministic textured countertop RGB image with optional colored objects."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    counter_y = int(height * 0.56)
    # Warm plaster upper wall and dark stone lower countertop
    shift = (seed % 5) * 4 - 8
    img[:counter_y, :] = np.clip([205 + shift, 192 + shift // 2, 170 - shift // 2], 0, 255).astype(
        np.uint8
    )
    img[counter_y:, :] = np.clip([72 + shift // 2, 62 + shift // 2, 54], 0, 255).astype(np.uint8)

    # Wood upper cabinets varied slightly per waypoint
    cab_h = int(height * 0.36)
    cab_top = int(height * 0.08)
    for k in range(3):
        x0 = int((k * width) / 3) + 10
        x1 = int(((k + 1) * width) / 3) - 10
        tone = ((seed + k * 2) % 3) * 10 - 10
        img[cab_top:cab_h, x0:x1] = np.clip([142 + tone, 94 + tone // 2, 56], 0, 255).astype(
            np.uint8
        )
        img[cab_top : cab_top + 4, x0:x1] = (92, 60, 36)

    # Sage tiled backsplash & dark countertop rim
    bs_top = max(cab_h + 6, counter_y - 28)
    img[bs_top:counter_y, :] = (165, 178, 168)
    for tx in range(0, width, 24):
        img[bs_top:counter_y, tx : tx + 2] = (118, 128, 120)
    img[counter_y - 3 : counter_y + 3, :] = (40, 36, 32)

    # Subtle fixed micro-texture
    noise = rng.integers(-3, 4, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if objects:
        for (x1, y1, x2, y2), color in objects:
            img[y1:y2, x1:x2] = np.array(color, dtype=np.uint8)
            # Dark rim so object has crisp gradient edges
            img[y1 : min(y2, y1 + 2), x1:x2] = (np.array(color) * 0.55).astype(np.uint8)
            img[max(y1, y2 - 2) : y2, x1:x2] = (np.array(color) * 0.45).astype(np.uint8)
    return np.ascontiguousarray(img)


def _add_jitter(rgb: np.ndarray, seed: int, amp: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    delta = rng.integers(-amp, amp + 1, size=rgb.shape, dtype=np.int16)
    return np.ascontiguousarray(np.clip(rgb.astype(np.int16) + delta, 0, 255).astype(np.uint8))


def _make_topdown(size: int = 256) -> np.ndarray:
    img = np.full((size, size, 3), (38, 44, 54), dtype=np.uint8)
    pad = size // 10
    img[pad : size - pad, pad : size - pad] = (72, 78, 90)
    mid = size // 2
    q = size // 6
    img[mid - q : mid + q, mid - q : mid + q] = (118, 108, 94)
    return np.ascontiguousarray(img)


def _build_synthetic_capture() -> SceneCapture:
    """Build a deterministic 6-waypoint, 3-pass synthetic capture with move/remove/restore."""
    bounds = {
        "min_x": -2.0,
        "max_x": 2.0,
        "min_y": 0.0,
        "max_y": 2.5,
        "min_z": -2.0,
        "max_z": 2.0,
    }
    # Connected 5x5 reachable grid (0.5m spacing so BFS paths are crisp and fast)
    grid_step = 0.5
    coords = [(-1.0 + i * grid_step, 0.9, -1.0 + j * grid_step) for i in range(5) for j in range(5)]
    wp_specs = [
        ("wp_nw", -1.0, 1.0, 90.0),
        ("wp_n", 0.0, 1.0, 180.0),
        ("wp_ne", 1.0, 1.0, 225.0),
        ("wp_se", 1.0, -1.0, 270.0),
        ("wp_s", 0.0, -1.0, 0.0),
        ("wp_sw", -1.0, -1.0, 45.0),
    ]
    waypoints = tuple(
        Waypoint(
            index=idx,
            name=name,
            x=x,
            y=0.9,
            z=z,
            yaw=yaw,
            horizon=15.0,
            norm_x=normalize_position(x, 0.9, z, bounds)[0],
            norm_y=normalize_position(x, 0.9, z, bounds)[1],
            norm_z=normalize_position(x, 0.9, z, bounds)[2],
            grid_coord=(round(x / grid_step), round(z / grid_step)),
        )
        for idx, (name, x, z, yaw) in enumerate(wp_specs)
    )

    topdown_rgb = _make_topdown(256)
    transform = TopDownTransform(
        world_center_x=0.0,
        world_center_z=0.0,
        ortho_size=1.5,
        image_size=256,
    )

    # Distinctly colored synthetic household objects on separate waypoints.
    mug_id = "Mug|syn"
    apple_id = "Apple|syn"
    book_id = "Book|syn"
    kettle_id = "Kettle|syn"
    labels = {
        mug_id: "Mug",
        apple_id: "Apple",
        book_id: "Book",
        kettle_id: "Kettle",
    }

    mug_box_p1 = (60, 118, 108, 178)
    mug_box_p2 = (182, 118, 230, 178)
    apple_box = (130, 128, 176, 174)
    book_box = (118, 112, 188, 180)
    kettle_box = (86, 104, 152, 176)

    mug_rgb = (225, 42, 48)
    apple_rgb = (38, 195, 62)
    book_rgb = (40, 105, 235)
    kettle_rgb = (232, 188, 30)

    def frame_objects(
        pass_idx: int, wp_idx: int
    ) -> tuple[
        dict[str, tuple[int, int, int, int]],
        list[tuple[tuple[int, int, int, int], tuple[int, int, int]]],
    ]:
        bboxes: dict[str, tuple[int, int, int, int]] = {}
        objs: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]] = []
        if wp_idx == 1:
            box = mug_box_p1 if pass_idx == 1 else mug_box_p2
            bboxes[mug_id] = box
            objs.append((box, mug_rgb))
        elif wp_idx == 2:
            if pass_idx in (1, 3):  # Removed in P2, restored in P3
                bboxes[apple_id] = apple_box
                objs.append((apple_box, apple_rgb))
        elif wp_idx == 4:
            if pass_idx in (1, 2):  # Removed in P3 (recall falls back to P2!)
                bboxes[book_id] = book_box
                objs.append((book_box, book_rgb))
        elif wp_idx == 5:
            bboxes[kettle_id] = kettle_box
            objs.append((kettle_box, kettle_rgb))
        return bboxes, objs

    mutations = (
        ObjectMutation(
            pass_index=2,
            object_id=mug_id,
            label="Mug",
            action="move",
            target_pos=(0.3, 1.0, 1.0),
            target_rot=None,
            waypoint_indices=(1,),
            description="Move Mug across countertop",
        ),
        ObjectMutation(
            pass_index=2,
            object_id=apple_id,
            label="Apple",
            action="remove",
            target_pos=None,
            target_rot=None,
            waypoint_indices=(2,),
            description="Remove Apple from island",
        ),
        ObjectMutation(
            pass_index=3,
            object_id=apple_id,
            label="Apple",
            action="restore",
            target_pos=None,
            target_rot=None,
            waypoint_indices=(2,),
            description="Restore Apple to island",
        ),
        ObjectMutation(
            pass_index=3,
            object_id=book_id,
            label="Book",
            action="remove",
            target_pos=None,
            target_rot=None,
            waypoint_indices=(4,),
            description="Remove Book from south counter",
        ),
    )

    event_labels_map: dict[tuple[int, int], tuple[str, ...]] = {
        (2, 1): ("MUG MOVED",),
        (2, 2): ("APPLE REMOVED",),
        (3, 2): ("APPLE RESTORED",),
        (3, 4): ("BOOK REMOVED",),
    }

    frames_by_pass: dict[int, tuple[CapturedFrame, ...]] = {}
    for pass_idx in (1, 2, 3):
        pass_frames: list[CapturedFrame] = []
        for step_idx, wp in enumerate(waypoints):
            bboxes, objs = frame_objects(pass_idx, wp.index)
            rgb = _make_kitchen_view(seed=100 + wp.index, objects=objs)
            if pass_idx > 1:
                # Tiny anti-aliasing jitter on every post-baseline frame
                rgb = _add_jitter(rgb, seed=pass_idx * 1000 + wp.index, amp=2)
            ev_labels = event_labels_map.get((pass_idx, wp.index), ())
            active_muts = tuple(
                m
                for m in mutations
                if m.pass_index <= pass_idx
                and wp.index in m.waypoint_indices
                and not (pass_idx == 3 and m.object_id == apple_id and m.action == "remove")
            )
            ts_ms = BASE_TS_MS + ((pass_idx - 1) * len(waypoints) + step_idx) * STEP_INTERVAL_MS
            pass_frames.append(
                CapturedFrame(
                    pass_index=pass_idx,
                    step_index=step_idx,
                    waypoint=wp,
                    timestamp_ms=ts_ms,
                    rgb=rgb,
                    topdown_rgb=topdown_rgb,
                    agent_pos=(wp.x, wp.y, wp.z),
                    agent_yaw=wp.yaw,
                    visible_object_ids=frozenset(bboxes),
                    object_bboxes=bboxes,
                    active_mutations=active_muts,
                    is_mutated_view=bool(ev_labels),
                    event_labels=ev_labels,
                )
            )
        frames_by_pass[pass_idx] = tuple(pass_frames)

    return SceneCapture(
        scene_name="SyntheticKitchen",
        bounds=bounds,
        waypoints=waypoints,
        reachable_positions=tuple(coords),
        grid_step=grid_step,
        topdown_transform=transform,
        mutations=mutations,
        frames_by_pass=frames_by_pass,
        base_ts_ms=BASE_TS_MS,
        recall_targets=(mug_id, apple_id, book_id, kettle_id),
        object_labels=labels,
    )


def _summary_from_results(
    capture: SceneCapture,
    patrol: PatrolBenchmarkResult,
    recall_steps_saved_pct: float,
    recall_hit_rate_pct: float,
) -> dict[str, float | int | str]:
    return {
        "scene": capture.scene_name,
        "mode": "synthetic",
        "vlm_calls_saved_pct": patrol.vlm_calls_saved_pct,
        "baseline_vlm_calls": patrol.baseline_vlm_calls,
        "loci_vlm_calls": patrol.loci_vlm_calls,
        "step_f1": patrol.step_f1,
        "event_f1": patrol.event_f1,
        "recall_steps_saved_pct": recall_steps_saved_pct,
        "recall_hit_rate_pct": recall_hit_rate_pct,
        "mean_latency_ms": patrol.mean_latency_ms,
        "p95_latency_ms": patrol.p95_latency_ms,
    }


def _probe_video(path: Path) -> dict[str, object]:
    ffprobe = shutil.which("ffprobe")
    assert ffprobe is not None
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Embedding tests
# ---------------------------------------------------------------------------


def test_embeddings_determinism_shape_and_unit_norm() -> None:
    rgb = _make_kitchen_view(seed=7, objects=[((120, 120, 168, 172), (220, 50, 45))])
    f1 = encode_frame(rgb)
    f2 = encode_frame(rgb)
    assert f1 == f2
    assert len(f1) == VECTOR_DIM
    assert all(math.isfinite(x) for x in f1)
    assert abs(float(np.linalg.norm(np.asarray(f1, dtype=np.float32))) - 1.0) < 1e-5

    p1 = encode_patch(rgb[110:182, 110:178])
    p2 = encode_patch(rgb[110:182, 110:178])
    assert p1 == p2
    assert len(p1) == VECTOR_DIM
    assert all(math.isfinite(x) for x in p1)
    assert abs(float(np.linalg.norm(np.asarray(p1, dtype=np.float32))) - 1.0) < 1e-5


def test_encode_frame_jitter_robust_and_change_sensitive() -> None:
    base = _make_kitchen_view(seed=11)
    jittered = _add_jitter(base, seed=99, amp=2)
    added = _make_kitchen_view(seed=11, objects=[((120, 130, 156, 168), (225, 40, 45))])
    moved = _make_kitchen_view(seed=11, objects=[((200, 130, 236, 168), (225, 40, 45))])

    v_base = encode_frame(base)
    v_jitter = encode_frame(jittered)
    v_added = encode_frame(added)
    v_moved = encode_frame(moved)

    nov_jitter = 1.0 - cosine_similarity(v_base, v_jitter)
    nov_add = 1.0 - cosine_similarity(v_base, v_added)
    nov_remove = 1.0 - cosine_similarity(v_added, v_base)
    nov_move = 1.0 - cosine_similarity(v_added, v_moved)

    assert nov_jitter < 0.002
    assert nov_add > DEFAULT_NOVELTY_THRESHOLD
    assert nov_remove > DEFAULT_NOVELTY_THRESHOLD
    assert nov_move > DEFAULT_NOVELTY_THRESHOLD
    assert nov_add > nov_jitter * 10.0
    assert nov_move > nov_add * 0.5


def test_extract_view_patches_bounds_and_validation() -> None:
    rgb = _make_kitchen_view(seed=3, width=320, height=240)
    patches = extract_view_patches(rgb, grid=(3, 3), overlap=0.25)
    assert len(patches) == 9
    for (x1, y1, x2, y2), crop in patches:
        assert 0 <= x1 < x2 <= 320
        assert 0 <= y1 < y2 <= 240
        assert crop.shape == (y2 - y1, x2 - x1, 3)
        assert crop.dtype == np.uint8

    with pytest.raises(ValueError, match="grid"):
        extract_view_patches(rgb, grid=(0, 3))
    with pytest.raises(ValueError, match="overlap"):
        extract_view_patches(rgb, grid=(3, 3), overlap=1.0)


def test_cosine_similarity_edge_cases() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([float("nan"), 1.0], [1.0, 0.0]) == 0.0


# ---------------------------------------------------------------------------
# Grid BFS & TopDownTransform tests
# ---------------------------------------------------------------------------


def test_grid_graph_bfs_and_blind_sweep() -> None:
    # 3x3 ring missing center (0.0, 0.0) to force detour around an island obstacle.
    positions = [
        (x, 0.9, z) for x in (-0.25, 0.0, 0.25) for z in (-0.25, 0.0, 0.25) if (x, z) != (0.0, 0.0)
    ]
    graph = build_grid_graph(positions, grid_step=0.25)
    same = shortest_grid_path(graph, (-0.25, -0.25), (-0.25, -0.25))
    assert same == [(-0.25, -0.25)]
    assert path_length_m(same) == 0.0

    detour = shortest_grid_path(graph, (-0.25, 0.0), (0.25, 0.0))
    # Must route around (0.0, 0.0): 4 edges of 0.25m = 1.0m
    assert (0.0, 0.0) not in detour
    assert len(detour) == 5
    assert path_length_m(detour) == pytest.approx(1.0)

    wps = tuple(
        Waypoint(i, f"w{i}", x, 0.9, z, 0.0, 0.0, 0.5, 0.5, 0.5, (i, 0))
        for i, (x, z) in enumerate([(-0.25, -0.25), (-0.25, 0.25), (0.25, 0.25), (0.25, -0.25)])
    )
    sweep, hit = blind_sweep_path(graph, wps, start_waypoint_index=0, target_waypoint_indices=(2,))
    assert hit is True
    assert sweep[0] == (-0.25, -0.25)
    assert sweep[-1] == (0.25, 0.25)
    assert path_length_m(sweep) == pytest.approx(1.0)

    _, miss = blind_sweep_path(graph, wps, start_waypoint_index=0, target_waypoint_indices=(99,))
    assert miss is False


def test_topdown_transform_orientation_and_bounds() -> None:
    tf = TopDownTransform(
        world_center_x=TOPDOWN_CENTER_X,
        world_center_z=TOPDOWN_CENTER_Z,
        ortho_size=TOPDOWN_ORTHO_SIZE,
        image_size=512,
    )
    cx, cy = tf.world_to_pixel(TOPDOWN_CENTER_X, TOPDOWN_CENTER_Z)
    assert cx == pytest.approx(256.0)
    assert cy == pytest.approx(256.0)

    east_x, east_y = tf.world_to_pixel(TOPDOWN_CENTER_X + 1.0, TOPDOWN_CENTER_Z)
    north_x, north_y = tf.world_to_pixel(TOPDOWN_CENTER_X, TOPDOWN_CENTER_Z + 1.0)
    assert east_x > cx and east_y == pytest.approx(cy)
    assert north_y < cy and north_x == pytest.approx(cx)

    # All FloorPlan1-range coordinates must lie strictly within [0, 512].
    for wx in (-2.50, 0.0, 2.47):
        for wz in (-2.93, 0.0, 2.56):
            px, py = tf.world_to_pixel(wx, wz)
            assert 0.0 <= px < 512.0
            assert 0.0 <= py < 512.0


# ---------------------------------------------------------------------------
# Real LOCI patrol gating & 4D recall tests
# ---------------------------------------------------------------------------


def test_real_loci_patrol_gating_and_multiscale_isolation() -> None:
    capture = _build_synthetic_capture()
    patrol, client = run_patrol_benchmark(capture)

    assert patrol.baseline_vlm_calls == 12
    assert patrol.loci_vlm_calls == 4
    assert patrol.vlm_calls_saved_pct == pytest.approx(200.0 / 3.0)
    assert patrol.vlm_calls_saved_pct > 0.0

    # Exact step & event metrics
    assert (patrol.step_tp, patrol.step_fp, patrol.step_tn, patrol.step_fn) == (4, 0, 8, 0)
    assert patrol.step_precision == pytest.approx(1.0)
    assert patrol.step_recall == pytest.approx(1.0)
    assert patrol.step_f1 == pytest.approx(1.0)
    assert (patrol.event_tp, patrol.event_fp, patrol.event_fn) == (4, 0, 0)
    assert patrol.event_precision == pytest.approx(1.0)
    assert patrol.event_recall == pytest.approx(1.0)
    assert patrol.event_f1 == pytest.approx(1.0)
    assert patrol.max_unchanged_novelty < patrol.threshold < patrol.min_mutated_novelty
    assert patrol.novelty_margin > 0.0

    # Multi-scale storage in ONE real LocalLociClient with zero cross-scale/label leakage.
    assert patrol.frame_states == 10  # 6 baseline + 4 triggered updates
    assert patrol.patch_states == 10 * (9 + 48 + 108)  # (3,3) + (6,8) + (9,12) overlapping grids
    assert patrol.stored_world_states == patrol.frame_states + patrol.patch_states
    assert client.store.total_points == patrol.stored_world_states

    # Collect IDs by scale_level via public query_scored filter to assert no leakage.
    frame_hits = client.query_scored(
        vector=encode_frame(capture.frames_by_pass[1][0].rgb),
        limit=patrol.stored_world_states,
        _extra_payload_filter={"scale_level": "frame"},
    )
    patch_all = client.query_scored(
        vector=encode_patch(capture.frames_by_pass[1][0].rgb),
        limit=patrol.stored_world_states,
        _extra_payload_filter={"scale_level": "patch"},
    )
    frame_ids = {h.state.id for h in frame_hits}
    patch_ids = {h.state.id for h in patch_all}
    assert len(frame_ids) == patrol.frame_states
    assert len(patch_ids) == patrol.patch_states
    assert frame_ids.isdisjoint(patch_ids)

    # QueryStats populated and every matched state is scale_level="frame"
    for step in patrol.steps:
        assert "total_candidates" in step.query_stats
        assert "elapsed_ms" in step.query_stats
        assert step.matched_state_id is not None
        assert step.matched_state_id in frame_ids
        assert step.matched_state_id not in patch_ids
        if step.ground_truth_change:
            assert step.vlm_called is True
            assert step.novelty >= patrol.threshold
        else:
            assert step.vlm_called is False
            assert step.novelty < patrol.threshold

    # Verify patch states contain zero object labels or instance IDs.
    forbidden_keys = {"label", "object_id", "object_label", "event_labels"}
    for hit in patch_all:
        assert hit.state.scale_level == "patch"
        assert forbidden_keys.isdisjoint(hit.state.metadata.keys())


def test_real_loci_4d_recall_benchmark() -> None:
    capture = _build_synthetic_capture()
    _, client = run_patrol_benchmark(capture)

    queries = build_recall_queries(capture)
    assert len(queries) == 4
    # Book was removed in Pass 3, so its latest visible query must fall back to Pass 2.
    book_q = next(q for q in queries if q.label == "Book")
    assert book_q.last_seen_pass_index == 2

    recall = run_recall_benchmark(capture, client, queries=queries)
    assert recall.num_trials == 4
    assert recall.loci_hit_rate_pct == pytest.approx(100.0)
    assert recall.blind_hit_rate_pct == pytest.approx(100.0)
    assert recall.steps_saved_pct > 0.0
    assert recall.distance_saved_pct > 0.0
    assert recall.mean_latency_ms >= 0.0
    assert recall.p95_latency_ms >= recall.mean_latency_ms
    for trial in recall.trials:
        assert trial.loci_hit is True
        assert trial.predicted_waypoint_index in trial.true_waypoint_indices


# ---------------------------------------------------------------------------
# Visualization helper tests
# ---------------------------------------------------------------------------


def test_visualization_renderers_and_outputs(tmp_path: Path) -> None:
    capture = _build_synthetic_capture()
    patrol, client = run_patrol_benchmark(capture)
    recall = run_recall_benchmark(capture, client)
    summary = _summary_from_results(
        capture,
        patrol,
        recall.steps_saved_pct,
        recall.loci_hit_rate_pct,
    )

    fam_step = next(s for s in patrol.steps if not s.ground_truth_change)
    chg_step = next(s for s in patrol.steps if s.ground_truth_change)
    fam_frame = capture.frames_by_pass[fam_step.pass_index][fam_step.step_index]
    chg_frame = capture.frames_by_pass[chg_step.pass_index][chg_step.step_index]
    base_frame = capture.frames_by_pass[1][chg_step.waypoint.index]

    hud_fam = render_hud_frame(
        fam_frame,
        fam_step,
        patrol.steps,
        topdown_transform=capture.topdown_transform,
        summary=summary,
        scene_name=capture.scene_name,
    )
    hud_chg = render_hud_frame(
        chg_frame,
        chg_step,
        patrol.steps,
        baseline_frame=base_frame,
        trail_xz=[(fam_frame.waypoint.x, fam_frame.waypoint.z)],
        memory_pins=[(base_frame.waypoint.x, base_frame.waypoint.z, "change")],
        topdown_transform=capture.topdown_transform,
        summary=summary,
        scene_name=capture.scene_name,
    )
    title = render_title_frame(base_frame.rgb, base_frame.topdown_rgb, capture.scene_name, 1.0)
    recall_img = render_recall_frame(
        base_frame.topdown_rgb,
        capture.topdown_transform,
        recall.trials[0],
        progress=0.65,
    )
    closing = render_closing_frame(summary, progress=1.0)

    for arr in (hud_fam, hud_chg, title, recall_img, closing):
        assert arr.shape == (720, 1280, 3)
        assert arr.dtype == np.uint8
        assert float(arr.std()) > 5.0

    chart_path = save_benchmark_chart(patrol, recall, tmp_path / "chart.png")
    keyframe_path = save_keyframe_png(capture, patrol, recall, tmp_path / "keyframe.png")
    for png_path in (chart_path, keyframe_path):
        assert png_path.exists()
        assert png_path.stat().st_size > 0
        with Image.open(png_path) as im:
            assert im.format == "PNG"
            assert im.size[0] > 0 and im.size[1] > 0

    mp4_path = save_demo_video(
        capture,
        patrol,
        recall,
        summary,
        tmp_path / "demo.mp4",
        fps=10,
        target_duration_s=5.0,
    )
    assert mp4_path.exists()
    assert mp4_path.stat().st_size > 0

    if shutil.which("ffprobe") is not None:
        info = _probe_video(mp4_path)
        stream = info["streams"][0]  # type: ignore[index]
        fmt = info["format"]  # type: ignore[index]
        assert stream["codec_name"] == "h264"
        assert stream["pix_fmt"] == "yuv420p"
        assert int(stream["width"]) == 1280
        assert int(stream["height"]) == 720
        assert float(fmt["duration"]) > 0.0


# ---------------------------------------------------------------------------
# Live AI2-THOR smoke test (excluded by `-k "not live_smoke"`)
# ---------------------------------------------------------------------------


def test_ai2thor_live_smoke() -> None:
    capture = capture_scene(quick=True)
    assert capture.scene_name == "FloorPlan1"
    assert len(capture.waypoints) >= 12
    assert set(capture.frames_by_pass.keys()) == {1, 2, 3}
    assert len(capture.reachable_positions) > 50

    actions = {m.action for m in capture.mutations}
    assert {"move", "remove", "restore"}.issubset(actions)
    assert any(m.waypoint_indices for m in capture.mutations)

    sample = capture.frames_by_pass[1][0]
    assert sample.rgb.shape == (480, 640, 3) and sample.rgb.dtype == np.uint8
    assert sample.topdown_rgb.shape == (512, 512, 3) and sample.topdown_rgb.dtype == np.uint8
    px, py = capture.topdown_transform.world_to_pixel(sample.agent_pos[0], sample.agent_pos[2])
    assert 0.0 <= px < 512.0 and 0.0 <= py < 512.0

    patrol, client = run_patrol_benchmark(capture)
    assert patrol.baseline_vlm_calls == len(capture.waypoints) * 2
    assert patrol.stored_world_states == patrol.frame_states + patrol.patch_states
    assert patrol.frame_states >= len(capture.waypoints)
    assert client.store.total_points == patrol.stored_world_states
