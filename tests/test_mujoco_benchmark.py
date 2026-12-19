"""Unit and integration tests for examples/mujoco_benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

# CI installs only the dev/mcp extras; skip this module when the optional MuJoCo
# demo dependencies are not available instead of failing collection.
pytest.importorskip("gymnasium")
pytest.importorskip("mujoco")
pytest.importorskip("imageio")
pytest.importorskip("matplotlib")

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from examples.mujoco_benchmark.embeddings import (
    EMBEDDING_DIM,
    LociSpatialMemory,
    denormalize_xyz,
    extract_visual_embedding,
    normalize_xyz,
)
from examples.mujoco_benchmark.env import EnvConfig, MultiRoomRobotEnv
from examples.mujoco_benchmark.patrol_benchmark import PatrolConfig, run_patrol_benchmark
from examples.mujoco_benchmark.rl_benchmark import (
    NumpyActorCritic,
    RLConfig,
    run_rl_benchmark,
    run_rl_episode,
)
from examples.mujoco_benchmark.run_benchmark import main as benchmark_main
from examples.mujoco_benchmark.scene import (
    ARENA_HALF_SIZE,
    DOORWAY_CENTERS,
    OBJECT_SPECS,
    PATROL_CHANGES,
    PATROL_LAYOUTS,
    PATROL_WAYPOINTS,
    RL_SPAWN_POS,
    RL_TARGET_POS,
    ROOM_BOUNDS,
    ROOM_CENTERS,
    ROOM_NAMES,
    ROOMS,
    build_mjcf_xml,
    is_walkable,
    plan_grid_path,
    room_for_xy,
)
from examples.mujoco_benchmark.visualize import render_demo_video
from loci.local_client import LocalLociClient


def _make_synthetic_rgb(
    height: int = 48,
    width: int = 64,
    *,
    bg: tuple[int, int, int] = (120, 125, 130),
    patch_color: tuple[int, int, int] | None = None,
    patch_box: tuple[int, int, int, int] = (16, 20, 36, 44),
) -> np.ndarray:
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = bg
    if patch_color is not None:
        r0, c0, r1, c1 = patch_box
        img[r0:r1, c0:c1] = patch_color
    return img


def _assert_finite_nested(obj: object) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_finite_nested(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _assert_finite_nested(v)


# ---------------------------------------------------------------------------
# 1. Scene & floorplan
# ---------------------------------------------------------------------------


class TestSceneAndFloorplan:
    def test_mjcf_compiles_cleanly(self) -> None:
        xml = build_mjcf_xml()
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        assert model.nbody > 5
        assert model.ncam >= 2

    def test_four_rooms_and_doorways_defined(self) -> None:
        assert tuple(ROOMS) == ("NW", "NE", "SW", "SE")
        assert set(ROOM_NAMES.keys()) == set(ROOMS)
        assert set(ROOM_BOUNDS.keys()) == set(ROOMS)
        assert set(ROOM_CENTERS.keys()) == set(ROOMS)
        for room, (cx, cy) in ROOM_CENTERS.items():
            assert room_for_xy(cx, cy) == room
            assert is_walkable(cx, cy)

        for name, (dx, dy) in DOORWAY_CENTERS.items():
            assert is_walkable(dx, dy), f"Doorway {name} center ({dx}, {dy}) not walkable"

        # Outer perimeter and solid dividing wall segments should not be walkable.
        assert not is_walkable(ARENA_HALF_SIZE - 0.05, 0.0)
        assert not is_walkable(-ARENA_HALF_SIZE + 0.05, 0.0)
        assert not is_walkable(0.0, 0.0)

    def test_plan_grid_path_crosses_doorways_without_wall_collision(self) -> None:
        for start, goal in (
            (RL_SPAWN_POS, RL_TARGET_POS),
            (ROOM_CENTERS["NW"], ROOM_CENTERS["SE"]),
        ):
            path = plan_grid_path(start, goal)
            assert len(path) >= 2
            assert math.hypot(path[-1][0] - goal[0], path[-1][1] - goal[1]) < 0.6
            for x, y in path:
                assert is_walkable(x, y), f"Path point ({x}, {y}) is not walkable"
            for (x0, y0), (x1, y1) in zip(path, path[1:], strict=False):
                # Check midpoint and quarter-points along every segment stay clear.
                for t in (0.25, 0.5, 0.75):
                    mx = x0 + (x1 - x0) * t
                    my = y0 + (y1 - y0) * t
                    assert is_walkable(mx, my, margin=0.20), (
                        f"Segment ({x0:.2f},{y0:.2f})->({x1:.2f},{y1:.2f}) "
                        f"clips wall at ({mx:.2f},{my:.2f})"
                    )

    def test_object_specs_layouts_changes_and_waypoints(self) -> None:
        expected_objects = {
            "red_mug",
            "blue_crate",
            "orange_cone",
            "green_ball",
            "yellow_toolbox",
        }
        assert set(OBJECT_SPECS.keys()) == expected_objects
        for spec in OBJECT_SPECS.values():
            for key in ("label", "color_rgb", "radius", "height", "shape"):
                assert key in spec

        assert set(PATROL_LAYOUTS.keys()) == {1, 2, 3}
        for pass_id, layout in PATROL_LAYOUTS.items():
            assert set(layout.keys()) == expected_objects
            for obj_name, pos in layout.items():
                if pos is not None:
                    assert is_walkable(pos[0], pos[1], margin=0.10), (
                        f"Pass {pass_id} object {obj_name} at {pos} overlaps wall"
                    )

        assert set(PATROL_CHANGES.keys()) == {2, 3}
        for changes in PATROL_CHANGES.values():
            assert len(changes) >= 1
            for ch in changes:
                assert ch["object"] in expected_objects
                assert ch["event"] in {"moved", "added", "removed"}
                assert "from_room" in ch
                assert "to_room" in ch
                assert "from_pos" in ch
                assert "to_pos" in ch

        assert len(PATROL_WAYPOINTS) >= 16
        for wx, wy in PATROL_WAYPOINTS:
            assert is_walkable(wx, wy), f"Patrol waypoint ({wx}, {wy}) is not walkable"
        visited_rooms = {room_for_xy(wx, wy) for wx, wy in PATROL_WAYPOINTS}
        assert visited_rooms == set(ROOMS)


# ---------------------------------------------------------------------------
# 2. MultiRoomRobotEnv
# ---------------------------------------------------------------------------


class TestMultiRoomRobotEnv:
    def test_gym_contract_step_and_lidar(self) -> None:
        cfg = EnvConfig(
            pov_width=64,
            pov_height=48,
            overview_width=160,
            overview_height=135,
            max_steps=15,
            target_pos=RL_TARGET_POS,
        )
        env = MultiRoomRobotEnv(cfg)
        try:
            assert isinstance(env.action_space, gym.spaces.Discrete)
            assert env.action_space.n == 5
            assert env.observation_space.shape == (cfg.num_lidar_rays + 4,)

            obs, info = env.reset(seed=7, options={"spawn_pos": RL_SPAWN_POS, "spawn_yaw": 0.0})
            assert env.observation_space.contains(obs)
            assert np.all(np.isfinite(obs))
            for key in (
                "pose",
                "room",
                "ray_ranges",
                "collided",
                "target_dist",
                "goal_reached",
                "visited_cells",
                "visited_rooms",
                "coverage_pct",
                "step_count",
            ):
                assert key in info

            ranges = env.get_lidar()
            assert ranges.shape == (cfg.num_lidar_rays,)
            assert np.all(np.isfinite(ranges))
            assert np.all(ranges >= 0.0)
            assert np.all(ranges <= cfg.lidar_max_range + 1e-4)

            for action in (0, 1, 2, 3, 4):
                obs, reward, terminated, truncated, info = env.step(action)
                assert env.observation_space.contains(obs)
                assert np.all(np.isfinite(obs))
                assert math.isfinite(float(reward))
                assert isinstance(terminated, bool)
                assert isinstance(truncated, bool)
                assert info["room"] in ROOMS

            assert env.total_walkable_cells > 0
        finally:
            env.close()

    def test_wall_collision_containment(self) -> None:
        cfg = EnvConfig(
            pov_width=64,
            pov_height=48,
            overview_width=160,
            overview_height=135,
            max_steps=60,
        )
        env = MultiRoomRobotEnv(cfg)
        try:
            env.reset(seed=0, options={"spawn_pos": (-3.0, -2.0), "spawn_yaw": math.pi})
            for _ in range(30):
                env.step(0)  # drive directly toward west outer wall
            x, y, _z, _yaw = env.get_pose()
            assert abs(x) < ARENA_HALF_SIZE
            assert abs(y) < ARENA_HALF_SIZE
        finally:
            env.close()

    def test_live_layout_update_and_los_occlusion(self) -> None:
        cfg = EnvConfig(
            pov_width=64,
            pov_height=48,
            overview_width=160,
            overview_height=135,
            initial_layout=PATROL_LAYOUTS[1],
        )
        env = MultiRoomRobotEnv(cfg)
        try:
            env.reset(seed=0)
            # Place red_mug directly in front of robot in SW room, yellow_toolbox hidden.
            layout = dict.fromkeys(OBJECT_SPECS)
            layout["red_mug"] = (-1.6, -2.0)
            layout["blue_crate"] = (-1.6, 2.0)  # NW room, behind horizontal dividing wall
            env.set_object_layout(layout)
            positions = env.get_object_positions()
            assert positions["red_mug"] == pytest.approx((-1.6, -2.0), abs=1e-3)
            assert positions["yellow_toolbox"] is None

            # Looking +x directly at red_mug with clear line of sight.
            env.set_pose(-2.8, -2.0, 0.0)
            vis = env.visible_objects(max_dist=5.0, fov_deg=68.0)
            assert "red_mug" in vis
            assert "yellow_toolbox" not in vis

            # Place blue_crate across solid vertical/horizontal dividing wall from robot.
            layout["red_mug"] = None
            layout["blue_crate"] = (1.5, -2.8)  # SE room, blocked by dividing wall at x=0, y=-2.8
            env.set_object_layout(layout)
            env.set_pose(-1.5, -2.8, 0.0)
            vis_occluded = env.visible_objects(max_dist=5.0, fov_deg=68.0)
            assert "blue_crate" not in vis_occluded

            # Turn away from a visible object -> outside frustum.
            layout["red_mug"] = (-1.6, -2.0)
            env.set_object_layout(layout)
            env.set_pose(-2.8, -2.0, math.pi)
            assert "red_mug" not in env.visible_objects(max_dist=5.0, fov_deg=68.0)
        finally:
            env.close()

    def test_render_pov_and_overview(self) -> None:
        cfg = EnvConfig(
            pov_width=96,
            pov_height=72,
            overview_width=240,
            overview_height=202,
            initial_layout=PATROL_LAYOUTS[1],
        )
        env = MultiRoomRobotEnv(cfg)
        try:
            env.reset(seed=1)
            pov = env.render_pov()
            overview = env.render_overview()
            assert pov.dtype == np.uint8
            assert pov.shape == (72, 96, 3)
            assert float(pov.std()) > 1.0

            assert overview.dtype == np.uint8
            assert overview.shape == (202, 240, 3)
            assert float(overview.std()) > 1.0
        finally:
            env.close()
            # Calling close twice should remain safe.
            env.close()


# ---------------------------------------------------------------------------
# 3. Real LOCI integration (embeddings.py)
# ---------------------------------------------------------------------------


class TestLociEmbeddingsAndMemory:
    def test_extract_visual_embedding_properties(self) -> None:
        lidar_a = np.linspace(1.0, 5.0, 16)
        img_a = _make_synthetic_rgb(patch_color=(220, 40, 40))
        img_b = _make_synthetic_rgb(patch_color=(40, 80, 230))
        img_blank = np.zeros((48, 64, 3), dtype=np.uint8)

        vec_a1 = extract_visual_embedding(img_a, lidar_a)
        vec_a2 = extract_visual_embedding(img_a, lidar_a)
        vec_b = extract_visual_embedding(img_b, lidar_a)
        vec_blank = extract_visual_embedding(img_blank, None)

        assert vec_a1.shape == (EMBEDDING_DIM,)
        assert np.all(np.isfinite(vec_a1))
        assert float(np.linalg.norm(vec_a1)) == pytest.approx(1.0, abs=1e-6)
        assert np.allclose(vec_a1, vec_a2)

        sim_same = float(np.dot(vec_a1, vec_a2))
        sim_diff = float(np.dot(vec_a1, vec_b))
        assert sim_same == pytest.approx(1.0, abs=1e-6)
        assert sim_diff < 0.90

        assert vec_blank.shape == (EMBEDDING_DIM,)
        assert np.all(np.isfinite(vec_blank))

    def test_xyz_normalization_round_trip(self) -> None:
        nx, ny, nz = normalize_xyz(1.0, -2.0, 0.5)
        assert 0.0 <= nx <= 1.0
        assert 0.0 <= ny <= 1.0
        assert 0.0 <= nz <= 1.0
        rx, ry, rz = denormalize_xyz(nx, ny, nz)
        assert (rx, ry, rz) == pytest.approx((1.0, -2.0, 0.5), abs=1e-6)

        cx, cy, cz = normalize_xyz(999.0, -999.0, 50.0)
        assert (cx, cy, cz) == (1.0, 0.0, 1.0)

    def test_loci_spatial_memory_novelty_time_recall_and_trajectory(self) -> None:
        mem = LociSpatialMemory(use_calibrator=False)
        assert isinstance(mem.client, LocalLociClient)

        lidar = np.full(16, 3.0)
        img_orig = _make_synthetic_rgb(patch_color=(220, 40, 40))
        img_mutated = _make_synthetic_rgb(patch_color=(30, 210, 80), patch_box=(4, 4, 40, 56))
        pose = (-2.0, -2.0, 0.2, 0.0)

        # Empty memory -> high novelty.
        rec1 = mem.observe_and_store(
            pose,
            img_orig,
            lidar,
            timestamp_ms=1000,
            metadata={"visible_objects": ["red_mug"], "room": "SW"},
        )
        assert rec1.novelty == pytest.approx(1.0, abs=1e-6)

        # Repeat same viewpoint -> low novelty.
        rec2 = mem.observe_and_store(
            pose,
            img_orig,
            lidar,
            timestamp_ms=2000,
            metadata={"visible_objects": ["red_mug"], "room": "SW"},
        )
        assert rec2.novelty < 0.05

        # Mutated scene at same pose -> clear novelty spike.
        rec3 = mem.observe_and_store(
            pose,
            img_mutated,
            lidar,
            timestamp_ms=3000,
            metadata={"visible_objects": ["green_ball"], "room": "SW"},
        )
        assert rec3.novelty > rec2.novelty + 0.15

        # Time-window isolation: window before first observation yields empty -> high novelty.
        rec_early = mem.observe_and_store(
            pose,
            img_orig,
            lidar,
            timestamp_ms=500,
            search_time_window_ms=(0, 900),
            store=False,
        )
        assert rec_early.novelty == pytest.approx(1.0, abs=1e-6)

        # Recall object locates latest seen position (and respects before_ms).
        recalled_mug = mem.recall_object("red_mug")
        assert recalled_mug is not None
        assert recalled_mug.room == "SW"
        assert recalled_mug.pose_xyz[0] == pytest.approx(-2.0, abs=1e-3)
        assert recalled_mug.timestamp_ms == 2000

        recalled_early_ball = mem.recall_object("green_ball", before_ms=2500)
        assert recalled_early_ball is None
        recalled_ball = mem.recall_object("green_ball", before_ms=3500)
        assert recalled_ball is not None
        assert recalled_ball.timestamp_ms == 3000

        # Causal trajectory chain across stored observations.
        traj = mem.get_trajectory(rec2.state_id, steps_back=2, steps_forward=2)
        traj_ids = {s.id for s in traj}
        assert rec2.state_id in traj_ids
        assert len(traj) >= 2

        stats = mem.summary_stats()
        assert int(stats["total_queries"]) >= 4
        assert int(stats["stored_states"]) >= 3


# ---------------------------------------------------------------------------
# 4. RL benchmark
# ---------------------------------------------------------------------------


class TestRLBenchmark:
    def test_actor_critic_action_and_update(self) -> None:
        cfg = RLConfig()
        rng = np.random.default_rng(123)
        policy = NumpyActorCritic(obs_dim=20, n_actions=5, hidden_dim=cfg.hidden_dim, seed=123)

        obs = rng.normal(size=20).astype(np.float32)
        action, log_prob, value = policy.select_action(obs, rng)
        assert 0 <= action < 5
        assert math.isfinite(log_prob)
        assert math.isfinite(value)

        before_params = [p.copy() for p in (policy.a_w1, policy.a_w2, policy.c_w1, policy.c_w2)]
        trajectory = [
            {
                "obs": obs,
                "action": action,
                "reward": 0.5,
                "value": value,
                "done": False,
            },
            {
                "obs": rng.normal(size=20).astype(np.float32),
                "action": (action + 1) % 5,
                "reward": 1.0,
                "value": value,
                "done": False,
            },
            {
                "obs": rng.normal(size=20).astype(np.float32),
                "action": (action + 2) % 5,
                "reward": -0.1,
                "value": value,
                "done": True,
            },
        ]
        metrics = policy.update(
            trajectory,
            gamma=cfg.gamma,
            lr_actor=cfg.lr_actor,
            lr_critic=cfg.lr_critic,
            entropy_coef=cfg.entropy_coef,
        )
        _assert_finite_nested(metrics)
        after_params = [policy.a_w1, policy.a_w2, policy.c_w1, policy.c_w2]
        assert any(not np.allclose(b, a) for b, a in zip(before_params, after_params, strict=True))

    def test_single_rl_episode_both_modes(self) -> None:
        cfg = RLConfig(episodes=2, max_steps=8, pov_width=48, pov_height=36)
        env = MultiRoomRobotEnv(
            EnvConfig(
                pov_width=cfg.pov_width,
                pov_height=cfg.pov_height,
                overview_width=160,
                overview_height=135,
                max_steps=cfg.max_steps,
                target_pos=RL_TARGET_POS,
            )
        )
        try:
            policy = NumpyActorCritic(
                obs_dim=int(env.observation_space.shape[0]),
                n_actions=int(env.action_space.n),
                hidden_dim=16,
                seed=7,
            )
            mem_base = LociSpatialMemory()
            ep_base = run_rl_episode(
                env,
                policy,
                mem_base,
                np.random.default_rng(7),
                use_loci=False,
                config=cfg,
                timestamp_offset_ms=0,
            )
            assert ep_base["steps"] <= cfg.max_steps
            assert ep_base["mean_novelty"] == pytest.approx(0.0)
            _assert_finite_nested(ep_base)

            mem_loci = LociSpatialMemory()
            ep_loci = run_rl_episode(
                env,
                policy,
                mem_loci,
                np.random.default_rng(7),
                use_loci=True,
                config=cfg,
                timestamp_offset_ms=10_000,
            )
            assert ep_loci["steps"] <= cfg.max_steps
            assert ep_loci["mean_novelty"] > 0.0
            assert mem_loci.summary_stats()["stored_states"] >= 1
            _assert_finite_nested(ep_loci)
        finally:
            env.close()

    def test_run_rl_benchmark_quick(self) -> None:
        cfg = RLConfig(seeds=(11, 22), episodes=4, max_steps=12, final_window=2)
        results = run_rl_benchmark(cfg, quick=True)
        _assert_finite_nested(results)
        assert "arms" in results
        assert set(results["arms"].keys()) == {"baseline", "loci"}
        for arm_name in ("baseline", "loci"):
            arm = results["arms"][arm_name]
            assert len(arm["per_seed"]) == 2
            agg = arm["aggregate"]
            for key in (
                "coverage_curve_mean",
                "coverage_curve_std",
                "success_curve_mean",
                "success_curve_std",
                "final_coverage_mean",
                "final_coverage_std",
                "final_success_mean",
                "final_success_std",
                "final_steps_mean",
                "final_steps_std",
                "overall_coverage_mean",
            ):
                assert key in agg
        assert "improvement" in results
        assert "loci_memory_stats" in results


# ---------------------------------------------------------------------------
# 5. Patrol benchmark
# ---------------------------------------------------------------------------


class TestPatrolBenchmark:
    def test_run_patrol_benchmark_quick_no_video(self) -> None:
        cfg = PatrolConfig(
            sample_interval=4,
            overview_width=160,
            overview_height=135,
            record_video_data=False,
        )
        results, video_bundle = run_patrol_benchmark(cfg, quick=True)
        assert video_bundle is None
        _assert_finite_nested(results)

        totals = results["totals"]
        assert totals["vlm_calls_baseline"] > 0
        assert 0 <= totals["vlm_calls_loci"] <= totals["vlm_calls_baseline"]
        assert totals["vlm_calls_saved_pct"] >= 0.0

        for level in ("event_level", "step_level"):
            metrics = results["change_detection"][level]
            for key in ("precision", "recall", "f1"):
                assert 0.0 <= float(metrics[key]) <= 1.0

        assert len(results["recall_queries"]) >= 1
        summary = results["recall_summary"]
        assert summary["total_nav_steps_baseline"] >= 0
        assert summary["total_nav_steps_loci"] >= 0

        qstats = results["loci_query_stats"]
        assert int(qstats["total_queries"]) > 0
        assert int(qstats["stored_states"]) > 0


# ---------------------------------------------------------------------------
# 6. CLI & artifact smoke generation
# ---------------------------------------------------------------------------


class TestArtifactsAndCLI:
    def test_cli_quick_skip_video_creates_json_and_chart(self, tmp_path: Path) -> None:
        rc = benchmark_main(
            ["--quick", "--seeds", "1", "--skip-video", "--output-dir", str(tmp_path)]
        )
        assert rc == 0

        json_path = tmp_path / "benchmark_results.json"
        chart_path = tmp_path / "mujoco_loci_benchmark.png"
        assert json_path.is_file() and json_path.stat().st_size > 100
        assert chart_path.is_file() and chart_path.stat().st_size > 1024

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        _assert_finite_nested(payload)
        assert payload["metadata"]["mode"] == "quick"
        assert len(payload["metadata"]["rl_seeds"]) == 1
        assert "rl" in payload and "patrol" in payload

        with Image.open(chart_path) as im:
            w, h = im.size
            assert w >= 800 and h >= 500

    def test_render_demo_video_smoke_from_real_patrol_bundle(self, tmp_path: Path) -> None:
        patrol_cfg = PatrolConfig(
            sample_interval=6,
            pov_width=64,
            pov_height=48,
            overview_width=240,
            overview_height=202,
            record_video_data=True,
        )
        patrol_results, video_bundle = run_patrol_benchmark(patrol_cfg, quick=True)
        assert video_bundle is not None
        assert len(video_bundle["patrol_frames"]) >= 2

        # Keep test fast by slicing a tiny real subset while preserving keyframe index bounds.
        mini_patrol = video_bundle["patrol_frames"][:6]
        mini_recall = video_bundle.get("recall_frames", [])[:6]
        mini_bundle = {
            **video_bundle,
            "patrol_frames": mini_patrol,
            "recall_frames": mini_recall,
            "keyframe_index": min(int(video_bundle.get("keyframe_index", 0)), len(mini_patrol) - 1),
        }

        rl_results = run_rl_benchmark(
            RLConfig(seeds=(11,), episodes=2, max_steps=6, final_window=1),
            quick=True,
        )
        results = {
            "metadata": {
                "git_branch": "test",
                "timestamp_utc": "2026-01-01T00:00:00+00:00",
                "python_version": "3.11",
                "loci_version": "0.4.0",
                "mujoco_version": mujoco.__version__,
                "gymnasium_version": gym.__version__,
                "numpy_version": np.__version__,
                "mode": "quick",
                "base_seed": 42,
                "rl_seeds": [11],
                "total_runtime_s": 1.0,
            },
            "rl": rl_results,
            "patrol": patrol_results,
        }

        video_path = tmp_path / "mujoco_loci_demo.mp4"
        keyframe_path = tmp_path / "mujoco_loci_keyframe.png"
        out_video, out_keyframe = render_demo_video(
            mini_bundle, results, video_path, keyframe_path, fps=24
        )
        assert out_video == video_path and video_path.stat().st_size > 1024
        assert out_keyframe == keyframe_path and keyframe_path.stat().st_size > 1024

        with Image.open(keyframe_path) as im:
            assert im.size == (1280, 720)

        reader = imageio.get_reader(str(video_path))
        try:
            frame0 = reader.get_data(0)
            assert frame0.shape[:2] == (720, 1280)
            assert float(frame0.std()) > 1.0
        finally:
            reader.close()
