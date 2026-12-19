"""Integration and unit tests for examples/walking_fitness_demo (real LOCI, zero mocks)."""

from __future__ import annotations

from pathlib import Path

import pytest

# CI installs only the dev/mcp extras; skip this module when the optional MuJoCo
# demo dependencies are not available instead of failing collection.
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")
pytest.importorskip("matplotlib")

import mujoco
import numpy as np

from examples.walking_fitness_demo import env as env_mod
from examples.walking_fitness_demo import loci_fitness, rl_trainer, robot_scene, visualize
from loci import LocalLociClient, QueryStats

_WALL_ONLY_GROUP = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)


def _forward_ray(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
) -> tuple[float, int]:
    pnt = np.array(origin, dtype=np.float64)
    vec = np.array(direction, dtype=np.float64)
    vec = vec / np.linalg.norm(vec)
    geomid = np.array([-1], dtype=np.int32)
    dist = float(mujoco.mj_ray(model, data, pnt, vec, _WALL_ONLY_GROUP, 1, -1, geomid))
    return dist, int(geomid[0])


def test_quadruped_mjcf_and_contacts() -> None:
    """Both MJCF variants build cleanly, stand upright, and trot forward with real contacts."""
    for variant in ("loci", "baseline"):
        xml = robot_scene.build_scene_xml(variant=variant)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        assert model.nu == 12
        assert len(robot_scene.FOOT_GEOM_NAMES) == 4
        for name in robot_scene.FOOT_GEOM_NAMES:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            assert gid >= 0, f"missing foot geom {name}"

        controller = robot_scene.TrottingCPGController(model)
        controller.reset()
        dt = float(model.opt.timestep)

        # Brief settle in stance before commanding forward trot.
        for _ in range(40):
            data.ctrl[:] = controller.compute_ctrl(data, 0.0, 0.0, dt)
            mujoco.mj_step(model, data)

        x0, y0, z0, roll0, pitch0, _ = robot_scene.get_robot_pose(model, data)
        assert 0.18 < z0 < 0.45
        assert abs(roll0) < 0.45
        assert abs(pitch0) < 0.45

        peak_force = 0.0
        min_z = z0
        max_abs_tilt = max(abs(roll0), abs(pitch0))
        steps = int(2.5 / dt)
        for step_idx in range(steps):
            data.ctrl[:] = controller.compute_ctrl(data, 0.70, 0.0, dt)
            mujoco.mj_step(model, data)
            if step_idx % 10 == 0:
                forces = robot_scene.get_foot_contact_forces(model, data)
                if isinstance(forces, dict):
                    step_peak = max((float(v) for v in forces.values()), default=0.0)
                else:
                    step_peak = float(np.max(forces)) if len(forces) else 0.0
                peak_force = max(peak_force, step_peak)
                _, _, z, roll, pitch, _ = robot_scene.get_robot_pose(model, data)
                min_z = min(min_z, z)
                max_abs_tilt = max(max_abs_tilt, abs(roll), abs(pitch))

        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.qvel))

        x1, y1, _, _, _, _ = robot_scene.get_robot_pose(model, data)
        displacement = float(np.hypot(x1 - x0, y1 - y0))
        assert displacement > 0.35, f"{variant} displaced only {displacement:.3f} m"
        assert peak_force > 5.0, f"{variant} peak foot force too low: {peak_force:.2f} N"
        assert min_z > 0.16, f"{variant} torso dropped to {min_z:.3f} m"
        assert max_abs_tilt < 0.65, f"{variant} tipped: max |tilt|={max_abs_tilt:.3f} rad"


def test_arena_topology_and_no_shortcut() -> None:
    """Room IDs, solid R1<->R4 wall, open doorways 1->2->3->4, and [0, 1]^3 normalization."""
    for room_id, (cx, cy) in robot_scene.ROOM_CENTERS.items():
        assert robot_scene.room_id_at(cx, cy) == room_id
    assert robot_scene.room_id_at(*robot_scene.START_POS) == 1
    assert robot_scene.room_id_at(*robot_scene.GOAL_POS) == 4

    model = mujoco.MjModel.from_xml_string(robot_scene.build_scene_xml(variant="loci"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Solid wall between Room 1 and Room 4 at x = 0, y in [-4.2, 0.0].
    dist_r1_r4, gid = _forward_ray(model, data, (-1.0, -2.1, 0.30), (1.0, 0.0, 0.0))
    assert gid >= 0
    assert 0.0 < dist_r1_r4 < 1.2, f"expected solid R1<->R4 wall hit, got dist={dist_r1_r4}"

    # Doorway 1 -> 2 (north wall y = 0, x in [-1.95, -0.55]).
    dist_12, _ = _forward_ray(model, data, (-1.25, -1.0, 0.30), (0.0, 1.0, 0.0))
    assert dist_12 < 0.0 or dist_12 > 2.2, f"doorway 1->2 blocked at dist={dist_12}"

    # Doorway 2 -> 3 (east wall x = 0, y in [2.05, 3.45]).
    dist_23, _ = _forward_ray(model, data, (-1.0, 2.75, 0.30), (1.0, 0.0, 0.0))
    assert dist_23 < 0.0 or dist_23 > 2.2, f"doorway 2->3 blocked at dist={dist_23}"

    # Doorway 3 -> 4 (south wall y = 0, x in [2.05, 3.45]).
    dist_34, _ = _forward_ray(model, data, (2.75, 1.0, 0.30), (0.0, -1.0, 0.0))
    assert dist_34 < 0.0 or dist_34 > 2.2, f"doorway 3->4 blocked at dist={dist_34}"

    # normalize_pos strictly clamps into [0, 1]^3.
    for pt in (
        (-100.0, 100.0, -5.0),
        (100.0, -100.0, 5.0),
        (robot_scene.ARENA_MIN, robot_scene.ARENA_MIN, 0.0),
        (robot_scene.ARENA_MAX, robot_scene.ARENA_MAX, 1.0),
        (0.0, 0.0, 0.5),
    ):
        nx, ny, nz = robot_scene.normalize_pos(*pt)
        assert 0.0 <= nx <= 1.0
        assert 0.0 <= ny <= 1.0
        assert 0.0 <= nz <= 1.0


def test_breadcrumb_rendering_colors() -> None:
    """mjv_initGeom renders bright cyan for novelty=1.0 and dimmer slate-gray for novelty=0.0."""
    rgba_hi = loci_fitness.novelty_to_rgba(1.0)
    rgba_lo = loci_fitness.novelty_to_rgba(0.0)
    assert rgba_hi[2] > rgba_hi[0] + 0.4
    assert rgba_hi[3] > rgba_lo[3]

    model = mujoco.MjModel.from_xml_string(robot_scene.build_scene_xml(variant="loci"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bx, by = robot_scene.ROOM_CENTERS[2]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [bx, by, 0.14]
    cam.distance = 1.6
    cam.elevation = -35.0
    cam.azimuth = 90.0

    renderer = mujoco.Renderer(model, height=240, width=320)
    try:

        def render_with(breadcrumbs: list[loci_fitness.Breadcrumb]) -> np.ndarray:
            renderer.update_scene(data, camera=cam)
            robot_scene.add_breadcrumbs_to_scene(renderer.scene, breadcrumbs, pulse_phase=0.0)
            return renderer.render().copy()

        base_img = render_with([])
        cyan_img = render_with(
            [
                loci_fitness.Breadcrumb(
                    x=bx,
                    y=by,
                    z=0.14,
                    initial_novelty=1.0,
                    current_novelty=1.0,
                    visits=1,
                    step_idx=0,
                )
            ]
        )
        gray_img = render_with(
            [
                loci_fitness.Breadcrumb(
                    x=bx,
                    y=by,
                    z=0.14,
                    initial_novelty=1.0,
                    current_novelty=0.0,
                    visits=4,
                    step_idx=0,
                )
            ]
        )
    finally:
        renderer.close()

    cyan_diff = np.abs(cyan_img.astype(np.int16) - base_img.astype(np.int16)).sum(axis=-1)
    gray_diff = np.abs(gray_img.astype(np.int16) - base_img.astype(np.int16)).sum(axis=-1)
    cyan_mask = cyan_diff > 20
    gray_mask = gray_diff > 10
    assert cyan_mask.sum() > 25, "expected visible cyan breadcrumb pixels"
    assert gray_mask.sum() > 15, "expected visible slate-gray breadcrumb pixels"

    cyan_px = cyan_img[cyan_mask].astype(np.float32)
    gray_px = gray_img[gray_mask].astype(np.float32)
    cyan_sat = float((cyan_px[:, 2] - cyan_px[:, 0]).mean())
    gray_sat = float((gray_px[:, 2] - gray_px[:, 0]).mean())
    cyan_lum = float(cyan_px.mean())
    gray_lum = float(gray_px.mean())

    assert cyan_sat > 55.0, f"cyan breadcrumb lacks cyan saturation: {cyan_sat:.1f}"
    assert gray_sat < cyan_sat - 35.0, f"gray breadcrumb not desaturated: {gray_sat:.1f}"
    assert cyan_lum > gray_lum + 20.0, (
        f"cyan ({cyan_lum:.1f}) not brighter than gray ({gray_lum:.1f})"
    )


def test_loci_novelty_tracker_real_engine() -> None:
    """LociNoveltyTracker runs real LocalLociClient/PredictThenRetrieve/WorldState/QueryStats."""
    cfg = loci_fitness.LociNoveltyConfig(vector_size=32, beta=0.25)
    tracker = loci_fitness.LociNoveltyTracker(cfg)
    tracker.reset_episode(0)

    assert isinstance(tracker.client, LocalLociClient)
    first_client = tracker.client

    emb_a = np.zeros(32, dtype=np.float32)
    emb_a[0] = 1.0
    emb_a[4] = 0.35
    emb_a /= np.linalg.norm(emb_a)

    step1 = tracker.observe(emb_a, wx=-2.5, wy=-2.5, wz=0.30, sim_time_ms=0)
    assert isinstance(tracker.client.last_query_stats, QueryStats)
    step2 = tracker.observe(emb_a, wx=-2.5, wy=-2.5, wz=0.30, sim_time_ms=500)

    assert step1.novelty > step2.novelty
    assert step1.novelty > 0.8
    assert step2.novelty < 0.25
    assert len(tracker.breadcrumbs) == 1
    assert tracker.breadcrumbs[0].visits == 2
    assert tracker.breadcrumbs[0].current_novelty < tracker.breadcrumbs[0].initial_novelty

    emb_b = np.zeros(32, dtype=np.float32)
    emb_b[1] = 1.0
    emb_b[8] = 0.25
    emb_b /= np.linalg.norm(emb_b)
    step3 = tracker.observe(emb_b, wx=-2.1, wy=2.1, wz=0.30, sim_time_ms=1000)
    assert step3.novelty > step2.novelty
    assert len(tracker.breadcrumbs) == 2

    # Episodic reset creates fresh client while preserving cumulative stats.
    tracker.reset_episode(1)
    assert isinstance(tracker.client, LocalLociClient)
    assert tracker.client is not first_client
    assert tracker.episode_stored_states == 0

    step4 = tracker.observe(emb_a, wx=-2.5, wy=-2.5, wz=0.30, sim_time_ms=0)
    assert step4.stored_states_episode == 1
    assert step4.total_stored_states == 4
    assert tracker.total_queries == 4
    assert tracker.total_stored_states == 4

    summary = tracker.summary()
    assert summary["total_queries"] == 4
    assert summary["total_stored_states"] == 4
    assert summary["mean_latency_ms"] > 0.0
    assert summary["p50_latency_ms"] > 0.0
    assert summary["p95_latency_ms"] >= summary["p50_latency_ms"]


def test_env_gymnasium_and_reward_isolation() -> None:
    """Env returns finite matching observations and strictly isolates sparse Baseline rewards."""
    base_env = env_mod.QuadrupedMazeEnv(use_loci=False, max_steps=120, control_substeps=30)
    loci_cfg = loci_fitness.LociNoveltyConfig(beta=0.25)
    loci_env = env_mod.QuadrupedMazeEnv(
        use_loci=True, loci_config=loci_cfg, max_steps=120, control_substeps=30
    )

    required_info = {
        "sparse_reward",
        "intrinsic_reward",
        "novelty",
        "room_id",
        "rooms_visited_count",
        "solved",
        "retrieval_latency_ms",
        "stored_states_episode",
        "total_stored_states",
    }

    try:
        obs_b, _ = base_env.reset(seed=0)
        obs_l, _ = loci_env.reset(seed=0)
        assert obs_b.shape == base_env.observation_space.shape
        assert obs_l.shape == loci_env.observation_space.shape
        assert np.all(np.isfinite(obs_b))
        assert np.all(np.isfinite(obs_l))

        for action in (0, 1, 2):
            obs_b, rew_b, term_b, trunc_b, info_b = base_env.step(action)
            assert np.all(np.isfinite(obs_b))
            assert required_info.issubset(info_b.keys())
            assert info_b["intrinsic_reward"] == 0.0
            assert info_b["novelty"] == 0.0
            assert np.isclose(rew_b, info_b["sparse_reward"])
            if term_b or trunc_b:
                break

        for action in (0, 1, 2):
            obs_l, rew_l, term_l, trunc_l, info_l = loci_env.step(action)
            assert np.all(np.isfinite(obs_l))
            assert required_info.issubset(info_l.keys())
            assert info_l["novelty"] >= 0.0
            assert np.isclose(info_l["intrinsic_reward"], loci_cfg.beta * info_l["novelty"])
            assert np.isclose(rew_l, info_l["sparse_reward"] + info_l["intrinsic_reward"])
            assert info_l["stored_states_episode"] >= 1
            if term_l or trunc_l:
                break
    finally:
        base_env.close()
        loci_env.close()


def test_ppo_policy_grad_and_update(tmp_path: Path) -> None:
    """ActorCriticMLP passes finite-diff grad check, softmax/act/save-load, and PPO update."""
    rng = np.random.default_rng(42)
    obs_dim = 6
    num_actions = 5
    policy = rl_trainer.ActorCriticMLP(
        obs_dim=obs_dim, num_actions=num_actions, hidden_dim=8, seed=42
    )

    obs = rng.normal(size=(6, obs_dim)).astype(np.float64)
    actions = np.array([0, 2, 4, 1, 3, 2], dtype=np.int64)
    probs, values, cache = policy.forward(obs)
    assert probs.shape == (6, num_actions)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6)
    assert values.shape == (6,)
    assert cache is not None

    # Central finite-difference check on analytical log-prob / value / entropy gradients.
    old_lp = cache["log_probs"][np.arange(6), actions] + rng.uniform(-0.02, 0.02, size=6)
    adv = np.array([0.9, -0.7, 0.4, -0.3, 0.6, -0.5], dtype=np.float64)
    ret = np.array([0.8, -0.2, 0.5, -0.4, 0.1, 0.3], dtype=np.float64)
    grads, metrics = policy.evaluate_and_grad(
        obs=obs,
        actions=actions,
        old_log_probs=old_lp,
        advantages=adv,
        returns=ret,
        clip_eps=0.2,
        entropy_coef=0.015,
        value_coef=0.5,
    )
    assert np.isfinite(metrics["total_loss"])
    eps = 1e-6
    for name in policy.PARAM_NAMES:
        arr = policy.params[name]
        g_ana = grads[name]
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            _, m_pos = policy.evaluate_and_grad(
                obs, actions, old_lp, adv, ret, clip_eps=0.2, entropy_coef=0.015, value_coef=0.5
            )
            arr[idx] = orig - eps
            _, m_neg = policy.evaluate_and_grad(
                obs, actions, old_lp, adv, ret, clip_eps=0.2, entropy_coef=0.015, value_coef=0.5
            )
            arr[idx] = orig
            g_num = (m_pos["total_loss"] - m_neg["total_loss"]) / (2.0 * eps)
            assert np.isclose(g_ana[idx], g_num, rtol=1e-4, atol=1e-6), (
                f"grad mismatch for {name}{idx}: analytical={g_ana[idx]}, numerical={g_num}"
            )

    act_a, lp_a, val_a = policy.act(obs[0], rng=np.random.default_rng(7), deterministic=True)
    act_b, lp_b, val_b = policy.act(obs[0], rng=np.random.default_rng(99), deterministic=True)
    assert act_a == act_b
    assert np.isclose(lp_a, lp_b)
    assert np.isclose(val_a, val_b)

    # Save / load round-trip (saved as float32).
    obs_mean = rng.normal(size=(obs_dim,)).astype(np.float32)
    obs_std = (np.abs(rng.normal(size=(obs_dim,))) + 0.5).astype(np.float32)
    ckpt = tmp_path / "policy.npz"
    policy.save_npz(ckpt, obs_mean, obs_std, {"condition": "test", "seed": 42})
    loaded, loaded_mean, loaded_std, loaded_meta = rl_trainer.ActorCriticMLP.load_npz(ckpt)
    probs_loaded, values_loaded, _ = loaded.forward(obs)
    assert np.allclose(probs, probs_loaded, rtol=1e-5, atol=1e-6)
    assert np.allclose(values, values_loaded, rtol=1e-5, atol=1e-6)
    assert np.allclose(obs_mean, loaded_mean, rtol=1e-6, atol=1e-6)
    assert np.allclose(obs_std, loaded_std, rtol=1e-6, atol=1e-6)
    assert loaded_meta["condition"] == "test"

    # Snapshot weights before PPO update, then verify update mutates parameters.
    before = policy.copy_params()
    rollout = {
        "obs": obs,
        "actions": actions,
        "log_probs": old_lp,
        "advantages": adv,
        "returns": ret,
    }
    cfg = rl_trainer.PPOConfig(ppo_epochs=1, minibatch_size=6, lr=1e-2)
    stats = policy.ppo_update(rollout, cfg, rng=np.random.default_rng(123))
    for key in ("policy_loss", "value_loss", "entropy", "clip_frac", "approx_kl"):
        assert key in stats
        assert np.isfinite(stats[key])
    assert any(not np.allclose(before[k], policy.params[k]) for k in before)


def test_render_frame_shape() -> None:
    """visualize.render_composite_frame outputs a (720, 1280, 3) uint8 composite frame."""
    left = np.full((486, 640, 3), 24, dtype=np.uint8)
    right = np.full((486, 640, 3), 36, dtype=np.uint8)
    telemetry = {
        "sim_time_s": 5.4,
        "max_steps": 120,
        "playback_label": "1.1x REAL-TIME",
        "spec_badge": "8-SEED PPO · MUJOCO 4.2 · LOCI 0.4.0",
        "baseline_room": 1,
        "baseline_rooms_visited": [1],
        "baseline_xy": (-2.8, -2.6),
        "baseline_trajectory": [(-3.0, -3.0), (-2.8, -2.6)],
        "baseline_solved": False,
        "baseline_status": "EXPLORING",
        "loci_room": 3,
        "loci_rooms_visited": [1, 2, 3],
        "loci_xy": (1.8, 2.5),
        "loci_trajectory": [(-3.0, -3.0), (-1.2, 2.2), (1.8, 2.5)],
        "loci_solved": False,
        "loci_status": "EXPLORING",
        "loci_novelty": 0.74,
        "novelty_trace": [0.95, 0.88, 0.42, 0.74],
        "room_events": [(0, 1), (1, 2), (2, 3)],
    }
    frame = visualize.render_composite_frame(left, right, telemetry)
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (720, 1280, 3)
    assert frame.dtype == np.uint8
