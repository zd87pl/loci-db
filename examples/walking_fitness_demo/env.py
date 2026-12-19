"""Gymnasium environment wrapping the MuJoCo quadruped in the 4-room maze.

Enforces a fair ablation between Baseline RL (sparse task reward only) and
LOCI-Fitness RL (sparse task reward + real LOCI predict-then-retrieve novelty).
Both conditions share the exact same 26-D observation space, Discrete(5)
trotting command space, physics parameters, and episode termination logic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .loci_fitness import (
    _FOURIER_FREQ_HI,
    _POS_SCALE,
    _VEL_HEAD_SCALE,
    LociNoveltyConfig,
    LociNoveltyTracker,
)
from .robot_scene import (
    ARENA_MAX,
    ARENA_MIN,
    GOAL_POS,
    GOAL_RADIUS,
    ROOM_CENTERS,
    SIM_TIMESTEP,
    START_POS,
    START_YAW,
    WALL_GEOM_GROUP,
    TrottingCPGController,
    add_breadcrumbs_to_scene,
    build_scene_xml,
    get_robot_pose,
    normalize_pos,
    room_id_at,
)

NUM_RAYS = 16
MAX_RAY_DIST = 5.0
OBS_DIM = 26
RAY_HEIGHT_M = 0.30
_FALL_ANGLE_RAD = 1.13
_FALL_MIN_Z = 0.12
_SETTLE_SUBSTEPS = 16
_ARENA_HALF = (ARENA_MAX - ARENA_MIN) * 0.5
_ARENA_CENTER = (ARENA_MAX + ARENA_MIN) * 0.5
_LANDMARK_SIGMA_SQ_2 = 2.0 * (1.40**2)

# Discrete(5) -> (forward velocity m/s, yaw rate rad/s)
ACTION_MAP: tuple[tuple[float, float], ...] = (
    (0.78, 0.00),  # 0: forward
    (0.58, 0.72),  # 1: slight_left
    (0.58, -0.72),  # 2: slight_right
    (0.18, 1.45),  # 3: turn_left
    (0.18, -1.45),  # 4: turn_right
)
ACTION_NAMES: tuple[str, ...] = (
    "forward",
    "slight_left",
    "slight_right",
    "turn_left",
    "turn_right",
)

# Precomputed ray unit angles around the robot (ego) and world frame.
_RAY_ANGLES = np.linspace(0.0, 2.0 * math.pi, NUM_RAYS, endpoint=False, dtype=np.float64)
_RAY_COS = np.cos(_RAY_ANGLES)
_RAY_SIN = np.sin(_RAY_ANGLES)
_WORLD_RAY_DIRS = np.stack([_RAY_COS, _RAY_SIN, np.zeros_like(_RAY_COS)], axis=1)
_ROOM_XY = np.asarray([ROOM_CENTERS[idx] for idx in (1, 2, 3, 4)], dtype=np.float64)
_WALL_RAY_GEOMGROUP = np.zeros(6, dtype=np.uint8)
_WALL_RAY_GEOMGROUP[WALL_GEOM_GROUP] = 1


class QuadrupedMazeEnv(gym.Env[np.ndarray, int]):
    """Four-room MuJoCo quadruped navigation maze with optional LOCI novelty."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        use_loci: bool = True,
        variant: str | None = None,
        loci_config: LociNoveltyConfig | None = None,
        control_substeps: int = 90,
        max_steps: int = 120,
        goal_reward: float = 25.0,
        step_penalty: float = -0.005,
        fall_penalty: float = -5.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.use_loci = bool(use_loci)
        self.variant = variant if variant is not None else ("loci" if self.use_loci else "baseline")
        self.loci_config = loci_config if loci_config is not None else LociNoveltyConfig()
        self.control_substeps = int(control_substeps)
        self.max_steps = int(max_steps)
        self.goal_reward = float(goal_reward)
        self.step_penalty = float(step_penalty)
        self.fall_penalty = float(fall_penalty)
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(len(ACTION_MAP))
        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )

        xml = build_scene_xml(variant=self.variant)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.controller = TrottingCPGController(self.model)

        self._torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._free_qpos_adr, self._free_dof_adr = self._find_free_joint_addresses()
        self._init_z = float(self.model.qpos0[self._free_qpos_adr + 2])
        self._step_dt_ms = max(1, round(self.control_substeps * SIM_TIMESTEP * 1000.0))

        self.tracker: LociNoveltyTracker | None = (
            LociNoveltyTracker(self.loci_config) if self.use_loci else None
        )
        self._episode_idx = 0

        # Reusable scratch buffers for zero-allocation mj_ray calls.
        self._ray_origin = np.zeros(3, dtype=np.float64)
        self._ray_dir = np.zeros(3, dtype=np.float64)
        self._geom_id_out = np.zeros(1, dtype=np.int32)

        # Episode state & metrics.
        self.step_count = 0
        self.rooms_visited: set[int] = set()
        self.solved = False
        self.task_return = 0.0
        self.intrinsic_return = 0.0
        self.total_return = 0.0
        self.novel_history: list[float] = []
        self.trajectory: list[tuple[float, float, float]] = []
        self._last_info: dict[str, Any] = {}

        # Lazily instantiated only if render_mode == "rgb_array" and render() is called.
        self._renderer: mujoco.Renderer | None = None
        self._render_cam: mujoco.MjvCamera | None = None

    def _find_free_joint_addresses(self) -> tuple[int, int]:
        for jnt_id in range(self.model.njnt):
            if self.model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
                return int(self.model.jnt_qposadr[jnt_id]), int(self.model.jnt_dofadr[jnt_id])
        return 0, 0

    def _cast_rays(self, x: float, y: float, yaw: float, *, world_frame: bool) -> np.ndarray:
        """Cast 16 horizontal mj_ray rangefinders strictly against arena walls."""
        self._ray_origin[0] = x
        self._ray_origin[1] = y
        self._ray_origin[2] = RAY_HEIGHT_M
        distances = np.empty(NUM_RAYS, dtype=np.float64)

        if world_frame:
            for i in range(NUM_RAYS):
                dist = mujoco.mj_ray(
                    self.model,
                    self.data,
                    self._ray_origin,
                    _WORLD_RAY_DIRS[i],
                    _WALL_RAY_GEOMGROUP,
                    1,
                    -1,
                    self._geom_id_out,
                )
                if dist < 0.0 or dist > MAX_RAY_DIST:
                    distances[i] = 1.0
                else:
                    distances[i] = dist / MAX_RAY_DIST
        else:
            cy = math.cos(yaw)
            sy = math.sin(yaw)
            self._ray_dir[2] = 0.0
            for i in range(NUM_RAYS):
                lx = float(_RAY_COS[i])
                ly = float(_RAY_SIN[i])
                self._ray_dir[0] = cy * lx - sy * ly
                self._ray_dir[1] = sy * lx + cy * ly
                dist = mujoco.mj_ray(
                    self.model,
                    self.data,
                    self._ray_origin,
                    self._ray_dir,
                    _WALL_RAY_GEOMGROUP,
                    1,
                    -1,
                    self._geom_id_out,
                )
                if dist < 0.0 or dist > MAX_RAY_DIST:
                    distances[i] = 1.0
                else:
                    distances[i] = dist / MAX_RAY_DIST
        return distances

    def _get_world_and_local_vel(self, yaw: float) -> tuple[float, float, float, float, float]:
        qvel_adr = self._free_dof_adr
        vx_w = float(self.data.qvel[qvel_adr])
        vy_w = float(self.data.qvel[qvel_adr + 1])
        yaw_rate = float(self.data.qvel[qvel_adr + 5])
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        vx_l = cy * vx_w + sy * vy_w
        vy_l = -sy * vx_w + cy * vy_w
        return vx_w, vy_w, vx_l, vy_l, yaw_rate

    def _build_obs(self, x: float, y: float, yaw: float, roll: float, pitch: float) -> np.ndarray:
        ego_rays = self._cast_rays(x, y, yaw, world_frame=False)
        nx_sym = max(-1.0, min(1.0, (x - _ARENA_CENTER) / _ARENA_HALF))
        ny_sym = max(-1.0, min(1.0, (y - _ARENA_CENTER) / _ARENA_HALF))
        _, _, vx_l, vy_l, yaw_rate = self._get_world_and_local_vel(yaw)
        elapsed_frac = self.step_count / max(1, self.max_steps)

        obs = np.empty(OBS_DIM, dtype=np.float32)
        obs[:NUM_RAYS] = ego_rays
        obs[16] = nx_sym
        obs[17] = ny_sym
        obs[18] = math.sin(yaw)
        obs[19] = math.cos(yaw)
        obs[20] = max(-2.0, min(2.0, vx_l))
        obs[21] = max(-2.0, min(2.0, vy_l))
        obs[22] = max(-4.0, min(4.0, yaw_rate))
        obs[23] = max(-2.0, min(2.0, roll))
        obs[24] = max(-2.0, min(2.0, pitch))
        obs[25] = elapsed_frac
        return obs

    def _build_embedding(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        vx_w: float,
        vy_w: float,
    ) -> np.ndarray:
        """Build a 32-D heading-robust, L2-normalized spatial embedding for LOCI."""
        world_rays = self._cast_rays(x, y, yaw, world_frame=True)
        centered_rays = (world_rays - 0.5) * 2.0

        nx, ny, _ = normalize_pos(x, y, z)
        nx_sym = 2.0 * nx - 1.0
        ny_sym = 2.0 * ny - 1.0

        dx_rooms = _ROOM_XY[:, 0] - x
        dy_rooms = _ROOM_XY[:, 1] - y
        landmarks = np.exp(-(dx_rooms * dx_rooms + dy_rooms * dy_rooms) / _LANDMARK_SIGMA_SQ_2)
        landmarks = landmarks - 0.20

        emb = np.empty(32, dtype=np.float64)
        emb[:16] = centered_rays * 0.28
        emb[16] = nx_sym * _POS_SCALE
        emb[17] = ny_sym * _POS_SCALE
        emb[18:22] = landmarks * 0.35
        emb[22] = max(-1.0, min(1.0, vx_w)) * _VEL_HEAD_SCALE
        emb[23] = max(-1.0, min(1.0, vy_w)) * _VEL_HEAD_SCALE
        emb[24] = math.sin(yaw) * _VEL_HEAD_SCALE
        emb[25] = math.cos(yaw) * _VEL_HEAD_SCALE

        two_pi = 2.0 * math.pi
        emb[26] = math.sin(_FOURIER_FREQ_HI * nx)
        emb[27] = math.cos(_FOURIER_FREQ_HI * nx)
        emb[28] = math.sin(_FOURIER_FREQ_HI * ny)
        emb[29] = math.cos(_FOURIER_FREQ_HI * ny)
        emb[30] = math.sin(two_pi * nx) * 0.65
        emb[31] = math.sin(two_pi * ny) * 0.65

        norm = float(np.linalg.norm(emb))
        if norm > 1e-12:
            emb /= norm
        return emb

    def _set_start_pose(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        qa = self._free_qpos_adr
        self.data.qpos[qa] = START_POS[0]
        self.data.qpos[qa + 1] = START_POS[1]
        self.data.qpos[qa + 2] = self._init_z
        half_yaw = 0.5 * START_YAW
        self.data.qpos[qa + 3] = math.cos(half_yaw)
        self.data.qpos[qa + 4] = 0.0
        self.data.qpos[qa + 5] = 0.0
        self.data.qpos[qa + 6] = math.sin(half_yaw)
        self.data.qvel[:] = 0.0
        self.controller.reset()
        mujoco.mj_forward(self.model, self.data)

        for _ in range(_SETTLE_SUBSTEPS):
            self.data.ctrl[:] = self.controller.compute_ctrl(self.data, 0.0, 0.0, SIM_TIMESTEP)
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options

        self._set_start_pose()
        x, y, z, roll, pitch, yaw = get_robot_pose(self.model, self.data)
        room_id = room_id_at(x, y)

        self.step_count = 0
        self.rooms_visited = {room_id}
        self.solved = False
        self.task_return = 0.0
        self.intrinsic_return = 0.0
        self.total_return = 0.0
        self.novel_history = []
        self.trajectory = [(x, y, z)]

        if self.tracker is not None:
            self.tracker.reset_episode(self._episode_idx)
        self._episode_idx += 1

        stored_total = self.tracker.total_stored_states if self.tracker is not None else 0
        info = {
            "sparse_reward": 0.0,
            "intrinsic_reward": 0.0,
            "novelty": 0.0,
            "room_id": room_id,
            "rooms_visited_count": len(self.rooms_visited),
            "solved": False,
            "retrieval_latency_ms": 0.0,
            "query_candidates": 0,
            "stored_states_episode": 0,
            "total_stored_states": stored_total,
        }
        self._last_info = info
        return self._build_obs(x, y, yaw, roll, pitch), info

    def _run_action_physics(
        self,
        action: int,
        frame_hook: Callable[[int], None] | None = None,
        frame_stride: int = 6,
    ) -> None:
        v_cmd, yaw_cmd = ACTION_MAP[int(action)]
        stride = max(1, int(frame_stride))
        for substep in range(self.control_substeps):
            self.data.ctrl[:] = self.controller.compute_ctrl(
                self.data, v_cmd, yaw_cmd, SIM_TIMESTEP
            )
            mujoco.mj_step(self.model, self.data)
            if frame_hook is not None and (substep % stride == 0):
                frame_hook(substep)

    def _finalize_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        x, y, z, roll, pitch, yaw = get_robot_pose(self.model, self.data)
        pose_finite = all(math.isfinite(v) for v in (x, y, z, roll, pitch, yaw))
        if not pose_finite:
            x, y, z, roll, pitch, yaw = (
                self.trajectory[-1][0] if self.trajectory else START_POS[0],
                self.trajectory[-1][1] if self.trajectory else START_POS[1],
                0.0,
                0.0,
                0.0,
                0.0,
            )

        self.step_count += 1
        room_id = room_id_at(x, y)
        self.rooms_visited.add(room_id)
        self.trajectory.append((x, y, z))

        dist_goal = math.hypot(x - GOAL_POS[0], y - GOAL_POS[1])
        fell = (
            (not pose_finite)
            or abs(roll) > _FALL_ANGLE_RAD
            or abs(pitch) > _FALL_ANGLE_RAD
            or z < _FALL_MIN_Z
        )
        reached_goal = (not fell) and dist_goal <= GOAL_RADIUS

        # Strict Baseline reward isolation: sparse task reward only.
        sparse_reward = self.step_penalty
        terminated = False
        if reached_goal:
            sparse_reward += self.goal_reward
            self.solved = True
            terminated = True
        elif fell:
            sparse_reward += self.fall_penalty
            terminated = True
        truncated = (not terminated) and (self.step_count >= self.max_steps)

        vx_w, vy_w, _, _, _ = self._get_world_and_local_vel(yaw)
        if self.use_loci and self.tracker is not None:
            emb = self._build_embedding(x, y, z, yaw, vx_w, vy_w)
            ns = self.tracker.observe(
                emb,
                x,
                y,
                z,
                sim_time_ms=self.step_count * self._step_dt_ms,
            )
            novelty = ns.novelty
            intrinsic_reward = ns.weighted_bonus
            latency_ms = ns.retrieval_latency_ms
            query_candidates = ns.query_candidates
            stored_ep = ns.stored_states_episode
            stored_total = ns.total_stored_states
        else:
            novelty = 0.0
            intrinsic_reward = 0.0
            latency_ms = 0.0
            query_candidates = 0
            stored_ep = 0
            stored_total = 0

        total_reward = sparse_reward + intrinsic_reward
        self.task_return += sparse_reward
        self.intrinsic_return += intrinsic_reward
        self.total_return += total_reward
        self.novel_history.append(novelty)

        info: dict[str, Any] = {
            "sparse_reward": float(sparse_reward),
            "intrinsic_reward": float(intrinsic_reward),
            "novelty": float(novelty),
            "room_id": room_id,
            "rooms_visited_count": len(self.rooms_visited),
            "solved": bool(self.solved),
            "fell": bool(fell),
            "dist_to_goal": float(dist_goal),
            "retrieval_latency_ms": float(latency_ms),
            "query_candidates": int(query_candidates),
            "stored_states_episode": int(stored_ep),
            "total_stored_states": int(stored_total),
        }
        self._last_info = info
        obs = self._build_obs(x, y, yaw, roll, pitch)
        return obs, float(total_reward), bool(terminated), bool(truncated), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(int(action)):
            raise ValueError(f"Invalid action {action!r}; expected 0..{len(ACTION_MAP) - 1}")
        self._run_action_physics(int(action))
        return self._finalize_step()

    def step_with_frames(
        self,
        action: int,
        renderer: mujoco.Renderer,
        camera: mujoco.MjvCamera,
        frame_stride: int = 6,
        pulse_phase_offset: float = 0.0,
        camera_updater: Callable[[mujoco.MjvCamera, float, float, float], None] | None = None,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any], list[np.ndarray]]:
        """Execute one RL step while capturing offscreen RGB frames with live breadcrumbs."""
        if not self.action_space.contains(int(action)):
            raise ValueError(f"Invalid action {action!r}; expected 0..{len(ACTION_MAP) - 1}")

        frames: list[np.ndarray] = []

        def _capture(substep: int) -> None:
            if camera_updater is not None:
                px, py, pz, _, _, _ = get_robot_pose(self.model, self.data)
                camera_updater(camera, px, py, pz)
            renderer.update_scene(self.data, camera=camera)
            if self.use_loci and self.tracker is not None and self.tracker.breadcrumbs:
                phase = pulse_phase_offset + substep * SIM_TIMESTEP * 3.0
                add_breadcrumbs_to_scene(
                    renderer.scene, self.tracker.breadcrumbs, pulse_phase=phase
                )
            frames.append(renderer.render().copy())

        self._run_action_physics(int(action), frame_hook=_capture, frame_stride=frame_stride)
        obs, reward, terminated, truncated, info = self._finalize_step()
        return obs, reward, terminated, truncated, info, frames

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._render_cam = mujoco.MjvCamera()
            self._render_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._render_cam.distance = 6.2
            self._render_cam.elevation = -38.0
            self._render_cam.azimuth = 135.0
        px, py, pz, _, _, _ = get_robot_pose(self.model, self.data)
        if self._render_cam is None:
            raise RuntimeError("Render camera was not initialized")
        self._render_cam.lookat[:] = (px * 0.55, py * 0.55, pz * 0.35 + 0.12)
        self._renderer.update_scene(self.data, camera=self._render_cam)
        if self.use_loci and self.tracker is not None and self.tracker.breadcrumbs:
            add_breadcrumbs_to_scene(
                self._renderer.scene,
                self.tracker.breadcrumbs,
                pulse_phase=self.step_count * 0.25,
            )
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()
