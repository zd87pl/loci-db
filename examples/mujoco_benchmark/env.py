"""Headless Gymnasium multi-room mobile robot environment backed by MuJoCo."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .scene import (
    ARENA_HALF_SIZE,
    OBJECT_SPECS,
    PATROL_LAYOUTS,
    RL_SPAWN_POS,
    build_mjcf_xml,
    is_walkable,
    room_for_xy,
)

# Discrete differential-drive action table: (forward_scale, angular_scale).
_ACTION_MAP: dict[int, tuple[float, float]] = {
    0: (1.0, 0.0),  # forward
    1: (0.78, 0.85),  # forward_left
    2: (0.78, -0.85),  # forward_right
    3: (0.0, 1.0),  # turn_left
    4: (0.0, -1.0),  # turn_right
}

_WHEEL_RADIUS = 0.068
_WHEEL_BASE = 0.410
_LIDAR_HEIGHT = 0.20
_HIDDEN_Z = -5.0


def _wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(slots=True)
class EnvConfig:
    """Configuration for ``MultiRoomRobotEnv``."""

    pov_width: int = 160
    pov_height: int = 120
    overview_width: int = 640
    overview_height: int = 540
    num_lidar_rays: int = 16
    lidar_max_range: float = 6.5
    max_steps: int = 120
    substeps: int = 12
    timestep: float = 0.02
    forward_speed: float = 1.65
    turn_rate: float = 2.6
    robot_accent_rgba: str = "0.13 0.83 0.93 1.0"
    target_pos: tuple[float, float] | None = None
    target_radius: float = 0.90
    sparse_step_penalty: float = -0.01
    goal_reward: float = 10.0
    grid_cell_size: float = 0.50
    initial_layout: dict[str, tuple[float, float] | None] | None = None


class MultiRoomRobotEnv(gym.Env[np.ndarray, int]):
    """Pure-Python 3D multi-room differential-drive mobile robot environment.

    Uses MuJoCo for rigid-body wall/prop/object collisions, 360-degree lidar
    raycasting, line-of-sight camera frustum occlusion checks, and headless RGB
    rendering for both first-person ``robot_pov`` and elevated ``overview`` views.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 24}

    def __init__(
        self,
        config: EnvConfig | None = None,
        *,
        render_mode: str = "rgb_array",
    ) -> None:
        super().__init__()
        self.config = config if config is not None else EnvConfig()
        self.render_mode = render_mode

        if self.config.num_lidar_rays < 4:
            raise ValueError("num_lidar_rays must be >= 4")
        if self.config.grid_cell_size <= 0.0:
            raise ValueError("grid_cell_size must be positive")

        xml = build_mjcf_xml(
            robot_accent_rgba=self.config.robot_accent_rgba,
            target_marker=self.config.target_pos,
            offscreen_width=max(640, self.config.overview_width, self.config.pov_width),
            offscreen_height=max(540, self.config.overview_height, self.config.pov_height),
            include_room_props=True,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.model.opt.timestep = float(self.config.timestep)
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo ids and qpos/dof addresses once for speed.
        self._robot_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot"))
        self._bumper_geom_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "robot_bumper")
        )
        self._pov_cam_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "robot_pov")
        )
        self._overview_cam_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
        )

        self._qadr_x = int(self.model.jnt_qposadr[self._jnt_id("robot_x")])
        self._qadr_y = int(self.model.jnt_qposadr[self._jnt_id("robot_y")])
        self._qadr_yaw = int(self.model.jnt_qposadr[self._jnt_id("robot_yaw")])
        self._qadr_wl = int(self.model.jnt_qposadr[self._jnt_id("wheel_left_joint")])
        self._qadr_wr = int(self.model.jnt_qposadr[self._jnt_id("wheel_right_joint")])

        self._dadr_x = int(self.model.jnt_dofadr[self._jnt_id("robot_x")])
        self._dadr_y = int(self.model.jnt_dofadr[self._jnt_id("robot_y")])
        self._dadr_yaw = int(self.model.jnt_dofadr[self._jnt_id("robot_yaw")])

        self._act_vx = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_vx"))
        self._act_vy = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_vy"))
        self._act_wz = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_wz"))

        # Semantic mocap objects: name -> (body_id, mocap_id).
        self._objects: dict[str, tuple[int, int]] = {}
        self._object_positions: dict[str, tuple[float, float] | None] = {}
        for name in OBJECT_SPECS:
            body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            mocap_id = int(self.model.body_mocapid[body_id])
            if mocap_id < 0:
                raise RuntimeError(f"Expected semantic object '{name}' to be a mocap body.")
            self._objects[name] = (body_id, mocap_id)
            self._object_positions[name] = None

        self._lidar_angles = np.linspace(
            0.0, 2.0 * math.pi, self.config.num_lidar_rays, endpoint=False, dtype=np.float64
        )
        self._ray_geomid_buf = np.zeros(1, dtype=np.int32)
        self._total_walkable_cells = self._compute_total_walkable_cells()

        # Lazy renderer cache keyed by (width, height).
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

        # Gymnasium spaces: observation strictly excludes target coordinates.
        self.action_space = spaces.Discrete(5)
        obs_dim = self.config.num_lidar_rays + 4
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Episode tracking state.
        self._step_count = 0
        self._visited_cells: set[tuple[int, int]] = set()
        self._visited_rooms: set[str] = set()
        self._last_lidar = np.full(
            self.config.num_lidar_rays, self.config.lidar_max_range, dtype=np.float32
        )

        default_layout = (
            dict(self.config.initial_layout)
            if self.config.initial_layout is not None
            else dict(PATROL_LAYOUTS[1])
        )
        self.set_object_layout(default_layout)
        self.set_pose(RL_SPAWN_POS[0], RL_SPAWN_POS[1], 0.0)

    def _jnt_id(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name))

    def _compute_total_walkable_cells(self) -> int:
        """Count walkable coverage grid cells using ``config.grid_cell_size``."""
        cell = self.config.grid_cell_size
        n_axis = int(round((2.0 * ARENA_HALF_SIZE) / cell))
        count = 0
        for ix in range(n_axis):
            cx = -ARENA_HALF_SIZE + (ix + 0.5) * cell
            for iy in range(n_axis):
                cy = -ARENA_HALF_SIZE + (iy + 0.5) * cell
                if is_walkable(cx, cy, margin=0.22):
                    count += 1
        return max(count, 1)

    @property
    def total_walkable_cells(self) -> int:
        """Total walkable coverage cells in the arena."""
        return self._total_walkable_cells

    def _xy_to_cell(self, x: float, y: float) -> tuple[int, int]:
        cell = self.config.grid_cell_size
        ix = int(math.floor((x + ARENA_HALF_SIZE) / cell))
        iy = int(math.floor((y + ARENA_HALF_SIZE) / cell))
        return (ix, iy)

    def _mark_visited(self, x: float, y: float) -> str:
        self._visited_cells.add(self._xy_to_cell(x, y))
        room = room_for_xy(x, y)
        self._visited_rooms.add(room)
        return room

    def _coverage_pct(self) -> float:
        pct = 100.0 * len(self._visited_cells) / float(self._total_walkable_cells)
        return min(100.0, pct)

    def _get_obs(self, ray_ranges: np.ndarray | None = None) -> np.ndarray:
        lidar = self._last_lidar if ray_ranges is None else ray_ranges
        x, y, _, yaw = self.get_pose()
        norm_lidar = np.clip(
            2.0 * (lidar.astype(np.float64) / self.config.lidar_max_range) - 1.0,
            -1.0,
            1.0,
        )
        pose_feat = np.array(
            [
                np.clip(x / ARENA_HALF_SIZE, -1.0, 1.0),
                np.clip(y / ARENA_HALF_SIZE, -1.0, 1.0),
                math.cos(yaw),
                math.sin(yaw),
            ],
            dtype=np.float64,
        )
        return np.concatenate([norm_lidar, pose_feat]).astype(np.float32)

    def _check_robot_collision(self) -> bool:
        """Return True if the robot bumper is in contact with any obstacle."""
        for i in range(int(self.data.ncon)):
            contact = self.data.contact[i]
            if contact.geom1 == self._bumper_geom_id or contact.geom2 == self._bumper_geom_id:
                return True
        return False

    def _build_info(
        self, *, collided: bool, target_dist: float, goal_reached: bool
    ) -> dict[str, Any]:
        pose = self.get_pose()
        room = room_for_xy(pose[0], pose[1])
        return {
            "pose": pose,
            "room": room,
            "ray_ranges": self._last_lidar.copy(),
            "collided": bool(collided),
            "target_dist": float(target_dist),
            "goal_reached": bool(goal_reached),
            "visited_cells": len(self._visited_cells),
            "visited_rooms": sorted(self._visited_rooms),
            "coverage_pct": float(self._coverage_pct()),
            "step_count": int(self._step_count),
        }

    def _target_distance(self, x: float, y: float) -> tuple[float, bool]:
        if self.config.target_pos is None:
            return (float("inf"), False)
        tx, ty = self.config.target_pos
        dist = math.hypot(x - tx, y - ty)
        return (dist, dist <= self.config.target_radius)

    def set_object_layout(self, layout: dict[str, tuple[float, float] | None]) -> None:
        """Move or hide semantic objects live via ``data.mocap_pos`` (no XML reload)."""
        for name, (_, mocap_id) in self._objects.items():
            pos = layout.get(name) if name in layout else self._object_positions.get(name)
            if pos is None:
                self.data.mocap_pos[mocap_id] = (0.0, 0.0, _HIDDEN_Z)
                self._object_positions[name] = None
            else:
                ox, oy = float(pos[0]), float(pos[1])
                self.data.mocap_pos[mocap_id] = (ox, oy, 0.0)
                self._object_positions[name] = (ox, oy)
        mujoco.mj_forward(self.model, self.data)

    def get_object_positions(self) -> dict[str, tuple[float, float] | None]:
        """Return active semantic object XY positions (None if parked/hidden)."""
        return dict(self._object_positions)

    def set_pose(self, x: float, y: float, yaw: float) -> None:
        """Teleport the robot cleanly to ``(x, y, yaw)`` with zero residual velocity."""
        self.data.qpos[self._qadr_x] = float(x)
        self.data.qpos[self._qadr_y] = float(y)
        self.data.qpos[self._qadr_yaw] = _wrap_angle(float(yaw))
        self.data.qvel[self._dadr_x] = 0.0
        self.data.qvel[self._dadr_y] = 0.0
        self.data.qvel[self._dadr_yaw] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._last_lidar = self.get_lidar()

    def get_pose(self) -> tuple[float, float, float, float]:
        """Return robot pose ``(x, y, z, yaw)`` in world coordinates."""
        x = float(self.data.qpos[self._qadr_x])
        y = float(self.data.qpos[self._qadr_y])
        yaw = _wrap_angle(float(self.data.qpos[self._qadr_yaw]))
        return (x, y, 0.0, yaw)

    def get_lidar(self) -> np.ndarray:
        """Cast ``num_lidar_rays`` horizontal MuJoCo rays from the robot lidar puck."""
        x, y, _, yaw = self.get_pose()
        origin = np.array([x, y, _LIDAR_HEIGHT], dtype=np.float64)
        max_r = float(self.config.lidar_max_range)
        ranges = np.full(self.config.num_lidar_rays, max_r, dtype=np.float32)

        for idx, rel_ang in enumerate(self._lidar_angles):
            ang = yaw + float(rel_ang)
            direction = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            self._ray_geomid_buf[0] = -1
            dist = float(
                mujoco.mj_ray(
                    self.model,
                    self.data,
                    origin,
                    direction,
                    None,
                    1,
                    self._robot_body_id,
                    self._ray_geomid_buf,
                )
            )
            if 0.0 <= dist < max_r:
                ranges[idx] = np.float32(dist)
        return ranges

    def visible_objects(
        self,
        max_dist: float = 5.0,
        fov_deg: float = 68.0,
    ) -> list[str]:
        """Return active objects within camera frustum and unobstructed LOS (via ``mj_ray``)."""
        cam_pos = np.asarray(self.data.cam_xpos[self._pov_cam_id], dtype=np.float64)
        cam_mat = np.asarray(self.data.cam_xmat[self._pov_cam_id], dtype=np.float64).reshape(3, 3)
        # In MuJoCo camera coordinates, local -Z is the forward viewing direction.
        forward = -cam_mat[:, 2]
        forward_xy = np.array([forward[0], forward[1]], dtype=np.float64)
        fwd_xy_norm = float(np.linalg.norm(forward_xy))
        if fwd_xy_norm < 1e-8:
            return []
        forward_xy /= fwd_xy_norm

        cos_half_fov = math.cos(math.radians(fov_deg * 0.5))
        seen: list[str] = []

        for name, (body_id, _) in self._objects.items():
            pos = self._object_positions.get(name)
            if pos is None:
                continue
            ox, oy = pos
            spec_h = float(OBJECT_SPECS[name]["height"])  # type: ignore[arg-type]

            dx = ox - float(cam_pos[0])
            dy = oy - float(cam_pos[1])
            dist_xy = math.hypot(dx, dy)
            if dist_xy < 1e-4 or dist_xy > max_dist:
                continue

            cos_ang = (dx * float(forward_xy[0]) + dy * float(forward_xy[1])) / dist_xy
            if cos_ang < cos_half_fov:
                continue

            # Probe center and two vertical samples so partial-edge visibility stays faithful
            # while solid walls, props, and closer objects strictly occlude the target.
            occluded = True
            for z_frac in (0.50, 0.72, 0.30):
                target = np.array([ox, oy, spec_h * z_frac], dtype=np.float64)
                vec = target - cam_pos
                norm = float(np.linalg.norm(vec))
                if norm < 1e-6 or norm > max_dist + 0.5:
                    continue
                unit_dir = vec / norm
                self._ray_geomid_buf[0] = -1
                hit_dist = float(
                    mujoco.mj_ray(
                        self.model,
                        self.data,
                        cam_pos,
                        unit_dir,
                        None,
                        1,
                        self._robot_body_id,
                        self._ray_geomid_buf,
                    )
                )
                hit_geom = int(self._ray_geomid_buf[0])
                if (
                    hit_geom >= 0
                    and int(self.model.geom_bodyid[hit_geom]) == body_id
                    and hit_dist <= max_dist + 0.25
                ):
                    occluded = False
                    break
            if not occluded:
                seen.append(name)

        return sorted(seen)

    def drive_velocity(self, linear_v: float, angular_w: float) -> dict[str, Any]:
        """Step the differential-drive robot using continuous ``(v, w)`` velocity commands."""
        v = float(np.clip(linear_v, -self.config.forward_speed, self.config.forward_speed))
        w = float(np.clip(angular_w, -self.config.turn_rate, self.config.turn_rate))

        collided = False
        dt = float(self.model.opt.timestep)
        v_left = v - w * (_WHEEL_BASE * 0.5)
        v_right = v + w * (_WHEEL_BASE * 0.5)

        for _ in range(self.config.substeps):
            yaw = float(self.data.qpos[self._qadr_yaw])
            self.data.ctrl[self._act_vx] = v * math.cos(yaw)
            self.data.ctrl[self._act_vy] = v * math.sin(yaw)
            self.data.ctrl[self._act_wz] = w
            # Advance wheel hinges cleanly from differential-drive kinematics.
            self.data.qpos[self._qadr_wl] += (v_left / _WHEEL_RADIUS) * dt
            self.data.qpos[self._qadr_wr] += (v_right / _WHEEL_RADIUS) * dt
            mujoco.mj_step(self.model, self.data)
            if self._check_robot_collision():
                collided = True

        # Keep yaw neatly wrapped without resetting contacts or object state.
        self.data.qpos[self._qadr_yaw] = _wrap_angle(float(self.data.qpos[self._qadr_yaw]))
        mujoco.mj_forward(self.model, self.data)

        x, y, _, _ = self.get_pose()
        self._step_count += 1
        self._mark_visited(x, y)
        self._last_lidar = self.get_lidar()
        target_dist, goal_reached = self._target_distance(x, y)
        return self._build_info(
            collided=collided,
            target_dist=target_dist,
            goal_reached=goal_reached,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset episode state, optional layout, and spawn pose."""
        super().reset(seed=seed)
        opts = options or {}

        if "layout" in opts and opts["layout"] is not None:
            self.set_object_layout(opts["layout"])
        elif self.config.initial_layout is not None:
            self.set_object_layout(self.config.initial_layout)

        spawn_pos = opts.get("spawn_pos", RL_SPAWN_POS)
        sx, sy = float(spawn_pos[0]), float(spawn_pos[1])
        syaw = float(opts.get("spawn_yaw", 0.0))
        jitter = float(opts.get("jitter", 0.0))

        if jitter > 0.0:
            for _ in range(12):
                cand_x = sx + float(self.np_random.uniform(-jitter, jitter))
                cand_y = sy + float(self.np_random.uniform(-jitter, jitter))
                if is_walkable(cand_x, cand_y, margin=0.28):
                    sx, sy = cand_x, cand_y
                    break
            syaw = _wrap_angle(syaw + float(self.np_random.uniform(-0.35, 0.35)))

        self._step_count = 0
        self._visited_cells = set()
        self._visited_rooms = set()
        self.data.qpos[self._qadr_wl] = 0.0
        self.data.qpos[self._qadr_wr] = 0.0
        self.set_pose(sx, sy, syaw)
        self._mark_visited(sx, sy)

        target_dist, goal_reached = self._target_distance(sx, sy)
        info = self._build_info(
            collided=self._check_robot_collision(),
            target_dist=target_dist,
            goal_reached=goal_reached,
        )
        return self._get_obs(), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute a discrete differential-drive action."""
        act_idx = int(action)
        if act_idx not in _ACTION_MAP:
            raise ValueError(f"Invalid discrete action {act_idx}; expected 0..4.")

        v_scale, w_scale = _ACTION_MAP[act_idx]
        info = self.drive_velocity(
            v_scale * self.config.forward_speed,
            w_scale * self.config.turn_rate,
        )

        goal_reached = bool(info["goal_reached"])
        reward = float(self.config.sparse_step_penalty)
        if goal_reached:
            reward += float(self.config.goal_reward)

        terminated = goal_reached
        truncated = (not terminated) and (self._step_count >= self.config.max_steps)
        obs = self._get_obs(info["ray_ranges"])
        return obs, reward, terminated, truncated, info

    def _get_renderer(self, width: int, height: int) -> mujoco.Renderer:
        key = (int(width), int(height))
        renderer = self._renderers.get(key)
        if renderer is None:
            if (
                key[0] > self.model.vis.global_.offwidth
                or key[1] > self.model.vis.global_.offheight
            ):
                raise ValueError(
                    f"Requested render size {key} exceeds MJCF offscreen buffer "
                    f"({self.model.vis.global_.offwidth}, {self.model.vis.global_.offheight})."
                )
            renderer = mujoco.Renderer(self.model, height=key[1], width=key[0])
            self._renderers[key] = renderer
        return renderer

    def _render_camera(self, cam_id: int, width: int, height: int) -> np.ndarray:
        renderer = self._get_renderer(width, height)
        renderer.update_scene(self.data, camera=cam_id)
        frame = renderer.render()
        return np.asarray(frame, dtype=np.uint8).copy()

    def render_pov(self, width: int | None = None, height: int | None = None) -> np.ndarray:
        """Render an RGB uint8 frame from the robot's mast camera."""
        w = self.config.pov_width if width is None else int(width)
        h = self.config.pov_height if height is None else int(height)
        return self._render_camera(self._pov_cam_id, w, h)

    def render_overview(self, width: int | None = None, height: int | None = None) -> np.ndarray:
        """Render an elevated 3/4 RGB uint8 overview frame of the entire arena."""
        w = self.config.overview_width if width is None else int(width)
        h = self.config.overview_height if height is None else int(height)
        return self._render_camera(self._overview_cam_id, w, h)

    def render(self) -> np.ndarray:
        """Return the default Gymnasium RGB frame (elevated arena overview)."""
        return self.render_overview()

    def close(self) -> None:
        """Release cached MuJoCo OpenGL renderers."""
        for renderer in self._renderers.values():
            with contextlib.suppress(Exception):
                renderer.close()
        self._renderers.clear()
        super().close()
