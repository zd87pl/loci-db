"""Procedural Unitree Go2-inspired quadruped and 4-room arena for the LOCI-Fitness demo.

Provides:
- Frozen arena geometry constants, doorway specs, and coordinate normalization helpers.
- ``build_scene_xml`` generating a sleek articulated 12-DOF quadruped in an architectural
  4-room slate arena with a glowing golden Room 4 target beacon.
- ``TrottingCPGController``: smooth diagonal-pair trotting CPG with analytical 2-link leg IK,
  hip-abduction yaw turning, rate-limited velocity commands, and IMU posture damping.
- ``add_breadcrumbs_to_scene``: renders glowing cyan-to-slate-gray 3D LOCI memory breadcrumbs
  (floating sphere + floor halo disc) directly into a ``mujoco.MjvScene``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np

# ---------------------------------------------------------------------------
# Frozen arena & simulation constants (shared contract across sibling modules)
# ---------------------------------------------------------------------------
ARENA_MIN: float = -4.2
ARENA_MAX: float = 4.2
WALL_HEIGHT: float = 0.62
WALL_THICKNESS: float = 0.16

START_POS: tuple[float, float] = (-3.0, -3.0)
START_YAW: float = -0.25  # Facing away from doorway 1->2 so Baseline doesn't exit by luck.
GOAL_POS: tuple[float, float] = (2.8, -2.6)
GOAL_RADIUS: float = 0.65

DOORWAYS: dict[str, dict[str, float | str]] = {
    "1->2": {"axis": "x", "wall_coord": 0.0, "min": -1.95, "max": -0.55, "width": 1.40},
    "2->3": {"axis": "y", "wall_coord": 0.0, "min": 2.05, "max": 3.45, "width": 1.40},
    "3->4": {"axis": "x", "wall_coord": 0.0, "min": 2.05, "max": 3.45, "width": 1.40},
}

ROOM_CENTERS: dict[int, tuple[float, float]] = {
    1: (-2.1, -2.1),
    2: (-2.1, 2.1),
    3: (2.1, 2.1),
    4: (2.1, -2.1),
}

SIM_TIMESTEP: float = 0.005

# Geom groups allow mj_ray with geomgroup=[1, 0, 0, 0, 0, 0] to hit walls only.
WALL_GEOM_GROUP: int = 0
ROBOT_GEOM_GROUP: int = 1
DECOR_GEOM_GROUP: int = 2

# ---------------------------------------------------------------------------
# Robot kinematic & naming constants
# ---------------------------------------------------------------------------
TORSO_BODY_NAME: str = "torso"
LEG_NAMES: tuple[str, ...] = ("fl", "fr", "rl", "rr")
NUM_ACTUATORS: int = 12

HIP_X: float = 0.195  # Half wheelbase (m)
HIP_Y: float = 0.120  # Lateral torso-to-hip-abduction offset (m)
HIP_OFFSET_Y: float = 0.058  # Lateral hip-abduction-to-thigh offset (m)
L_THIGH: float = 0.185  # Upper leg link length (m)
L_CALF: float = 0.185  # Lower leg link length (m)
FOOT_RADIUS: float = 0.022  # Spherical rubber foot pad radius (m)
STANCE_HEIGHT: float = 0.29  # Nominal standing torso center height (m)

# Precomputed nominal standing angles (q=0 in MJCF sits cleanly at STANCE_HEIGHT).
_NOMINAL_LEG_DROP: float = STANCE_HEIGHT - FOOT_RADIUS
_COS_KNEE_NOM: float = max(
    -1.0,
    min(1.0, (_NOMINAL_LEG_DROP**2 - L_THIGH**2 - L_CALF**2) / (2.0 * L_THIGH * L_CALF)),
)
NOMINAL_CALF_ANGLE: float = -math.acos(_COS_KNEE_NOM)
NOMINAL_THIGH_ANGLE: float = -0.5 * NOMINAL_CALF_ANGLE

JOINT_NAMES: tuple[str, ...] = tuple(
    f"{leg}_{joint}" for leg in LEG_NAMES for joint in ("hip", "thigh", "calf")
)
ACTUATOR_NAMES: tuple[str, ...] = tuple(f"act_{name}" for name in JOINT_NAMES)
FOOT_GEOM_NAMES: tuple[str, ...] = tuple(f"foot_{leg}" for leg in LEG_NAMES)

# Accent colors per robot variant.
VARIANT_ACCENTS: dict[str, tuple[float, float, float]] = {
    "loci": (0.06, 0.94, 1.0),  # Electric cyan
    "baseline": (1.0, 0.48, 0.22),  # Warm coral / amber
}

# Room architectural palette (subtle inlays, threshold strips, corner bollards).
_ROOM_COLORS: dict[int, tuple[float, float, float]] = {
    1: (0.48, 0.36, 0.88),  # Violet-slate
    2: (0.22, 0.54, 0.98),  # Cobalt
    3: (0.12, 0.82, 0.68),  # Emerald / teal
    4: (1.0, 0.78, 0.22),  # Warm gold
}

# Leg layout metadata: (leg_name, x_sign, y_sign, trot_phase_rad)
_LEG_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("fl", 1.0, 1.0, 0.0),
    ("fr", 1.0, -1.0, math.pi),
    ("rl", -1.0, 1.0, math.pi),
    ("rr", -1.0, -1.0, 0.0),
)


# ---------------------------------------------------------------------------
# Coordinate & state helpers
# ---------------------------------------------------------------------------
def room_id_at(x: float, y: float) -> int:
    """Return room ID in {1, 2, 3, 4} for world position ``(x, y)``."""
    if x < 0.0:
        return 1 if y < 0.0 else 2
    return 4 if y < 0.0 else 3


def normalize_pos(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Linearly map arena ``(x, y)`` and ``z in [0, 1]`` into clamped ``[0.0, 1.0]^3``."""
    span = ARENA_MAX - ARENA_MIN
    nx = (float(x) - ARENA_MIN) / span
    ny = (float(y) - ARENA_MIN) / span
    nz = float(z)
    return (
        0.0 if nx < 0.0 else 1.0 if nx > 1.0 else nx,
        0.0 if ny < 0.0 else 1.0 if ny > 1.0 else ny,
        0.0 if nz < 0.0 else 1.0 if nz > 1.0 else nz,
    )


def _quat_to_euler_xyz(quat: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo ``(w, x, y, z)`` quaternion to ``(roll, pitch, yaw)`` radians."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(0.5 * math.pi, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def get_robot_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> tuple[float, float, float, float, float, float]:
    """Return ``(x, y, z, roll, pitch, yaw)`` of the quadruped torso in world frame."""
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TORSO_BODY_NAME)
    pos = data.xpos[torso_id]
    quat = data.xquat[torso_id]
    roll, pitch, yaw = _quat_to_euler_xyz(quat)
    return float(pos[0]), float(pos[1]), float(pos[2]), roll, pitch, yaw


def get_heading_vector(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return the unit forward ``+X`` heading vector of the torso in world coordinates."""
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TORSO_BODY_NAME)
    xmat = data.xmat[torso_id].reshape(3, 3)
    fwd = xmat[:, 0].copy()
    norm = float(np.linalg.norm(fwd))
    return fwd / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def get_foot_contact_forces(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    """Return magnitude of total ground contact force (Newtons) on each foot geom."""
    foot_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name): name for name in FOOT_GEOM_NAMES
    }
    forces: dict[str, float] = {name: 0.0 for name in FOOT_GEOM_NAMES}
    wrench = np.zeros(6, dtype=np.float64)
    for i in range(data.ncon):
        con = data.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        target = foot_ids.get(g1) or foot_ids.get(g2)
        if target is None:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        forces[target] += float(np.linalg.norm(wrench[:3]))
    return forces


# ---------------------------------------------------------------------------
# MJCF builder helpers
# ---------------------------------------------------------------------------
def _fmt_rgb(rgb: tuple[float, float, float], alpha: float = 1.0) -> str:
    return f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} {alpha:.3f}"


def _wall_segment_xml(
    name: str,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    cap_rgb: tuple[float, float, float] = (0.24, 0.30, 0.42),
) -> str:
    """Create a beveled dark-slate wall segment (collision in group 0, trim in group 2)."""
    half_h = WALL_HEIGHT * 0.5
    plinth_h = 0.045
    cap_h = 0.016
    return (
        f'    <geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {half_h:.4f}" '
        f'size="{sx:.4f} {sy:.4f} {half_h:.4f}" group="{WALL_GEOM_GROUP}" '
        f'material="mat_wall" contype="1" conaffinity="1" condim="3" '
        f'friction="0.6 0.01 0.001"/>\n'
        f'    <geom name="{name}_plinth" type="box" pos="{cx:.4f} {cy:.4f} {plinth_h:.4f}" '
        f'size="{sx + 0.012:.4f} {sy + 0.012:.4f} {plinth_h:.4f}" group="{DECOR_GEOM_GROUP}" '
        f'rgba="0.08 0.11 0.16 1" contype="0" conaffinity="0"/>\n'
        f'    <geom name="{name}_cap" type="box" pos="{cx:.4f} {cy:.4f} {WALL_HEIGHT + cap_h:.4f}" '
        f'size="{sx + 0.006:.4f} {sy + 0.006:.4f} {cap_h:.4f}" group="{DECOR_GEOM_GROUP}" '
        f'material="mat_wall_cap" rgba="{_fmt_rgb(cap_rgb, 1.0)}" '
        f'contype="0" conaffinity="0"/>\n'
    )


def _wall_along_x(name: str, x0: float, x1: float, y: float, half_t: float) -> str:
    cx = 0.5 * (x0 + x1)
    sx = 0.5 * (x1 - x0)
    return _wall_segment_xml(name, cx, y, sx, half_t)


def _wall_along_y(name: str, y0: float, y1: float, x: float, half_t: float) -> str:
    cy = 0.5 * (y0 + y1)
    sy = 0.5 * (y1 - y0)
    return _wall_segment_xml(name, x, cy, half_t, sy)


def _build_arena_xml(include_beacon_ring: bool) -> str:
    half_t = WALL_THICKNESS * 0.5
    outer_coord = ARENA_MAX + half_t  # Inner wall face sits strictly at +/-4.20 m
    outer_half_span = ARENA_MAX + WALL_THICKNESS

    parts: list[str] = []

    # Dark outer floor skirt + main slate arena floor (group 0 for ray/physics consistency).
    parts.append(
        '    <geom name="arena_skirt" type="plane" pos="0 0 -0.004" size="30 30 0.1" '
        f'group="{DECOR_GEOM_GROUP}" rgba="0.043 0.059 0.090 1" contype="0" conaffinity="0"/>\n'
    )
    parts.append(
        f'    <geom name="floor" type="box" pos="0 0 -0.05" '
        f'size="{ARENA_MAX + 0.20:.3f} {ARENA_MAX + 0.20:.3f} 0.05" '
        f'group="{WALL_GEOM_GROUP}" material="mat_floor" '
        f'contype="1" conaffinity="1" condim="3" friction="1.25 0.01 0.001"/>\n'
    )

    # Outer perimeter walls.
    parts.append(
        _wall_along_x("wall_north", -outer_half_span, outer_half_span, outer_coord, half_t)
    )
    parts.append(
        _wall_along_x("wall_south", -outer_half_span, outer_half_span, -outer_coord, half_t)
    )
    parts.append(_wall_along_y("wall_east", -outer_half_span, outer_half_span, outer_coord, half_t))
    parts.append(
        _wall_along_y("wall_west", -outer_half_span, outer_half_span, -outer_coord, half_t)
    )

    # Internal horizontal wall at y = 0:
    # - Doorway 1->2: x in [-1.95, -0.55] (width 1.40 m)
    # - Doorway 3->4: x in [2.05, 3.45] (width 1.40 m)
    parts.append(_wall_along_x("wall_h_left", ARENA_MIN, -1.95, 0.0, half_t))
    parts.append(_wall_along_x("wall_h_mid", -0.55, 2.05, 0.0, half_t))
    parts.append(_wall_along_x("wall_h_right", 3.45, ARENA_MAX, 0.0, half_t))

    # Internal vertical wall at x = 0:
    # - Room 1 <-> Room 4 (y in [-4.2, 0.0]): COMPLETELY SOLID (no shortcut!).
    # - Doorway 2->3: y in [2.05, 3.45] (width 1.40 m)
    parts.append(_wall_along_y("wall_v_r1_r4_solid", ARENA_MIN, 0.0, 0.0, half_t))
    parts.append(_wall_along_y("wall_v_r2_r3_low", 0.0, 2.05, 0.0, half_t))
    parts.append(_wall_along_y("wall_v_r2_r3_high", 3.45, ARENA_MAX, 0.0, half_t))

    # Subtle colored floor accent borders & corner landmark bollards per room (group 2).
    strip_w = 0.045
    strip_inset = 0.34
    for rid, (cx, cy) in ROOM_CENTERS.items():
        rgb = _ROOM_COLORS[rid]
        rgba_str = _fmt_rgb(rgb, 0.42)
        rgba_dim = _fmt_rgb(rgb, 0.16)
        # Central framed inlay rectangle inside each room.
        hx = 1.56 - strip_inset * 0.0
        hy = 1.56 - strip_inset * 0.0
        parts.append(
            f'    <geom name="r{rid}_pad" type="box" pos="{cx:.3f} {cy:.3f} 0.001" '
            f'size="{hx:.3f} {hy:.3f} 0.001" group="{DECOR_GEOM_GROUP}" '
            f'rgba="{_fmt_rgb(rgb, 0.045)}" contype="0" conaffinity="0"/>\n'
        )
        for sname, px, py, sx, sy in (
            ("n", cx, cy + hy, hx, strip_w * 0.5),
            ("s", cx, cy - hy, hx, strip_w * 0.5),
            ("e", cx + hx, cy, strip_w * 0.5, hy),
            ("w", cx - hx, cy, strip_w * 0.5, hy),
        ):
            parts.append(
                f'    <geom name="r{rid}_strip_{sname}" type="box" '
                f'pos="{px:.3f} {py:.3f} 0.002" size="{sx:.3f} {sy:.3f} 0.0015" '
                f'group="{DECOR_GEOM_GROUP}" rgba="{rgba_str}" contype="0" conaffinity="0"/>\n'
            )
        # Subtle center room marker (skip Room 4 where the golden beacon serves as centerpiece).
        if rid != 4:
            parts.append(
                f'    <geom name="r{rid}_center_ring" type="cylinder" '
                f'pos="{cx:.3f} {cy:.3f} 0.002" size="0.28 0.0015" '
                f'group="{DECOR_GEOM_GROUP}" rgba="{rgba_dim}" contype="0" conaffinity="0"/>\n'
            )

    # Low architectural landmark bollards tucked safely into outer corners (no path snagging).
    bollard_spots = (
        (1, -3.96, -3.96),
        (1, -0.32, -3.96),
        (2, -3.96, 3.96),
        (2, -3.96, 0.34),
        (3, 3.96, 3.96),
        (3, 0.34, 0.34),
        (4, 3.96, -3.96),
        (4, 0.34, -3.96),
    )
    for idx, (rid, bx, by) in enumerate(bollard_spots):
        rgb = _ROOM_COLORS[rid]
        parts.append(
            f'    <geom name="bollard_base_{idx}" type="cylinder" '
            f'pos="{bx:.3f} {by:.3f} 0.14" size="0.065 0.14" '
            f'group="{DECOR_GEOM_GROUP}" rgba="0.16 0.20 0.28 1" '
            f'contype="0" conaffinity="0"/>\n'
            f'    <geom name="bollard_cap_{idx}" type="cylinder" '
            f'pos="{bx:.3f} {by:.3f} 0.30" size="0.068 0.025" '
            f'group="{DECOR_GEOM_GROUP}" material="mat_emissive" '
            f'rgba="{_fmt_rgb(rgb, 0.92)}" contype="0" conaffinity="0"/>\n'
            f'    <geom name="bollard_top_{idx}" type="sphere" '
            f'pos="{bx:.3f} {by:.3f} 0.34" size="0.048" '
            f'group="{DECOR_GEOM_GROUP}" material="mat_emissive" '
            f'rgba="{_fmt_rgb(rgb, 0.78)}" contype="0" conaffinity="0"/>\n'
        )

    # Doorway threshold floor strips and glowing side pilasters (flush outside doorway span).
    doorway_visuals = (
        ("12", -1.25, 0.0, 0.70, 0.055, _ROOM_COLORS[2], (-1.95, 0.0), (-0.55, 0.0)),
        ("23", 0.0, 2.75, 0.055, 0.70, _ROOM_COLORS[3], (0.0, 2.05), (0.0, 3.45)),
        ("34", 2.75, 0.0, 0.70, 0.055, _ROOM_COLORS[4], (2.05, 0.0), (3.45, 0.0)),
    )
    for tag, dx, dy, sx, sy, rgb, jamb_a, jamb_b in doorway_visuals:
        parts.append(
            f'    <geom name="door_{tag}_thresh" type="box" pos="{dx:.3f} {dy:.3f} 0.002" '
            f'size="{sx:.3f} {sy:.3f} 0.0015" group="{DECOR_GEOM_GROUP}" '
            f'material="mat_emissive" rgba="{_fmt_rgb(rgb, 0.65)}" '
            f'contype="0" conaffinity="0"/>\n'
        )
        # Small glowing pilaster strips flanking each doorway (never narrowing the 1.40 m gap).
        for jidx, (jx, jy) in enumerate((jamb_a, jamb_b)):
            if tag in ("12", "34"):
                px = jx + (-0.014 if jidx == 0 else 0.014)
                py = jy
                psx, psy = 0.016, half_t + 0.016
            else:
                px = jx
                py = jy + (-0.014 if jidx == 0 else 0.014)
                psx, psy = half_t + 0.016, 0.016
            parts.append(
                f'    <geom name="door_{tag}_jamb_{jidx}" type="box" '
                f'pos="{px:.3f} {py:.3f} {WALL_HEIGHT * 0.5:.3f}" '
                f'size="{psx:.3f} {psy:.3f} {WALL_HEIGHT * 0.5:.3f}" '
                f'group="{DECOR_GEOM_GROUP}" material="mat_emissive_soft" '
                f'rgba="{_fmt_rgb(rgb, 0.88)}" contype="0" conaffinity="0"/>\n'
            )

    # Start pad indicator in Room 1 (subtle violet-slate spawn pad).
    sx, sy = START_POS
    parts.append(
        f'    <geom name="start_pad_outer" type="cylinder" pos="{sx:.3f} {sy:.3f} 0.002" '
        f'size="0.44 0.002" group="{DECOR_GEOM_GROUP}" '
        f'rgba="0.48 0.36 0.88 0.24" contype="0" conaffinity="0"/>\n'
        f'    <geom name="start_pad_inner" type="cylinder" pos="{sx:.3f} {sy:.3f} 0.003" '
        f'size="0.30 0.002" group="{DECOR_GEOM_GROUP}" '
        f'rgba="0.16 0.20 0.30 0.90" contype="0" conaffinity="0"/>\n'
    )

    # Multi-layered glowing golden target beacon in Room 4 (purely visual, zero snagging).
    gx, gy = GOAL_POS
    parts.append(
        f'    <geom name="goal_halo_disc" type="cylinder" pos="{gx:.3f} {gy:.3f} 0.003" '
        f'size="{GOAL_RADIUS:.3f} 0.0025" group="{DECOR_GEOM_GROUP}" '
        f'material="mat_beacon_soft" rgba="1.0 0.78 0.16 0.22" '
        f'contype="0" conaffinity="0"/>\n'
        f'    <geom name="goal_inner_pad" type="cylinder" pos="{gx:.3f} {gy:.3f} 0.006" '
        f'size="0.24 0.004" group="{DECOR_GEOM_GROUP}" '
        f'material="mat_beacon_bright" rgba="1.0 0.86 0.28 0.82" '
        f'contype="0" conaffinity="0"/>\n'
        f'    <geom name="goal_pillar_outer" type="cylinder" pos="{gx:.3f} {gy:.3f} 0.50" '
        f'size="0.13 0.50" group="{DECOR_GEOM_GROUP}" '
        f'material="mat_beacon_soft" rgba="1.0 0.80 0.20 0.14" '
        f'contype="0" conaffinity="0"/>\n'
        f'    <geom name="goal_pillar_core" type="cylinder" pos="{gx:.3f} {gy:.3f} 0.46" '
        f'size="0.048 0.46" group="{DECOR_GEOM_GROUP}" '
        f'material="mat_beacon_bright" rgba="1.0 0.93 0.62 0.58" '
        f'contype="0" conaffinity="0"/>\n'
        f'    <geom name="goal_orb_glow" type="sphere" pos="{gx:.3f} {gy:.3f} 0.92" '
        f'size="0.195" group="{DECOR_GEOM_GROUP}" '
        f'material="mat_beacon_soft" rgba="1.0 0.80 0.22 0.20" '
        f'contype="0" conaffinity="0"/>\n'
        f'    <geom name="goal_orb_core" type="sphere" pos="{gx:.3f} {gy:.3f} 0.92" '
        f'size="0.115" group="{DECOR_GEOM_GROUP}" '
        f'material="mat_beacon_bright" rgba="1.0 0.92 0.52 0.98" '
        f'contype="0" conaffinity="0"/>\n'
    )
    if include_beacon_ring:
        n_seg = 24
        seg_half_len = (math.pi * GOAL_RADIUS / n_seg) * 1.06
        for i in range(n_seg):
            ang = 2.0 * math.pi * i / n_seg
            rx = gx + GOAL_RADIUS * math.cos(ang)
            ry = gy + GOAL_RADIUS * math.sin(ang)
            parts.append(
                f'    <geom name="goal_ring_{i}" type="box" pos="{rx:.4f} {ry:.4f} 0.012" '
                f'euler="0 0 {ang + 0.5 * math.pi:.4f}" '
                f'size="{seg_half_len:.4f} 0.024 0.008" group="{DECOR_GEOM_GROUP}" '
                f'material="mat_beacon_bright" rgba="1.0 0.82 0.22 0.92" '
                f'contype="0" conaffinity="0"/>\n'
            )

    return "".join(parts)


def _build_leg_xml(
    leg: str,
    x_sign: float,
    y_sign: float,
    accent_rgb: tuple[float, float, float],
) -> str:
    """Create one 3-DOF articulated leg (hip_abduction, thigh, calf) in nominal Go2 stance."""
    hx = x_sign * HIP_X
    hy = y_sign * HIP_Y
    off_y = y_sign * HIP_OFFSET_Y
    accent = _fmt_rgb(accent_rgb, 0.98)

    # Joint limits centered on the nominal standing pose (q = 0 in MJCF).
    thigh_lo = -0.95 - NOMINAL_THIGH_ANGLE
    thigh_hi = 2.10 - NOMINAL_THIGH_ANGLE
    calf_lo = -2.65 - NOMINAL_CALF_ANGLE
    calf_hi = -0.35 - NOMINAL_CALF_ANGLE

    return (
        f'      <body name="{leg}_hip" pos="{hx:.4f} {hy:.4f} 0.0">\n'
        f'        <inertial pos="0 {off_y * 0.45:.4f} 0" mass="0.42" '
        f'diaginertia="0.0004 0.0006 0.0004"/>\n'
        f'        <joint name="{leg}_hip" type="hinge" axis="1 0 0" '
        f'range="-0.65 0.65" damping="0.45" armature="0.014"/>\n'
        f'        <geom name="{leg}_hip_motor" type="cylinder" '
        f'pos="0 0 0" euler="0 1.5708 0" size="0.052 0.046" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_mid" contype="0" conaffinity="0"/>\n'
        f'        <geom name="{leg}_hip_ring" type="cylinder" '
        f'pos="{x_sign * 0.047:.4f} 0 0" euler="0 1.5708 0" size="0.039 0.005" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive" rgba="{accent}" '
        f'contype="0" conaffinity="0"/>\n'
        f'        <geom name="{leg}_shoulder_link" type="capsule" '
        f'fromto="0 0 0 0 {off_y:.4f} 0" size="0.030" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_dark" contype="0" conaffinity="0"/>\n'
        f'        <body name="{leg}_thigh" pos="0 {off_y:.4f} 0" '
        f'euler="0 {NOMINAL_THIGH_ANGLE:.6f} 0">\n'
        f'          <inertial pos="0 0 {-0.48 * L_THIGH:.4f}" mass="0.38" '
        f'diaginertia="0.0018 0.0018 0.0004"/>\n'
        f'          <joint name="{leg}_thigh" type="hinge" axis="0 1 0" '
        f'range="{thigh_lo:.4f} {thigh_hi:.4f}" damping="0.40" armature="0.014"/>\n'
        f'          <geom name="{leg}_thigh_cap" type="cylinder" '
        f'pos="0 {y_sign * 0.010:.4f} 0" euler="1.5708 0 0" size="0.042 0.022" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_mid" contype="0" conaffinity="0"/>\n'
        f'          <geom name="{leg}_thigh_shell" type="capsule" '
        f'fromto="0 0 -0.01 0 0 {-L_THIGH + 0.01:.4f}" size="0.029" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_dark" contype="0" conaffinity="0"/>\n'
        f'          <geom name="{leg}_thigh_armor" type="box" '
        f'pos="0.004 {y_sign * 0.018:.4f} {-0.44 * L_THIGH:.4f}" size="0.022 0.012 0.068" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_mid" contype="0" conaffinity="0"/>\n'
        f'          <geom name="{leg}_thigh_stripe" type="box" '
        f'pos="0.010 {y_sign * 0.031:.4f} {-0.44 * L_THIGH:.4f}" size="0.007 0.0025 0.056" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive" rgba="{accent}" '
        f'contype="0" conaffinity="0"/>\n'
        f'          <body name="{leg}_calf" pos="0 0 {-L_THIGH:.4f}" '
        f'euler="0 {NOMINAL_CALF_ANGLE:.6f} 0">\n'
        f'            <inertial pos="0 0 {-0.54 * L_CALF:.4f}" mass="0.15" '
        f'diaginertia="0.0008 0.0008 0.0001"/>\n'
        f'            <joint name="{leg}_calf" type="hinge" axis="0 1 0" '
        f'range="{calf_lo:.4f} {calf_hi:.4f}" damping="0.35" armature="0.012"/>\n'
        f'            <geom name="{leg}_knee_drum" type="cylinder" '
        f'pos="0 0 0" euler="1.5708 0 0" size="0.028 0.020" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_mid" contype="0" conaffinity="0"/>\n'
        f'            <geom name="{leg}_calf_tube" type="capsule" '
        f'fromto="0 0 -0.01 0 0 {-L_CALF + 0.01:.4f}" size="0.0165" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_mid" contype="0" conaffinity="0"/>\n'
        f'            <geom name="{leg}_ankle_collar" type="cylinder" '
        f'pos="0 0 {-L_CALF + 0.022:.4f}" size="0.020 0.009" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive_soft" rgba="{accent}" '
        f'contype="0" conaffinity="0"/>\n'
        f'            <geom name="foot_{leg}" type="sphere" pos="0 0 {-L_CALF:.4f}" '
        f'size="{FOOT_RADIUS:.4f}" group="{ROBOT_GEOM_GROUP}" material="mat_rubber" '
        f'contype="1" conaffinity="1" condim="3" friction="1.25 0.01 0.001" '
        f'solref="0.022 1.0" solimp="0.95 0.99 0.001"/>\n'
        f"          </body>\n"
        f"        </body>\n"
        f"      </body>\n"
    )


def _build_robot_xml(variant: str) -> str:
    accent_rgb = VARIANT_ACCENTS[variant]
    accent = _fmt_rgb(accent_rgb, 1.0)
    rear_led = "1.0 0.22 0.28 0.95" if variant == "loci" else "1.0 0.65 0.18 0.85"

    sx, sy = START_POS
    half_yaw = 0.5 * START_YAW
    qw, qz = math.cos(half_yaw), math.sin(half_yaw)

    legs_xml = "".join(_build_leg_xml(leg, xs, ys, accent_rgb) for leg, xs, ys, _ in _LEG_SPECS)

    return (
        f'    <body name="{TORSO_BODY_NAME}" pos="{sx:.4f} {sy:.4f} {STANCE_HEIGHT:.4f}" '
        f'quat="{qw:.6f} 0 0 {qz:.6f}">\n'
        '      <freejoint name="root"/>\n'
        '      <inertial pos="0.008 0 0" mass="7.2" diaginertia="0.055 0.165 0.185"/>\n'
        '      <site name="imu" pos="0 0 0" size="0.01" rgba="0 0 0 0"/>\n'
        # Smooth collision hull (rounded ends so doorway jambs glance smoothly instead of snagging).
        f'      <geom name="torso_col" type="box" pos="0 0 0" size="0.21 0.122 0.052" '
        f'group="{ROBOT_GEOM_GROUP}" rgba="0 0 0 0" contype="1" conaffinity="1" '
        f'condim="3" friction="0.4 0.01 0.001"/>\n'
        f'      <geom name="torso_col_front" type="capsule" fromto="0.21 -0.072 0 0.21 0.072 0" '
        f'size="0.052" group="{ROBOT_GEOM_GROUP}" rgba="0 0 0 0" contype="1" conaffinity="1" '
        f'condim="3" friction="0.3 0.01 0.001"/>\n'
        f'      <geom name="torso_col_rear" type="capsule" fromto="-0.21 -0.072 0 -0.21 0.072 0" '
        f'size="0.052" group="{ROBOT_GEOM_GROUP}" rgba="0 0 0 0" contype="1" conaffinity="1" '
        f'condim="3" friction="0.3 0.01 0.001"/>\n'
        # Layered sculpted metallic torso shell (Unitree Go2 / Spot aesthetic).
        f'      <geom name="torso_core" type="box" pos="0 0 0" size="0.235 0.105 0.044" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_dark" contype="0" conaffinity="0"/>\n'
        f'      <geom name="torso_bevel_upper" type="box" pos="-0.005 0 0.044" '
        f'size="0.208 0.088 0.013" group="{ROBOT_GEOM_GROUP}" material="mat_metal_mid" '
        f'contype="0" conaffinity="0"/>\n'
        f'      <geom name="torso_belly" type="box" pos="0 0 -0.044" '
        f'size="0.195 0.084 0.011" group="{ROBOT_GEOM_GROUP}" rgba="0.06 0.08 0.11 1" '
        f'contype="0" conaffinity="0"/>\n'
        # Rounded front cowl & rear tail housing.
        f'      <geom name="torso_front_cowl" type="capsule" '
        f'fromto="0.242 -0.072 -0.002 0.242 0.072 -0.002" size="0.041" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_dark" contype="0" conaffinity="0"/>\n'
        f'      <geom name="torso_rear_cowl" type="capsule" '
        f'fromto="-0.235 -0.072 0.0 -0.235 0.072 0.0" size="0.040" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_dark" contype="0" conaffinity="0"/>\n'
        # Lateral glowing chassis trim rails (left & right).
        f'      <geom name="trim_rail_l" type="box" pos="0 0.108 0.014" size="0.205 0.005 0.007" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive" rgba="{accent}" '
        f'contype="0" conaffinity="0"/>\n'
        f'      <geom name="trim_rail_r" type="box" pos="0 -0.108 0.014" size="0.205 0.005 0.007" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive" rgba="{accent}" '
        f'contype="0" conaffinity="0"/>\n'
        # Dorsal twin accent ribs on upper armor deck.
        f'      <geom name="deck_spine_l" type="box" pos="-0.03 0.056 0.058" '
        f'size="0.145 0.006 0.003" group="{ROBOT_GEOM_GROUP}" material="mat_emissive_soft" '
        f'rgba="{accent}" contype="0" conaffinity="0"/>\n'
        f'      <geom name="deck_spine_r" type="box" pos="-0.03 -0.056 0.058" '
        f'size="0.145 0.006 0.003" group="{ROBOT_GEOM_GROUP}" material="mat_emissive_soft" '
        f'rgba="{accent}" contype="0" conaffinity="0"/>\n'
        # Front recessed camera visor + dual nose LEDs for unmistakable heading readability.
        f'      <geom name="visor_frame" type="box" pos="0.270 0 0.008" size="0.022 0.072 0.023" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_visor_glass" contype="0" conaffinity="0"/>\n'
        f'      <geom name="visor_glow" type="box" pos="0.293 0 0.010" size="0.0045 0.062 0.010" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive" rgba="{accent}" '
        f'contype="0" conaffinity="0"/>\n'
        f'      <geom name="nose_led_l" type="sphere" pos="0.289 0.056 -0.015" size="0.013" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive" rgba="0.95 0.99 1.0 1.0" '
        f'contype="0" conaffinity="0"/>\n'
        f'      <geom name="nose_led_r" type="sphere" pos="0.289 -0.056 -0.015" size="0.013" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive" rgba="0.95 0.99 1.0 1.0" '
        f'contype="0" conaffinity="0"/>\n'
        # Top-mounted lidar dome turret.
        f'      <geom name="lidar_base" type="cylinder" pos="0.132 0 0.068" size="0.044 0.014" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_metal_mid" contype="0" conaffinity="0"/>\n'
        f'      <geom name="lidar_band" type="cylinder" pos="0.132 0 0.088" size="0.036 0.009" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive" rgba="{accent}" '
        f'contype="0" conaffinity="0"/>\n'
        f'      <geom name="lidar_cap" type="sphere" pos="0.132 0 0.097" size="0.034" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_visor_glass" contype="0" conaffinity="0"/>\n'
        # Rear status LED strip.
        f'      <geom name="rear_led_bar" type="box" pos="-0.275 0 0.012" size="0.004 0.062 0.006" '
        f'group="{ROBOT_GEOM_GROUP}" material="mat_emissive_soft" rgba="{rear_led}" '
        f'contype="0" conaffinity="0"/>\n'
        # Four articulated legs.
        f"{legs_xml}"
        "    </body>\n"
    )


def _build_actuators_xml() -> str:
    lines: list[str] = []
    for leg, _, _, _ in _LEG_SPECS:
        thigh_lo = -0.95 - NOMINAL_THIGH_ANGLE
        thigh_hi = 2.10 - NOMINAL_THIGH_ANGLE
        calf_lo = -2.65 - NOMINAL_CALF_ANGLE
        calf_hi = -0.35 - NOMINAL_CALF_ANGLE
        lines.append(
            f'    <position name="act_{leg}_hip" joint="{leg}_hip" kp="82" kv="3.31" '
            f'ctrlrange="-0.65 0.65" forcerange="-36 36"/>\n'
            f'    <position name="act_{leg}_thigh" joint="{leg}_thigh" kp="100" kv="3.6" '
            f'ctrlrange="{thigh_lo:.4f} {thigh_hi:.4f}" forcerange="-42 42"/>\n'
            f'    <position name="act_{leg}_calf" joint="{leg}_calf" kp="100" kv="3.6" '
            f'ctrlrange="{calf_lo:.4f} {calf_hi:.4f}" forcerange="-42 42"/>\n'
        )
    return "".join(lines)


def build_scene_xml(variant: str = "loci", include_beacon_ring: bool = True) -> str:
    """Return complete MJCF XML string for the 4-room arena and sleek quadruped.

    Args:
        variant: ``"loci"`` (electric cyan accents) or ``"baseline"`` (warm coral/amber accents).
        include_beacon_ring: If True, includes the segmented golden perimeter ring at ``GOAL_POS``.
    """
    if variant not in VARIANT_ACCENTS:
        valid = ", ".join(sorted(VARIANT_ACCENTS))
        raise ValueError(f"Unknown variant {variant!r}; expected one of: {valid}")

    gx, gy = GOAL_POS
    arena_xml = _build_arena_xml(include_beacon_ring=include_beacon_ring)
    robot_xml = _build_robot_xml(variant=variant)
    actuators_xml = _build_actuators_xml()

    return (
        f'<mujoco model="loci_quadruped_{variant}">\n'
        f'  <compiler angle="radian" autolimits="true"/>\n'
        f'  <option timestep="{SIM_TIMESTEP}" integrator="implicitfast" '
        f'solver="Newton" iterations="40" tolerance="1e-8" impratio="10"/>\n'
        '  <statistic center="0 0 0.35" extent="6.2"/>\n'
        "  <visual>\n"
        '    <global offwidth="1280" offheight="720"/>\n'
        '    <quality shadowsize="2048" offsamples="4"/>\n'
        '    <map znear="0.05" zfar="42"/>\n'
        '    <headlight diffuse="0.24 0.27 0.34" ambient="0.16 0.19 0.26" '
        'specular="0.20 0.24 0.32"/>\n'
        '    <rgba haze="0.043 0.059 0.094 1"/>\n'
        "  </visual>\n"
        "  <asset>\n"
        '    <texture name="tex_sky" type="skybox" builtin="gradient" '
        'rgb1="0.055 0.078 0.122" rgb2="0.025 0.033 0.055" width="512" height="512"/>\n'
        '    <texture name="tex_floor" type="2d" builtin="checker" '
        'rgb1="0.075 0.094 0.133" rgb2="0.106 0.141 0.204" width="512" height="512" '
        'mark="edge" markrgb="0.14 0.185 0.26"/>\n'
        '    <material name="mat_floor" texture="tex_floor" texrepeat="10 10" '
        'texuniform="false" specular="0.18" shininess="0.25" reflectance="0.08"/>\n'
        '    <material name="mat_wall" rgba="0.13 0.17 0.24 1" '
        'specular="0.22" shininess="0.25"/>\n'
        '    <material name="mat_wall_cap" specular="0.45" shininess="0.40"/>\n'
        '    <material name="mat_metal_dark" rgba="0.10 0.12 0.16 1" '
        'specular="0.68" shininess="0.65" reflectance="0.10"/>\n'
        '    <material name="mat_metal_mid" rgba="0.21 0.25 0.33 1" '
        'specular="0.72" shininess="0.58" reflectance="0.08"/>\n'
        '    <material name="mat_visor_glass" rgba="0.03 0.05 0.08 1" '
        'specular="0.95" shininess="0.92" reflectance="0.25"/>\n'
        '    <material name="mat_rubber" rgba="0.05 0.055 0.065 1" '
        'specular="0.08" shininess="0.10"/>\n'
        '    <material name="mat_emissive" emission="0.90" specular="0.35" shininess="0.4"/>\n'
        '    <material name="mat_emissive_soft" emission="0.55" specular="0.25" shininess="0.3"/>\n'
        '    <material name="mat_beacon_bright" emission="0.98" specular="0.5" shininess="0.6"/>\n'
        '    <material name="mat_beacon_soft" emission="0.75" specular="0.2" shininess="0.2"/>\n'
        "  </asset>\n"
        "  <worldbody>\n"
        # Three-point studio lighting + warm golden beacon local light.
        '    <light name="key_light" pos="-5.2 -5.8 8.2" dir="0.44 0.50 -0.74" '
        'directional="true" diffuse="0.88 0.91 0.98" specular="0.52 0.56 0.65" '
        'castshadow="true"/>\n'
        '    <light name="rim_light" pos="6.0 6.2 4.8" dir="-0.56 -0.58 -0.59" '
        'directional="true" diffuse="0.30 0.48 0.72" specular="0.35 0.50 0.72" '
        'castshadow="false"/>\n'
        '    <light name="fill_light" pos="0 0 9.5" dir="0 0 -1" '
        'directional="true" diffuse="0.28 0.32 0.40" specular="0.12 0.14 0.18" '
        'castshadow="false"/>\n'
        f'    <light name="beacon_light" pos="{gx:.3f} {gy:.3f} 1.45" '
        'diffuse="0.95 0.72 0.24" specular="0.65 0.48 0.18" '
        'attenuation="0.75 0.14 0.06" castshadow="false"/>\n'
        f"{arena_xml}"
        f"{robot_xml}"
        "  </worldbody>\n"
        "  <actuator>\n"
        f"{actuators_xml}"
        "  </actuator>\n"
        "</mujoco>\n"
    )


def build_model(
    variant: str = "loci",
    include_beacon_ring: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile and initialize a ``(MjModel, MjData)`` pair for the requested variant."""
    xml = build_scene_xml(variant=variant, include_beacon_ring=include_beacon_ring)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


# ---------------------------------------------------------------------------
# Smooth diagonal-pair trotting CPG + analytical 2-link leg IK controller
# ---------------------------------------------------------------------------
def _solve_leg_ik(
    x: float, y_rel: float, z_rel: float, y_sign: float
) -> tuple[float, float, float]:
    """Analytical 3-DOF leg IK returning absolute ``(q_hip, q_thigh, q_calf)``.

    Args:
        x: Foot target forward offset relative to hip pitch pivot (+X forward).
        y_rel: Foot target lateral offset relative to hip abduction pivot (+Y left).
        z_rel: Foot target vertical offset relative to hip pivot (negative downward).
        y_sign: ``+1.0`` for left legs, ``-1.0`` for right legs.
    """
    r_yz_sq = y_rel * y_rel + z_rel * z_rel
    min_r_yz_sq = HIP_OFFSET_Y * HIP_OFFSET_Y + 0.025 * 0.025
    if r_yz_sq < min_r_yz_sq:
        r_yz_sq = min_r_yz_sq
    z_sag = -math.sqrt(max(r_yz_sq - HIP_OFFSET_Y * HIP_OFFSET_Y, 1e-4))
    alpha = math.atan2(y_rel, -z_rel)
    beta = math.atan2(y_sign * HIP_OFFSET_Y, -z_sag)
    q_hip = max(-0.55, min(0.55, alpha - beta))

    # Planar 2-link IK in sagittal (x, z_sag) plane (elbow/knee-backward Go2 pose).
    r = math.hypot(x, z_sag)
    r_min = 0.09
    r_max = L_THIGH + L_CALF - 0.015
    if r > r_max:
        scale = r_max / r
        x *= scale
        z_sag *= scale
        r = r_max
    elif r < r_min:
        scale = r_min / max(r, 1e-6)
        x *= scale
        z_sag *= scale
        r = r_min

    cos_q2 = (r * r - L_THIGH * L_THIGH - L_CALF * L_CALF) / (2.0 * L_THIGH * L_CALF)
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    q_calf = -math.acos(cos_q2)
    phi = math.atan2(-x, -z_sag)
    psi = math.atan2(L_CALF * math.sin(q_calf), L_THIGH + L_CALF * math.cos(q_calf))
    q_thigh = phi - psi
    return q_hip, q_thigh, q_calf


class TrottingCPGController:
    """Smooth diagonal-pair trotting CPG with analytical IK and IMU posture damping."""

    def __init__(
        self,
        model: mujoco.MjModel,
        gait_freq: float = 2.6,
        stance_height: float = STANCE_HEIGHT,
        step_height: float = 0.068,
        max_v: float = 0.82,
        max_yaw: float = 1.6,
    ) -> None:
        self.model = model
        self.gait_freq = float(gait_freq)
        self.stance_height = float(stance_height)
        self.step_height = float(step_height)
        self.max_v = float(max_v)
        self.max_yaw = float(max_yaw)

        self._torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TORSO_BODY_NAME)
        self._act_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_NAMES],
            dtype=np.int32,
        )
        self._ctrl_low = model.actuator_ctrlrange[self._act_ids, 0].copy()
        self._ctrl_high = model.actuator_ctrlrange[self._act_ids, 1].copy()

        # Precompute foot-radius-compensated nominal vertical leg drop (negative).
        self._leg_drop = max(0.20, min(0.33, self.stance_height - FOOT_RADIUS))

        self._phase: float = 0.0
        self._v_filt: float = 0.0
        self._yaw_filt: float = 0.0

    def reset(self) -> None:
        """Reset gait oscillator phase and smoothed command state."""
        self._phase = 0.0
        self._v_filt = 0.0
        self._yaw_filt = 0.0

    def compute_ctrl(
        self,
        data: mujoco.MjData,
        v_cmd: float,
        yaw_cmd: float,
        dt: float,
    ) -> np.ndarray:
        """Compute 12-D position actuator targets for the current control step.

        Args:
            data: Active MuJoCo simulation data (read-only).
            v_cmd: Desired forward linear velocity (m/s), clamped to ``[-max_v, max_v]``.
            yaw_cmd: Desired yaw angular rate (rad/s), clamped to ``[-max_yaw, max_yaw]``.
            dt: Elapsed simulation time since the last call (s).
        """
        dt = max(0.0, float(dt))
        v_tgt = max(-self.max_v, min(self.max_v, float(v_cmd)))
        yaw_tgt = max(-self.max_yaw, min(self.max_yaw, float(yaw_cmd)))

        # Smooth command rate limiting prevents jerky impulses on action switches.
        max_dv = 2.6 * dt if dt > 0.0 else 0.0
        max_dyaw = 6.0 * dt if dt > 0.0 else 0.0
        self._v_filt += max(-max_dv, min(max_dv, v_tgt - self._v_filt))
        self._yaw_filt += max(-max_dyaw, min(max_dyaw, yaw_tgt - self._yaw_filt))

        # Scale gait activity smoothly down when near-stationary so robot settles calmly.
        speed_mag = abs(self._v_filt) / max(self.max_v, 1e-6)
        yaw_mag = abs(self._yaw_filt) / max(self.max_yaw, 1e-6)
        motion_activity = min(1.0, max(speed_mag, yaw_mag) * 1.45)

        if motion_activity > 0.02:
            self._phase = (self._phase + 2.0 * math.pi * self.gait_freq * dt) % (2.0 * math.pi)

        # Read torso orientation & body-frame freejoint angular velocity (free of cvel spikes).
        roll, pitch, _ = _quat_to_euler_xyz(data.xquat[self._torso_id])
        roll_rate, pitch_rate = float(data.qvel[3]), float(data.qvel[4])

        # Gentle IMU height corrections keep torso flat without hammering stance contacts.
        dz_roll = max(-0.025, min(0.025, 0.06 * roll + 0.006 * roll_rate))
        dz_pitch = max(-0.025, min(0.025, 0.06 * pitch + 0.006 * pitch_rate))

        # Duty factor 0.55 introduces brief 4-foot double support, halving impact spikes.
        duty = 0.55
        swing_end = 2.0 * math.pi * (1.0 - duty)
        stance_period = duty / max(self.gait_freq, 1e-3)
        dx_fwd_half = 0.58 * self._v_filt * stance_period
        # Yaw rotation shifts each foot tangentially at hip radius (HIP_X, HIP_Y + HIP_OFFSET_Y).
        yaw_step_half = 0.65 * self._yaw_filt * stance_period

        ctrl = np.zeros(NUM_ACTUATORS, dtype=np.float64)
        for leg_idx, (_, x_sign, y_sign, phase_off) in enumerate(_LEG_SPECS):
            leg_phase = (self._phase + phase_off) % (2.0 * math.pi)
            if leg_phase < swing_end:
                # Swing phase: lift smoothly in a sinusoidal arch while sweeping back-to-front.
                u = leg_phase / swing_end  # 0 -> 1
                s = -math.cos(math.pi * u)  # -1 -> +1 (zero endpoint velocity)
                lift = self.step_height * motion_activity * math.sin(math.pi * u)
            else:
                # Stance phase: stay planted and sweep front-to-back to propel the chassis.
                u = (leg_phase - swing_end) / (2.0 * math.pi - swing_end)  # 0 -> 1
                s = 1.0 - 2.0 * u  # +1 -> -1 (constant ground speed sweep)
                lift = 0.0

            # Foot center in hip frame (longitudinal + lateral components from yaw turn).
            rx_hip = x_sign * HIP_X
            ry_hip = y_sign * (HIP_Y + HIP_OFFSET_Y)
            dx_yaw = -yaw_step_half * ry_hip
            dy_yaw = yaw_step_half * rx_hip

            # Slight forward-sweep pitch bias keeps knees unloaded and avoids toe stubbing.
            x_target = s * (dx_fwd_half + dx_yaw)
            y_target = y_sign * HIP_OFFSET_Y + s * dy_yaw
            # Compensate desired vertical leg drop with IMU roll/pitch leveling.
            z_target = -self._leg_drop + lift + y_sign * dz_roll - x_sign * dz_pitch

            q_hip, q_thigh, q_calf = _solve_leg_ik(x_target, y_target, z_target, y_sign)
            base = 3 * leg_idx
            ctrl[base] = q_hip
            ctrl[base + 1] = q_thigh - NOMINAL_THIGH_ANGLE
            ctrl[base + 2] = q_calf - NOMINAL_CALF_ANGLE

        # Clip strictly to actuator ctrlrange in actuator array order.
        out = np.zeros(NUM_ACTUATORS, dtype=np.float64)
        out[self._act_ids] = np.clip(ctrl, self._ctrl_low, self._ctrl_high)
        return out


# ---------------------------------------------------------------------------
# 3D glowing LOCI memory breadcrumbs rendered directly into MuJoCo scene
# ---------------------------------------------------------------------------
_IDENTITY_MAT = np.eye(3, dtype=np.float64).reshape(9)


def _novelty_visuals(novelty: float) -> tuple[np.ndarray, float, float]:
    """Smoothly map novelty in ``[0, 1]`` to ``(rgba, emission, sphere_radius)``."""
    t = max(0.0, min(1.0, float(novelty)))
    # Smoothstep curve accentuates the bright-cyan-to-slate-gray contrast.
    s = t * t * (3.0 - 2.0 * t)
    r = 0.30 + s * (0.05 - 0.30)
    g = 0.36 + s * (0.96 - 0.36)
    b = 0.44 + s * (1.00 - 0.44)
    a = 0.40 + s * (0.92 - 0.40)
    emission = 0.08 + s * (0.95 - 0.08)
    radius = 0.062 + s * (0.105 - 0.062)
    return np.array([r, g, b, a], dtype=np.float32), emission, radius


def add_breadcrumbs_to_scene(
    scene: mujoco.MjvScene,
    breadcrumbs: Sequence[Any],
    pulse_phase: float = 0.0,
) -> None:
    """Append floating glowing spheres + floor halo discs for LOCI breadcrumbs.

    Each item in ``breadcrumbs`` must expose ``x``, ``y``, ``z``, and ``current_novelty``.
    Strictly stops before exceeding ``scene.maxgeom - 2``.
    """
    if not breadcrumbs:
        return

    geom_sphere = int(mujoco.mjtGeom.mjGEOM_SPHERE)
    geom_cyl = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    max_safe = scene.maxgeom - 2

    for idx, bc in enumerate(breadcrumbs):
        if scene.ngeom >= max_safe:
            break

        bx = float(bc.x)
        by = float(bc.y)
        novelty = max(0.0, min(1.0, float(bc.current_novelty)))
        rgba, emission, base_radius = _novelty_visuals(novelty)

        # Allow callers to supply a custom precomputed rgba if attached to the object.
        custom_rgba = getattr(bc, "rgba", None)
        if custom_rgba is not None and len(custom_rgba) == 4:
            rgba = np.asarray(custom_rgba, dtype=np.float32)

        # Novel spots gently breathe and bob; revisited slate-gray dots remain quiet.
        wave = math.sin(pulse_phase + 0.55 * idx)
        pulse = 1.0 + 0.14 * novelty * wave
        sphere_r = base_radius * pulse
        bob_z = 0.145 + 0.018 * novelty * wave

        # 1) Floating glowing sphere.
        g_orb = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g_orb,
            geom_sphere,
            np.array([sphere_r, sphere_r, sphere_r], dtype=np.float64),
            np.array([bx, by, bob_z], dtype=np.float64),
            _IDENTITY_MAT,
            rgba,
        )
        g_orb.emission = float(emission)
        g_orb.specular = 0.35
        g_orb.shininess = 0.5
        g_orb.castshadow = 0
        scene.ngeom += 1

        # 2) Subtle thin floor halo disc directly beneath the sphere.
        halo_r = base_radius * (1.85 + 0.25 * novelty * wave)
        halo_rgba = np.array(
            [rgba[0], rgba[1], rgba[2], min(0.55, float(rgba[3]) * (0.28 + 0.20 * novelty))],
            dtype=np.float32,
        )
        g_halo = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g_halo,
            geom_cyl,
            np.array([halo_r, 0.004, 0.0], dtype=np.float64),
            np.array([bx, by, 0.015], dtype=np.float64),
            _IDENTITY_MAT,
            halo_rgba,
        )
        g_halo.emission = float(emission * 0.72)
        g_halo.specular = 0.1
        g_halo.castshadow = 0
        scene.ngeom += 1
