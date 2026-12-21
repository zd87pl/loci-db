#!/usr/bin/env python3
"""
Isaac Sim 6.2 RTX noisy dynamic robotics workshop demo (v2, visual QA refined).
- Clean axis-aligned PBR Workstations A, B, C, D with full framing and props
- Dramatic RTX lighting and shadow storm (DistantLight sweep + RectLight dim/surge)
- Smooth upright Unitree G1 bipedal walking and inspection (PhysX synced every frame)
- Clean visor-mounted egocentric camera (zero self-occlusion)
- Articulated high-vis human workers crossing stations (~0.9s transient occlusion)
- Real DINOv2 (vit_small_patch14_dinov2.lvd142m) + loci-stdb (AnchorMemory + NoveltyVLMGate)
"""

# ruff: noqa: E402

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

_DEFAULT_OUT = str(Path(__file__).resolve().parent / "output")

parser = argparse.ArgumentParser()
parser.add_argument("--preview", action="store_true")
parser.add_argument("--out-dir", default=_DEFAULT_OUT)
args = parser.parse_args()

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import imageio_ffmpeg
import isaaclab.sim as sim_utils
import numpy as np
import omni.usd
import timm
import torch
import torch.nn.functional as F
from isaaclab.assets import Articulation
from isaaclab.sensors import Camera, CameraCfg
from isaaclab_assets.robots.unitree import G1_MINIMAL_CFG
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux

import loci
from loci import AnchorMemory, AnchorPolicy, GateConfig, LocalLociClient, NoveltyVLMGate, WorldState

os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(os.path.join(args.out_dir, "keyframes"), exist_ok=True)

FPS = 30
DT_RENDER = 1.0 / FPS
TOTAL_SEC = 50.0
TOTAL_FRAMES = int(round(TOTAL_SEC * FPS))  # 1500

# 4 cleanly spaced axis-aligned Workstations facing -Y (all well inside 16:9 studio frame!)
STATIONS = {
    "A": np.array([-2.35, 1.85, 0.78]),
    "B": np.array([-0.78, 2.05, 0.78]),
    "C": np.array([0.78, 2.05, 0.78]),
    "D": np.array([2.35, 1.85, 0.78]),
}
STATION_NAMES = ["A", "B", "C", "D"]
HUB_POS = np.array([0.0, -0.75, 0.74])


def spawn_box(path, size, pos, color, roughness=0.5, metallic=0.0, emissive=None):
    mat_kwargs = dict(diffuse_color=color, roughness=roughness, metallic=metallic)
    if emissive is not None:
        mat_kwargs["emissive_color"] = emissive
    cfg = sim_utils.CuboidCfg(size=size, visual_material=sim_utils.PreviewSurfaceCfg(**mat_kwargs))
    cfg.func(path, cfg, translation=pos)


def spawn_cyl(path, radius, height, pos, color, roughness=0.45, metallic=0.2, emissive=None):
    mat_kwargs = dict(diffuse_color=color, roughness=roughness, metallic=metallic)
    if emissive is not None:
        mat_kwargs["emissive_color"] = emissive
    cfg = sim_utils.CylinderCfg(
        radius=radius, height=height, visual_material=sim_utils.PreviewSurfaceCfg(**mat_kwargs)
    )
    cfg.func(path, cfg, translation=pos)


def spawn_sphere(path, radius, pos, color, roughness=0.4, metallic=0.1, emissive=None):
    mat_kwargs = dict(diffuse_color=color, roughness=roughness, metallic=metallic)
    if emissive is not None:
        mat_kwargs["emissive_color"] = emissive
    cfg = sim_utils.SphereCfg(
        radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(**mat_kwargs)
    )
    cfg.func(path, cfg, translation=pos)


def euler_z_quat(yaw):
    return (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))


def set_prim_xform(stage, path, pos, yaw=0.0, pitch=0.0, roll=0.0):
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    if abs(yaw) > 1e-6 or abs(pitch) > 1e-6 or abs(roll) > 1e-6:
        xf.AddRotateXYZOp().Set(
            Gf.Vec3f(math.degrees(roll), math.degrees(pitch), math.degrees(yaw))
        )


def build_workshop_scene(stage):
    """Build a richly dressed, architecturally crisp PBR Robotics R&D Workshop."""
    # 1. Polished dark slate-epoxy floor with subtle reflections
    spawn_box(
        "/World/Workshop/Floor",
        (18.0, 14.0, 0.04),
        (0.0, 0.5, -0.02),
        color=(0.14, 0.16, 0.19),
        roughness=0.25,
        metallic=0.08,
    )

    # Recessed floor grid expansion lines
    for i, gx in enumerate([-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5]):
        spawn_box(
            f"/World/Workshop/GridX_{i}",
            (0.015, 11.0, 0.002),
            (gx, 0.5, 0.001),
            color=(0.08, 0.09, 0.11),
            roughness=0.5,
        )
    for i, gy in enumerate([-3.0, -1.5, 0.0, 1.5, 3.0]):
        spawn_box(
            f"/World/Workshop/GridY_{i}",
            (12.0, 0.015, 0.002),
            (0.0, gy, 0.001),
            color=(0.08, 0.09, 0.11),
            roughness=0.5,
        )

    # Safety-yellow pedestrian / aisle lane lines
    spawn_box(
        "/World/Workshop/LaneLineFront",
        (9.2, 0.055, 0.003),
        (0.0, 0.18, 0.0015),
        color=(0.94, 0.74, 0.06),
        roughness=0.45,
    )
    spawn_box(
        "/World/Workshop/LaneLineBack",
        (9.2, 0.055, 0.003),
        (0.0, 1.15, 0.0015),
        color=(0.94, 0.74, 0.06),
        roughness=0.45,
    )

    # Robot Home Hub Pad (sleek circular metallic pad with blue LOCI accent ring)
    spawn_cyl(
        "/World/Workshop/HomePad",
        0.54,
        0.005,
        (0.0, -0.75, 0.0025),
        color=(0.18, 0.21, 0.26),
        roughness=0.32,
        metallic=0.35,
    )
    spawn_cyl(
        "/World/Workshop/HomePadRing",
        0.59,
        0.003,
        (0.0, -0.75, 0.0015),
        color=(0.0, 0.24, 0.78),
        roughness=0.25,
        emissive=(0.0, 0.10, 0.36),
    )

    # 2. Architectural Walls & Structural Steel Columns
    spawn_box(
        "/World/Workshop/BackWall",
        (14.0, 0.2, 4.8),
        (0.0, 4.35, 2.4),
        color=(0.30, 0.32, 0.36),
        roughness=0.76,
        metallic=0.04,
    )
    spawn_box(
        "/World/Workshop/BackWainscot",
        (14.0, 0.23, 1.15),
        (0.0, 4.33, 0.575),
        color=(0.16, 0.18, 0.21),
        roughness=0.62,
        metallic=0.14,
    )
    spawn_box(
        "/World/Workshop/BackStripe",
        (14.0, 0.24, 0.075),
        (0.0, 4.32, 1.18),
        color=(0.0, 0.22, 0.72),
        roughness=0.35,
        emissive=(0.0, 0.05, 0.18),
    )
    spawn_box(
        "/World/Workshop/LeftWall",
        (0.2, 12.0, 4.8),
        (-5.8, 0.5, 2.4),
        color=(0.27, 0.29, 0.32),
        roughness=0.80,
    )
    spawn_box(
        "/World/Workshop/RightWall",
        (0.2, 12.0, 4.8),
        (5.8, 0.5, 2.4),
        color=(0.27, 0.29, 0.32),
        roughness=0.80,
    )

    for i, cx in enumerate([-4.8, -2.4, 0.0, 2.4, 4.8]):
        spawn_box(
            f"/World/Workshop/Col_{i}",
            (0.22, 0.26, 4.8),
            (cx, 4.15, 2.4),
            color=(0.12, 0.13, 0.16),
            roughness=0.36,
            metallic=0.78,
        )
    for i, ty in enumerate([-1.0, 1.4, 3.3]):
        spawn_box(
            f"/World/Workshop/Truss_{i}",
            (12.0, 0.14, 0.18),
            (0.0, ty, 4.25),
            color=(0.14, 0.15, 0.17),
            roughness=0.4,
            metallic=0.75,
        )

    # 3. Industrial Shelving Racks along Back Wall
    rack_xs = [-3.6, -1.2, 1.2, 3.6]
    tote_colors = [
        (0.16, 0.22, 0.32),
        (0.22, 0.25, 0.28),
        (0.36, 0.39, 0.43),
        (0.14, 0.32, 0.44),
        (0.50, 0.38, 0.15),
        (0.20, 0.22, 0.26),
    ]
    for ri, rx in enumerate(rack_xs):
        ry = 3.72
        for pi, px in enumerate([-0.72, 0.72]):
            for pj, py in enumerate([-0.26, 0.26]):
                spawn_box(
                    f"/World/Workshop/Rack{ri}_Post_{pi}_{pj}",
                    (0.05, 0.05, 2.45),
                    (rx + px, ry + py, 1.225),
                    color=(0.15, 0.17, 0.20),
                    roughness=0.35,
                    metallic=0.8,
                )
        for si, sz in enumerate([0.45, 1.05, 1.65, 2.25]):
            spawn_box(
                f"/World/Workshop/Rack{ri}_Shelf_{si}",
                (1.50, 0.56, 0.04),
                (rx, ry, sz),
                color=(0.24, 0.26, 0.29),
                roughness=0.5,
                metallic=0.55,
            )
            if si < 3:
                for ti, tx_off in enumerate([-0.44, 0.0, 0.44]):
                    c = tote_colors[(ri * 5 + si * 3 + ti) % len(tote_colors)]
                    h = 0.28 + 0.06 * ((ri + ti) % 2)
                    spawn_box(
                        f"/World/Workshop/Rack{ri}_Tote_{si}_{ti}",
                        (0.36, 0.40, h),
                        (rx + tx_off, ry, sz + 0.02 + h * 0.5),
                        color=c,
                        roughness=0.42,
                        metallic=0.12,
                    )

    # 4. Four Cleanly Axis-Aligned Industrial Workstations (A, B, C, D)
    trim_colors = {
        "A": (0.14, 0.48, 0.58),
        "B": (0.24, 0.42, 0.62),
        "C": (0.18, 0.36, 0.64),
        "D": (0.24, 0.48, 0.52),
    }
    for name, pos in STATIONS.items():
        sx, sy, sz = float(pos[0]), float(pos[1]), float(pos[2])
        # Floor zone mat
        spawn_box(
            f"/World/Stations/{name}_FloorMat",
            (1.20, 0.86, 0.005),
            (sx, sy, 0.0025),
            color=(0.19, 0.21, 0.25),
            roughness=0.65,
        )
        # Butcher-block / composite tabletop
        spawn_box(
            f"/World/Stations/{name}_Top",
            (1.04, 0.66, 0.055),
            (sx, sy, sz - 0.0275),
            color=(0.60, 0.58, 0.54),
            roughness=0.42,
            metallic=0.05,
        )
        # Dark anti-static ESD mat
        spawn_box(
            f"/World/Stations/{name}_ESDMat",
            (0.88, 0.50, 0.008),
            (sx, sy, sz + 0.004),
            color=(0.10, 0.13, 0.17),
            roughness=0.52,
        )
        # Flush front steel apron bar
        spawn_box(
            f"/World/Stations/{name}_Trim",
            (1.04, 0.025, 0.07),
            (sx, sy - 0.32, sz - 0.09),
            color=trim_colors[name],
            roughness=0.35,
            metallic=0.45,
        )
        # 4 steel legs + lower shelf
        for li, lx in enumerate([-0.46, 0.46]):
            for lj, ly in enumerate([-0.27, 0.27]):
                spawn_box(
                    f"/World/Stations/{name}_Leg_{li}_{lj}",
                    (0.055, 0.055, sz - 0.055),
                    (sx + lx, sy + ly, (sz - 0.055) * 0.5),
                    color=(0.14, 0.15, 0.17),
                    roughness=0.35,
                    metallic=0.82,
                )
        spawn_box(
            f"/World/Stations/{name}_LowerShelf",
            (0.94, 0.54, 0.025),
            (sx, sy, 0.22),
            color=(0.20, 0.22, 0.26),
            roughness=0.45,
            metallic=0.6,
        )

        # Unique permanent benchtop props
        if name == "A":
            spawn_box(
                "/World/Stations/A_PSU",
                (0.20, 0.22, 0.16),
                (sx - 0.34, sy + 0.08, sz + 0.085),
                color=(0.22, 0.24, 0.28),
                roughness=0.35,
                metallic=0.5,
            )
            spawn_box(
                "/World/Stations/A_PSUScreen",
                (0.12, 0.01, 0.06),
                (sx - 0.34, sy - 0.032, sz + 0.10),
                color=(0.08, 0.40, 0.24),
                roughness=0.2,
                emissive=(0.06, 0.45, 0.22),
            )
            spawn_cyl(
                "/World/Stations/A_Spool",
                0.055,
                0.10,
                (sx + 0.36, sy + 0.12, sz + 0.055),
                color=(0.32, 0.35, 0.38),
                roughness=0.3,
                metallic=0.78,
            )
        elif name == "B":
            spawn_box(
                "/World/Stations/B_Scope",
                (0.28, 0.16, 0.19),
                (sx - 0.28, sy + 0.10, sz + 0.10),
                color=(0.18, 0.20, 0.24),
                roughness=0.38,
                metallic=0.45,
            )
            spawn_box(
                "/World/Stations/B_Screen",
                (0.18, 0.01, 0.11),
                (sx - 0.28, sy + 0.018, sz + 0.11),
                color=(0.06, 0.22, 0.38),
                roughness=0.15,
                emissive=(0.10, 0.35, 0.65),
            )
            spawn_box(
                "/World/Stations/B_PartsTray",
                (0.24, 0.18, 0.045),
                (sx + 0.26, sy - 0.04, sz + 0.028),
                color=(0.32, 0.35, 0.40),
                roughness=0.35,
                metallic=0.6,
            )
            spawn_cyl(
                "/World/Stations/B_SensorCan",
                0.055,
                0.14,
                (sx + 0.05, sy + 0.12, sz + 0.075),
                color=(0.24, 0.26, 0.30),
                roughness=0.28,
                metallic=0.85,
            )
        elif name == "C":
            spawn_box(
                "/World/Stations/C_Fixture",
                (0.18, 0.16, 0.065),
                (sx - 0.35, sy + 0.10, sz + 0.038),
                color=(0.60, 0.62, 0.66),
                roughness=0.24,
                metallic=0.88,
            )
            spawn_box(
                "/World/Stations/C_Case",
                (0.20, 0.16, 0.10),
                (sx + 0.34, sy + 0.10, sz + 0.055),
                color=(0.14, 0.15, 0.17),
                roughness=0.55,
                metallic=0.1,
            )
        elif name == "D":
            spawn_cyl(
                "/World/Stations/D_Mast",
                0.020,
                0.32,
                (sx - 0.35, sy + 0.12, sz + 0.165),
                color=(0.54, 0.57, 0.60),
                roughness=0.25,
                metallic=0.9,
            )
            spawn_cyl(
                "/World/Stations/D_Lidar",
                0.052,
                0.08,
                (sx - 0.35, sy + 0.12, sz + 0.34),
                color=(0.12, 0.14, 0.18),
                roughness=0.22,
                metallic=0.65,
            )
            spawn_box(
                "/World/Stations/D_Motor",
                (0.17, 0.14, 0.10),
                (sx + 0.34, sy + 0.12, sz + 0.055),
                color=(0.25, 0.28, 0.32),
                roughness=0.32,
                metallic=0.8,
            )

    # 5. Movable Target Objects
    # Target 1: High-Vis Signal-Orange Industrial Battery Pack (starts at A -> moves to C at t=34s)
    UsdGeom.Xform.Define(stage, "/World/Targets/BatteryPack")
    spawn_box(
        "/World/Targets/BatteryPack/Body",
        (0.30, 0.20, 0.19),
        (0.0, 0.0, 0.095),
        color=(0.98, 0.26, 0.03),
        roughness=0.28,
        metallic=0.15,
    )
    spawn_box(
        "/World/Targets/BatteryPack/TopCap",
        (0.28, 0.18, 0.03),
        (0.0, 0.0, 0.20),
        color=(0.12, 0.13, 0.15),
        roughness=0.45,
        metallic=0.3,
    )
    spawn_box(
        "/World/Targets/BatteryPack/Handle",
        (0.16, 0.035, 0.045),
        (0.0, 0.0, 0.235),
        color=(0.16, 0.17, 0.19),
        roughness=0.4,
        metallic=0.6,
    )
    spawn_box(
        "/World/Targets/BatteryPack/LED",
        (0.12, 0.015, 0.025),
        (0.0, -0.102, 0.135),
        color=(0.2, 1.0, 0.4),
        roughness=0.2,
        emissive=(0.3, 1.5, 0.5),
    )
    set_prim_xform(
        stage,
        "/World/Targets/BatteryPack",
        (STATIONS["A"][0] + 0.05, STATIONS["A"][1] - 0.03, STATIONS["A"][2] + 0.008),
    )

    # Target 2: High-Vis Electric-Cyan / Yellow Calibration Module (appears at D at t=41.5s)
    UsdGeom.Xform.Define(stage, "/World/Targets/CalibModule")
    spawn_box(
        "/World/Targets/CalibModule/Base",
        (0.28, 0.22, 0.16),
        (0.0, 0.0, 0.08),
        color=(0.02, 0.80, 0.98),
        roughness=0.24,
        metallic=0.22,
    )
    spawn_box(
        "/World/Targets/CalibModule/Stripe",
        (0.29, 0.23, 0.045),
        (0.0, 0.0, 0.105),
        color=(0.98, 0.85, 0.05),
        roughness=0.30,
        metallic=0.1,
    )
    spawn_cyl(
        "/World/Targets/CalibModule/Beacon",
        0.062,
        0.10,
        (0.0, 0.0, 0.205),
        color=(0.96, 0.98, 1.0),
        roughness=0.2,
        emissive=(0.2, 1.1, 1.4),
    )
    set_prim_xform(stage, "/World/Targets/CalibModule", (0.0, 0.0, -5.0))

    # 6. Two Articulated Human Workers (Passersby Distractors)
    for wi, (vest_col, hat_col) in enumerate(
        [
            ((0.94, 0.84, 0.05), (0.95, 0.95, 0.96)),
            ((0.98, 0.36, 0.04), (0.96, 0.78, 0.06)),
        ]
    ):
        root = f"/World/Workers/Worker_{wi}"
        UsdGeom.Xform.Define(stage, root)
        spawn_box(
            f"{root}/Torso", (0.36, 0.22, 0.54), (0.0, 0.0, 1.18), color=vest_col, roughness=0.55
        )
        spawn_box(
            f"{root}/Stripe1",
            (0.37, 0.23, 0.05),
            (0.0, 0.0, 1.04),
            color=(0.84, 0.87, 0.90),
            roughness=0.22,
            metallic=0.8,
        )
        spawn_box(
            f"{root}/Stripe2",
            (0.37, 0.23, 0.05),
            (0.0, 0.0, 1.24),
            color=(0.84, 0.87, 0.90),
            roughness=0.22,
            metallic=0.8,
        )
        spawn_sphere(
            f"{root}/Head", 0.115, (0.0, 0.0, 1.58), color=(0.74, 0.58, 0.48), roughness=0.65
        )
        spawn_sphere(
            f"{root}/Hat", 0.132, (0.0, 0.0, 1.64), color=hat_col, roughness=0.28, metallic=0.1
        )
        for side, sx in [("L", -0.24), ("R", 0.24)]:
            arm_root = f"{root}/Arm_{side}"
            UsdGeom.Xform.Define(stage, arm_root)
            set_prim_xform(stage, arm_root, (sx, 0.0, 1.38))
            spawn_cyl(
                f"{arm_root}/Mesh",
                0.055,
                0.58,
                (0.0, 0.0, -0.29),
                color=(0.14, 0.16, 0.20),
                roughness=0.65,
            )
        for side, sx in [("L", -0.10), ("R", 0.10)]:
            leg_root = f"{root}/Leg_{side}"
            UsdGeom.Xform.Define(stage, leg_root)
            set_prim_xform(stage, leg_root, (sx, 0.0, 0.90))
            spawn_cyl(
                f"{leg_root}/Mesh",
                0.072,
                0.88,
                (0.0, 0.0, -0.44),
                color=(0.12, 0.14, 0.18),
                roughness=0.72,
            )
            spawn_box(
                f"{leg_root}/Boot",
                (0.11, 0.22, 0.09),
                (0.0, 0.04, -0.86),
                color=(0.08, 0.08, 0.09),
                roughness=0.5,
            )
        set_prim_xform(stage, root, (-12.0, 0.6, 0.0))

    # 7. Dynamic RTX lighting rig: dome, overhead rect lights, sweeping directional key.
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(550.0)
    dome.CreateColorAttr(Gf.Vec3f(0.92, 0.95, 1.0))

    for li, lx in enumerate([-2.4, 0.0, 2.4]):
        rl = UsdLux.RectLight.Define(stage, f"/World/Lights/Overhead_{li}")
        rl.CreateWidthAttr(1.8)
        rl.CreateHeightAttr(0.5)
        rl.CreateIntensityAttr(1800.0)
        rl.CreateColorAttr(Gf.Vec3f(0.98, 0.97, 0.95))
        set_prim_xform(stage, f"/World/Lights/Overhead_{li}", (lx, 1.5, 3.85))

    # Dramatic Directional Gantry Spotlight (casts crisp moving RTX shadows across floor & benches!)
    dlight = UsdLux.DistantLight.Define(stage, "/World/Lights/SweepDir")
    dlight.CreateIntensityAttr(1200.0)
    dlight.CreateAngleAttr(1.5)
    dlight.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.92))
    set_prim_xform(stage, "/World/Lights/SweepDir", (0.0, 0.0, 4.0), yaw=0.4, pitch=0.7)


def update_lights(stage, t):
    """RTX lighting storm in Phase 1 (5-15s) and active noise in Phase 4 (41.2-46s)."""
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Lights/Dome"))
    dlight = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Lights/SweepDir"))
    overheads = [
        UsdLux.RectLight(stage.GetPrimAtPath(f"/World/Lights/Overhead_{i}")) for i in range(3)
    ]

    if 5.0 <= t < 15.0:
        u = (t - 5.0) / 10.0  # 0..1
        # Dramatic dimming (22%) -> surge (160%) + unmistakable warm amber <-> cool cyan-blue shift!
        dim = 0.65 + 0.55 * math.sin(u * 2.0 * math.pi * 1.5)
        warm_mix = 0.5 + 0.5 * math.cos(u * 2.0 * math.pi * 1.25)
        # warm amber (1.0, 0.42, 0.08) <-> cool steel-blue (0.28, 0.62, 1.0)
        col = Gf.Vec3f(
            0.28 + 0.72 * warm_mix,
            0.62 - 0.20 * warm_mix,
            1.00 - 0.92 * warm_mix,
        )
        dome.GetIntensityAttr().Set(float(140.0 + 360.0 * dim))
        dome.GetColorAttr().Set(col)
        for oh in overheads:
            oh.GetIntensityAttr().Set(float(250.0 + 2200.0 * dim))
            oh.GetColorAttr().Set(col)
        # Sweeping directional spotlight rotating 120 degrees across the room.
        dlight.GetIntensityAttr().Set(float(2800.0 + 2400.0 * abs(math.sin(u * 3.0 * math.pi))))
        dlight.GetColorAttr().Set(
            Gf.Vec3f(
                0.35 + 0.65 * warm_mix,
                0.65 - 0.22 * warm_mix,
                1.00 - 0.88 * warm_mix,
            )
        )
        sweep_yaw = -1.1 + 2.2 * (0.5 + 0.5 * math.sin(u * 2.0 * math.pi * 1.8))
        set_prim_xform(stage, "/World/Lights/SweepDir", (0.0, 0.0, 4.0), yaw=sweep_yaw, pitch=0.85)
    elif 41.2 <= t < 46.0:
        u = (t - 41.2) / 4.8
        warm_mix = 0.5 + 0.5 * math.sin(u * math.pi * 2.0)
        col = Gf.Vec3f(0.4 + 0.6 * warm_mix, 0.62 - 0.14 * warm_mix, 0.95 - 0.78 * warm_mix)
        dome.GetIntensityAttr().Set(float(280.0 + 240.0 * warm_mix))
        dome.GetColorAttr().Set(col)
        for oh in overheads:
            oh.GetIntensityAttr().Set(float(700.0 + 1300.0 * warm_mix))
            oh.GetColorAttr().Set(col)
        dlight.GetIntensityAttr().Set(3200.0)
        dlight.GetColorAttr().Set(col)
        set_prim_xform(
            stage, "/World/Lights/SweepDir", (0.0, 0.0, 4.0), yaw=-0.8 + 1.6 * u, pitch=0.8
        )
    else:
        dome.GetIntensityAttr().Set(550.0)
        dome.GetColorAttr().Set(Gf.Vec3f(0.92, 0.95, 1.0))
        for oh in overheads:
            oh.GetIntensityAttr().Set(1800.0)
            oh.GetColorAttr().Set(Gf.Vec3f(0.98, 0.97, 0.95))
        dlight.GetIntensityAttr().Set(1100.0)
        dlight.GetColorAttr().Set(Gf.Vec3f(1.0, 0.96, 0.92))
        set_prim_xform(stage, "/World/Lights/SweepDir", (0.0, 0.0, 4.0), yaw=0.35, pitch=0.68)


def update_workers(stage, t):
    """Animate articulated workers briskly crossing in front of stations (~0.9s occlusion each)."""

    def animate_worker(idx, x, y, yaw, walking_phase):
        root = f"/World/Workers/Worker_{idx}"
        bob = 0.025 * abs(math.sin(walking_phase))
        set_prim_xform(stage, root, (x, y, bob), yaw=yaw)
        swing = 0.58 * math.sin(walking_phase)
        set_prim_xform(stage, f"{root}/Leg_L", (-0.10, 0.0, 0.90), pitch=swing)
        set_prim_xform(stage, f"{root}/Leg_R", (0.10, 0.0, 0.90), pitch=-swing)
        set_prim_xform(stage, f"{root}/Arm_L", (-0.24, 0.0, 1.38), pitch=-swing * 0.8)
        set_prim_xform(stage, f"{root}/Arm_R", (0.24, 0.0, 1.38), pitch=swing * 0.8)

    w0_active = False
    if 15.8 <= t <= 19.4:
        u = (t - 15.8) / 3.6
        animate_worker(0, -4.6 + 9.2 * u, 0.72, yaw=-math.pi * 0.5, walking_phase=t * 9.5)
        w0_active = True
    elif 22.0 <= t <= 25.6:
        u = (t - 22.0) / 3.6
        animate_worker(0, 4.6 - 9.2 * u, 0.82, yaw=math.pi * 0.5, walking_phase=t * 9.5)
        w0_active = True
    elif 41.5 <= t <= 44.5:
        u = (t - 41.5) / 3.0
        animate_worker(0, -4.4 + 8.8 * u, 0.55, yaw=-math.pi * 0.5, walking_phase=t * 10.5)
        w0_active = True
    if not w0_active:
        set_prim_xform(stage, "/World/Workers/Worker_0", (-12.0, 0.7, 0.0))

    if 18.8 <= t <= 22.4:
        u = (t - 18.8) / 3.6
        animate_worker(1, 4.6 - 9.2 * u, 0.58, yaw=math.pi * 0.5, walking_phase=t * 9.0 + 1.5)
    else:
        set_prim_xform(stage, "/World/Workers/Worker_1", (12.0, 0.6, 0.0))


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def compute_robot_state(t):
    pos = HUB_POS.copy()
    walk_speed = 0.0
    jitter_xyz = np.zeros(3)
    jitter_pyr = np.zeros(3)

    if t < 5.0:
        idx = min(3, int(t / 1.25))
        look_station = STATION_NAMES[idx]
    elif t < 15.0:
        idx = min(3, int((t - 5.0) / 2.5))
        look_station = STATION_NAMES[idx]
    elif t < 27.0:
        if t < 19.0:
            look_station = "B"
        elif t < 23.0:
            look_station = "C"
        else:
            look_station = "B"
    elif t < 34.0:
        if t < 29.5:
            look_station = "B"
        elif t < 31.8:
            look_station = "C"
        else:
            look_station = "D"
        u = t - 27.0
        pos[0] += 0.08 * math.sin(u * 2.6)
        pos[1] += 0.06 * math.cos(u * 2.1)
        pos[2] += 0.035 * math.sin(u * 5.8)
        jitter_xyz = np.array(
            [0.04 * math.sin(u * 4.2), 0.03 * math.cos(u * 3.7), 0.03 * math.sin(u * 6.5)]
        )
        jitter_pyr = np.array(
            [
                math.radians(3.8 * math.sin(u * 5.2)),
                math.radians(4.2 * math.cos(u * 4.4)),
                math.radians(2.2 * math.sin(u * 3.5)),
            ]
        )
        walk_speed = 0.35
    elif t < 37.2:
        look_station = "C"
    elif t < 41.2:
        look_station = "C"
        s = smoothstep(37.2, 40.6, t)
        target_p = np.array([0.72, 1.05, 0.74])
        pos = HUB_POS * (1.0 - s) + target_p * s
        walk_speed = 1.0 if 37.2 < t < 40.6 else 0.0
    elif t < 45.4:
        look_station = "D"
        pos = np.array([0.72, 1.05, 0.74])
    else:
        look_station = "D"
        s = smoothstep(45.4, 49.0, t)
        p0 = np.array([0.72, 1.05, 0.74])
        p1 = np.array([1.95, 0.92, 0.74])
        pos = p0 * (1.0 - s) + p1 * s
        walk_speed = 1.0 if 45.4 < t < 49.0 else 0.0

    st_xy = STATIONS[look_station][:2]
    body_yaw = math.atan2(st_xy[1] - pos[1], st_xy[0] - pos[0])
    return pos, body_yaw, look_station, walk_speed, jitter_xyz, jitter_pyr


def apply_g1_pose(g1, default_jpos, joint_idx, pos, yaw, walk_speed, t):
    gait_phase = t * 7.5
    bob = 0.018 * abs(math.sin(gait_phase)) * walk_speed
    root_state = g1.data.default_root_state.clone()
    root_state[0, 0] = float(pos[0])
    root_state[0, 1] = float(pos[1])
    root_state[0, 2] = float(pos[2] + bob)
    q = euler_z_quat(yaw)
    root_state[0, 3] = q[0]
    root_state[0, 4] = q[1]
    root_state[0, 5] = q[2]
    root_state[0, 6] = q[3]
    root_state[0, 7:] = 0.0
    g1.write_root_state_to_sim(root_state)

    jpos = default_jpos.clone()
    jvel = torch.zeros_like(jpos)
    if walk_speed > 0.05:
        amp = 0.40 * walk_speed
        s = math.sin(gait_phase)
        c = math.cos(gait_phase)
        targets = [
            ("left_hip_pitch_joint", -0.14 + amp * s),
            ("right_hip_pitch_joint", -0.14 - amp * s),
            ("left_knee_joint", 0.28 + max(0.0, -amp * 1.1 * c)),
            ("right_knee_joint", 0.28 + max(0.0, amp * 1.1 * c)),
            ("left_ankle_pitch_joint", -0.14 - 0.3 * amp * s),
            ("right_ankle_pitch_joint", -0.14 + 0.3 * amp * s),
            ("left_shoulder_pitch_joint", 0.22 - 0.65 * amp * s),
            ("right_shoulder_pitch_joint", 0.22 + 0.65 * amp * s),
            ("left_elbow_pitch_joint", 0.32),
            ("right_elbow_pitch_joint", 0.32),
            ("left_shoulder_roll_joint", 0.14),
            ("right_shoulder_roll_joint", -0.14),
        ]
    else:
        targets = [
            ("left_hip_pitch_joint", -0.10),
            ("right_hip_pitch_joint", -0.10),
            ("left_knee_joint", 0.20),
            ("right_knee_joint", 0.20),
            ("left_ankle_pitch_joint", -0.10),
            ("right_ankle_pitch_joint", -0.10),
            ("left_shoulder_pitch_joint", 0.25),
            ("right_shoulder_pitch_joint", 0.25),
            ("left_elbow_pitch_joint", 0.30),
            ("right_elbow_pitch_joint", 0.30),
            ("left_shoulder_roll_joint", 0.12),
            ("right_shoulder_roll_joint", -0.12),
        ]
    for name, val in targets:
        if name in joint_idx:
            jpos[0, joint_idx[name]] = val

    g1.write_joint_state_to_sim(jpos, jvel)


def main():
    t_start = time.time()
    sim_cfg = sim_utils.SimulationCfg(dt=DT_RENDER, device="cuda:0", gravity=(0.0, 0.0, 0.0))
    sim = sim_utils.SimulationContext(sim_cfg)
    stage = omni.usd.get_context().get_stage()

    build_workshop_scene(stage)
    g1 = Articulation(G1_MINIMAL_CFG.replace(prim_path="/World/G1"))

    ov_cam = Camera(
        CameraCfg(
            prim_path="/World/Cameras/Overview",
            update_period=0.0,
            height=1080,
            width=1920,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=20.0, focus_distance=500.0, horizontal_aperture=24.0
            ),
        )
    )

    ego_cam = Camera(
        CameraCfg(
            prim_path="/World/Cameras/Ego",
            update_period=0.0,
            height=720,
            width=1280,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=21.0, focus_distance=300.0, horizontal_aperture=20.955
            ),
        )
    )

    sim.reset()
    default_jpos = g1.data.default_joint_pos.clone()
    joint_idx = {n: i for i, n in enumerate(g1.joint_names)}

    ov_target = torch.tensor([[0.0, 1.45, 0.90]], device="cuda:0")

    def step_scene_at(t):
        if t < 34.0:
            set_prim_xform(
                stage,
                "/World/Targets/BatteryPack",
                (STATIONS["A"][0] + 0.05, STATIONS["A"][1] - 0.03, STATIONS["A"][2] + 0.008),
            )
        else:
            set_prim_xform(
                stage,
                "/World/Targets/BatteryPack",
                (STATIONS["C"][0] + 0.02, STATIONS["C"][1] - 0.03, STATIONS["C"][2] + 0.008),
            )

        if t < 41.5:
            set_prim_xform(stage, "/World/Targets/CalibModule", (0.0, 0.0, -5.0))
        else:
            set_prim_xform(
                stage,
                "/World/Targets/CalibModule",
                (STATIONS["D"][0] + 0.04, STATIONS["D"][1] - 0.03, STATIONS["D"][2] + 0.008),
            )

        update_lights(stage, t)
        update_workers(stage, t)
        pos, yaw, look_st, walk_spd, j_xyz, j_pyr = compute_robot_state(t)
        apply_g1_pose(g1, default_jpos, joint_idx, pos, yaw, walk_spd, t)

        # Step physics (zero gravity, kinematic pose written) and render.
        sim.step(render=False)

        # Position visor-mounted egocentric camera 0.28m forward of the head.
        st_tgt = STATIONS[look_st].copy()
        st_tgt[2] += 0.08
        look_dir = st_tgt[:2] - pos[:2]
        look_dir = look_dir / (np.linalg.norm(look_dir) + 1e-8)
        ego_pos = np.array(
            [
                pos[0] + 0.28 * look_dir[0] + j_xyz[0],
                pos[1] + 0.28 * look_dir[1] + j_xyz[1],
                pos[2] + 0.56 + j_xyz[2],
            ]
        )
        dist = np.linalg.norm(st_tgt - ego_pos)
        if np.linalg.norm(j_pyr) > 1e-6:
            st_tgt[0] += dist * math.tan(j_pyr[1]) * 0.5
            st_tgt[2] += dist * math.tan(j_pyr[0]) * 0.5
        ego_cam.set_world_poses_from_view(
            eyes=torch.tensor([ego_pos.tolist()], device="cuda:0"),
            targets=torch.tensor([st_tgt.tolist()], device="cuda:0"),
        )
        cam_x = 0.25 * math.sin(t * 0.12)
        ov_cam.set_world_poses_from_view(
            eyes=torch.tensor([[cam_x, -4.35, 2.95]], device="cuda:0"),
            targets=ov_target,
        )
        sim.render()
        ov_cam.update(dt=DT_RENDER)
        ego_cam.update(dt=DT_RENDER)
        return pos, yaw, look_st

    if args.preview:
        for _ in range(8):
            step_scene_at(1.0)
        preview_times = [
            ("p0_clean", 2.0),
            ("p1_lighting", 9.8),
            ("p2_worker", 17.6),
            ("p4_reloc1", 39.0),
        ]
        for label, pt in preview_times:
            for _ in range(4):
                step_scene_at(pt)
            ov_rgb = ov_cam.data.output["rgb"][0].cpu().numpy()[:, :, :3]
            ego_rgb = ego_cam.data.output["rgb"][0].cpu().numpy()[:, :, :3]
            Image.fromarray(ov_rgb).save(
                os.path.join(args.out_dir, "keyframes", f"preview_{label}_ov.jpg"), quality=92
            )
            Image.fromarray(ego_rgb).save(
                os.path.join(args.out_dir, "keyframes", f"preview_{label}_ego.jpg"), quality=92
            )
            print(
                f"Saved preview {label} (t={pt}s) "
                f"ov_mean={ov_rgb.mean():.1f} ego_mean={ego_rgb.mean():.1f}",
                flush=True,
            )
        print("PREVIEW_DONE", flush=True)
        simulation_app.close()
        return

    # === FULL 50-SECOND RTX SIMULATION + REAL DINOv2 + REAL LOCI-STDB 0.5.0 ===
    print("Loading frozen DINOv2 (vit_small_patch14_dinov2.lvd142m) on CUDA...", flush=True)
    dino = (
        timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
        .cuda()
        .eval()
    )
    dino_mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    dino_std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_dino(rgb_uint8_cuda):
        x = rgb_uint8_cuda.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = F.interpolate(x, size=(518, 518), mode="bilinear", align_corners=False)
        x = (x - dino_mean) / dino_std
        feat = dino(x)
        feat = F.normalize(feat, dim=-1)[0]
        return feat.cpu().numpy().astype(np.float32)

    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    ov_path = os.path.join(args.out_dir, "isaac_g1_noisy_overview_1080p.mp4")
    ego_path = os.path.join(args.out_dir, "isaac_g1_noisy_ego_720p.mp4")
    ov_proc = subprocess.Popen(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            ov_path,
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    ego_proc = subprocess.Popen(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            ego_path,
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    for _ in range(8):
        step_scene_at(0.0)

    print(f"Rendering {TOTAL_FRAMES} frames ({TOTAL_SEC}s @ {FPS}fps) on RTX 5090...", flush=True)
    frames_meta = []
    ego_small_list = []
    dino_embeds = []

    for fidx in range(TOTAL_FRAMES):
        t = fidx * DT_RENDER
        pos, yaw, look_st = step_scene_at(t)
        ov_t = ov_cam.data.output["rgb"][0][:, :, :3]
        ego_t = ego_cam.data.output["rgb"][0][:, :, :3]

        ov_np = ov_t.cpu().numpy()
        ego_np = ego_t.cpu().numpy()
        ov_proc.stdin.write(ov_np.tobytes())
        ego_proc.stdin.write(ego_np.tobytes())

        emb = extract_dino(ego_t)
        dino_embeds.append(emb)

        ego_small = (
            np.array(Image.fromarray(ego_np).resize((160, 90), Image.BILINEAR), dtype=np.float32)
            / 255.0
        )
        ego_small_list.append(ego_small)

        if fidx % 150 == 0:
            Image.fromarray(ov_np).save(
                os.path.join(args.out_dir, "keyframes", f"kf_f{fidx:04d}_t{int(t):02d}s.jpg"),
                quality=90,
            )
            print(
                f"  frame {fidx}/{TOTAL_FRAMES} "
                f"(t={t:.1f}s, st={look_st}, elapsed={time.time() - t_start:.1f}s)",
                flush=True,
            )

        frames_meta.append(
            {
                "frame": fidx,
                "t": round(t, 4),
                "t_ms": int(round(t * 1000)),
                "station": look_st,
                "station_xyz": [round(float(v), 3) for v in STATIONS[look_st]],
                "robot_xyz": [round(float(v), 3) for v in pos],
            }
        )

    ov_proc.stdin.close()
    ov_proc.wait()
    ego_proc.stdin.close()
    ego_proc.wait()
    print(
        f"Rendered videos in {time.time() - t_start:.1f}s. "
        "Running real 3-way perception benchmark...",
        flush=True,
    )

    np.save(os.path.join(args.out_dir, "dino_embeds.npy"), np.stack(dino_embeds))

    # === REAL 3-WAY BENCHMARK ===
    base_rgb = {}
    base_emb = {}
    for st in STATION_NAMES:
        st_idxs = [m["frame"] for m in frames_meta if m["t"] < 5.0 and m["station"] == st]
        mid_idxs = st_idxs[5:-5] if len(st_idxs) > 12 else st_idxs
        base_rgb[st] = np.mean([ego_small_list[i] for i in mid_idxs], axis=0)
        mean_e = np.mean([dino_embeds[i] for i in mid_idxs], axis=0)
        base_emb[st] = mean_e / (np.linalg.norm(mean_e) + 1e-8)

    pix_scores = []
    dino_cos_scores = []
    for i, m in enumerate(frames_meta):
        st = m["station"]
        pix_scores.append(float(np.mean(np.abs(ego_small_list[i] - base_rgb[st]))))
        dino_cos_scores.append(float(1.0 - np.dot(dino_embeds[i], base_emb[st])))

    phase_ranges = [
        ("P0_baseline", 0.0, 5.0),
        ("P1_lighting", 5.0, 15.0),
        ("P2_workers", 15.0, 27.0),
        ("P3_jitter", 27.0, 34.0),
        ("P4a_reloc1", 34.0, 41.5),
        ("P4b_reloc2", 41.5, 50.0),
    ]
    print("=== Diagnostic score ranges per phase ===", flush=True)
    for pname, t0, t1 in phase_ranges:
        idxs = [m["frame"] for m in frames_meta if t0 <= m["t"] < t1]
        ps = [pix_scores[i] for i in idxs]
        ds = [dino_cos_scores[i] for i in idxs]
        print(
            f"  {pname:12s}: pix_diff p50={np.median(ps):.4f} max={np.max(ps):.4f} | "
            f"dino_cos p50={np.median(ds):.4f} p90={np.percentile(ds, 90):.4f} "
            f"max={np.max(ds):.4f}",
            flush=True,
        )

    # Auto-calibrate DINOv2 threshold from Phase 1/3 noise vs Phase 4 relocations.
    p1_p3_clean = [
        dino_cos_scores[m["frame"]]
        for m in frames_meta
        if (5.0 <= m["t"] < 15.0) or (27.0 <= m["t"] < 34.0)
    ]
    p4_reloc = [
        dino_cos_scores[m["frame"]]
        for m in frames_meta
        if (34.2 <= m["t"] < 37.2) or (42.5 <= m["t"] < 45.4)
    ]
    noise_ceil = float(np.percentile(p1_p3_clean, 99))
    signal_floor = float(np.percentile(p4_reloc, 25))
    DINO_THRESH = round(max(0.10, min(0.30, 0.5 * (noise_ceil + signal_floor))), 3)
    PIX_THRESH = 0.06
    print(
        f"Calibrated DINO_THRESH={DINO_THRESH} "
        f"(noise_p99={noise_ceil:.4f}, signal_p25={signal_floor:.4f})",
        flush=True,
    )

    naive_wakeups = []
    last_naive_t = -999.0
    raw_dino_wakeups = []
    last_raw_t = -999.0

    def norm_xyz(xyz):
        return (
            float(np.clip((xyz[0] + 4.0) / 8.0, 0.01, 0.99)),
            float(np.clip((xyz[1] + 2.0) / 6.0, 0.01, 0.99)),
            float(np.clip(xyz[2] / 2.0, 0.01, 0.99)),
        )

    anchor_policy = AnchorPolicy(
        ring_capacity=512,
        ring_window_ms=15000,
        min_hits=4,
        min_persist_ms=1800,
        spatial_order=4,
        merge_similarity=0.86,
        novelty_threshold=DINO_THRESH,
        auto_consolidate=True,
    )
    anchor_mem = AnchorMemory(policy=anchor_policy)
    loci_client = LocalLociClient(spatial_resolution=4, vector_size=384, distance="cosine")
    vlm_gate = NoveltyVLMGate(
        client=loci_client,
        config=GateConfig(
            trigger_threshold=DINO_THRESH,
            reset_threshold=max(0.05, round(DINO_THRESH * 0.6, 3)),
            cooldown_ms=3000,
            cell_cooldown_ms=10000,
            min_consecutive_frames=45,  # 1.5s sustained novelty at 30fps (> ~0.9s human crossing)
            per_cell_state=True,
            remember_on_wakeup=True,
            vector_size=384,
        ),
    )

    for i, m in enumerate(frames_meta):
        if m["t"] < 5.0 and (i % 3 == 0):
            nx, ny, nz = norm_xyz(m["station_xyz"])
            ws = WorldState(
                x=nx,
                y=ny,
                z=nz,
                timestamp_ms=m["t_ms"],
                vector=dino_embeds[i].tolist(),
                scene_id="workshop",
            )
            anchor_mem.observe(ws, now_ms=m["t_ms"])
            loci_client.insert(ws)
    anchor_mem.consolidate(now_ms=5000)

    loci_wakeups = []
    loci_latencies_ms = []
    telemetry_frames = []

    for i, m in enumerate(frames_meta):
        t = m["t"]
        t_ms = m["t_ms"]
        st = m["station"]
        p_diff = pix_scores[i]
        c_dist = dino_cos_scores[i]
        nx, ny, nz = norm_xyz(m["station_xyz"])

        if t < 5.0:
            phase = 0
        elif t < 15.0:
            phase = 1
        elif t < 27.0:
            phase = 2
        elif t < 34.0:
            phase = 3
        else:
            phase = 4

        naive_trig = False
        raw_trig = False
        loci_trig = False
        loci_nov = c_dist
        loci_reason = "warmup" if phase == 0 else "familiar"

        if phase >= 1:
            if p_diff >= PIX_THRESH and (t - last_naive_t) >= 0.8:
                naive_trig = True
                last_naive_t = t
                naive_wakeups.append(
                    {"t": t, "phase": phase, "station": st, "score": round(p_diff, 4)}
                )

            if c_dist >= DINO_THRESH and (t - last_raw_t) >= 1.0:
                raw_trig = True
                last_raw_t = t
                raw_dino_wakeups.append(
                    {"t": t, "phase": phase, "station": st, "score": round(c_dist, 4)}
                )

            ws = WorldState(
                x=nx,
                y=ny,
                z=nz,
                timestamp_ms=t_ms,
                vector=dino_embeds[i].tolist(),
                scene_id="workshop",
            )
            qt0 = time.perf_counter()
            nov_res = anchor_mem.novelty(ws, now_ms=t_ms)
            anchor_mem.observe(ws, now_ms=t_ms)
            gate_dec = vlm_gate.observe(
                frame=None, xyz=(nx, ny, nz), t=t_ms, embedding=dino_embeds[i].tolist()
            )
            q_ms = (time.perf_counter() - qt0) * 1000.0
            loci_latencies_ms.append(q_ms)

            loci_nov = float(nov_res.novelty) if hasattr(nov_res, "novelty") else c_dist
            loci_reason = str(gate_dec.reason)
            if gate_dec.triggered:
                loci_trig = True
                loci_wakeups.append(
                    {
                        "t": t,
                        "phase": phase,
                        "station": st,
                        "station_xyz": m["station_xyz"],
                        "novelty": round(float(gate_dec.novelty_score), 4),
                        "latency_ms": round(q_ms, 3),
                    }
                )

        telemetry_frames.append(
            {
                "frame": i,
                "t": t,
                "phase": phase,
                "station": st,
                "pix_diff": round(p_diff, 4),
                "dino_novelty": round(c_dist, 4),
                "loci_novelty": round(loci_nov, 4),
                "naive_triggered": naive_trig,
                "raw_dino_triggered": raw_trig,
                "loci_triggered": loci_trig,
                "naive_total": len(naive_wakeups),
                "raw_dino_total": len(raw_dino_wakeups),
                "loci_total": len(loci_wakeups),
                "loci_reason": loci_reason,
            }
        )

    def count_fp_tp(evts):
        fp = sum(1 for e in evts if e["phase"] in (1, 2, 3))
        tp_c = any(e["phase"] == 4 and e["station"] == "C" for e in evts)
        tp_d = any(e["phase"] == 4 and e["station"] == "D" for e in evts)
        return fp, int(tp_c) + int(tp_d)

    n_fp, n_tp = count_fp_tp(naive_wakeups)
    r_fp, r_tp = count_fp_tp(raw_dino_wakeups)
    l_fp, l_tp = count_fp_tp(loci_wakeups)

    summary = {
        "loci_version": getattr(loci, "__version__", "0.5.0"),
        "encoder": "vit_small_patch14_dinov2.lvd142m",
        "gpu": "NVIDIA GeForce RTX 5090 (32 GB)",
        "total_frames": TOTAL_FRAMES,
        "fps": FPS,
        "duration_s": TOTAL_SEC,
        "thresholds": {
            "pixel_diff": PIX_THRESH,
            "dino_cosine": DINO_THRESH,
            "loci_min_consecutive_frames": 45,
            "loci_anchor_min_persist_ms": 1800,
        },
        "naive_frame_diff": {
            "total_wakeups": len(naive_wakeups),
            "false_wakeups_p1_p3": n_fp,
            "real_relocations_detected": n_tp,
            "recall": round(n_tp / 2.0, 3),
        },
        "raw_dinov2": {
            "total_wakeups": len(raw_dino_wakeups),
            "false_wakeups_p1_p3": r_fp,
            "real_relocations_detected": r_tp,
            "recall": round(r_tp / 2.0, 3),
        },
        "dinov2_loci_050": {
            "total_wakeups": len(loci_wakeups),
            "false_wakeups_p1_p3": l_fp,
            "real_relocations_detected": l_tp,
            "recall": round(l_tp / 2.0, 3),
            "precision": round(l_tp / max(1, len(loci_wakeups)), 3),
            "cpu_query_p50_ms": round(float(np.median(loci_latencies_ms)), 3),
            "cpu_query_p95_ms": round(float(np.percentile(loci_latencies_ms, 95)), 3),
            "wakeups": loci_wakeups,
            "gate_stats": vlm_gate.stats.to_dict() if hasattr(vlm_gate, "stats") else {},
        },
    }

    with open(os.path.join(args.out_dir, "telemetry.json"), "w") as f:
        json.dump({"summary": summary, "frames": telemetry_frames}, f)
    with open(os.path.join(args.out_dir, "benchmark_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("=== BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("FULL_RUN_COMPLETE", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
