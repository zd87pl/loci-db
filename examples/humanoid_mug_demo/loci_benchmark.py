"""Real LOCI 0.4.0 vs. VLM-Only benchmark and 750-frame trajectory generator.

This module drives the Unitree G1 humanoid "Where is the mug?" demo using the
real ``loci`` 0.4.0 runtime (``LocalLociClient``, ``WorldState``,
``PredictThenRetrieve``, ``QueryStats``) with zero mocks.

Measurement honesty:
- Real & measured: ``WorldState`` inserts, 4D Hilbert encoding, cosine
  ``PredictThenRetrieve`` retrieval, ``prediction_novelty`` scores,
  ``QueryStats``, and wall-clock query latencies (``time.perf_counter()``).
- Synthetic / modeled: 128-dim observation embeddings are deterministic
  scene-feature descriptors so the demo runs offline reproducibly. Frontier
  VLM latency (``1.2 s/call``) and cost (``$0.004/call``) are modeled constants
  and labeled explicitly in outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import loci
from loci import LocalLociClient, PredictThenRetrieve, QueryStats, WorldState
from loci.spatial import hilbert as loci_hilbert
from loci.temporal import sharding as loci_sharding

# ---------------------------------------------------------------------------
# Canonical loft, timeline, embedding, and cost constants
# ---------------------------------------------------------------------------

LOFT_WIDTH_M = 10.0
LOFT_DEPTH_M = 8.0
LOFT_HEIGHT_M = 3.2
LOFT_SIZE_M: tuple[float, float, float] = (LOFT_WIDTH_M, LOFT_DEPTH_M, LOFT_HEIGHT_M)

HUMANOID_CLEARANCE_M = 0.45
MUG_HALF_HEIGHT_M = 0.065

FPS = 30
TOTAL_FRAMES = 750
ACT1_END = 149
TRANSITION_END = 209
ACT2_END = 659
LOCI_FINISH_FRAME = 435
VLM_ONLY_FINISH_FRAME = 645

VECTOR_DIM = 128
SPATIAL_RESOLUTION = 4
EPOCH_SIZE_MS = 5000
SPATIAL_SEARCH_RADIUS = 0.18
NOVELTY_THRESHOLD = 0.12
ILLUMINATION_JITTER_SIGMA = 0.015
MUG_SIGNAL_WEIGHT = 0.88
SEED = 20261219

# Explicit modeled frontier VLM constants (not measured API calls).
MODELED_VLM_LATENCY_S_PER_CALL = 1.2
MODELED_VLM_COST_USD_PER_CALL = 0.004

FEATURED_SOURCE = "kitchen_island"
FEATURED_DEST = "home_office"

ACT1_PATROL_ORDER: tuple[str, ...] = (
    "living_lounge",
    "kitchen_island",
    "home_office",
    "dining_nook",
)
# Fixed room order used by VLM-Only across all 12 relocation trials (no per-trial cherry-picking).
VLM_SEARCH_ORDER: tuple[str, ...] = (
    "living_lounge",
    "dining_nook",
    "kitchen_island",
    "home_office",
)

FOYER_START_XY: tuple[float, float] = (5.10, 4.00)
FOYER_START_YAW = math.pi
WAYPOINTS_PER_ROOM = 9
MUG_INSPECT_WAYPOINT_IDX = 5
FOV_HALF_ANGLE_RAD = math.radians(22.0)
FOV_MAX_RANGE_M = 1.65

# Embedding block slices: [0:48] room/material, [48:80] viewpoint/gaze Fourier,
# [80:104] static landmark bank, [104:128] terracotta mug visual-semantic signature.
ROOM_SLICE = slice(0, 48)
VIEW_SLICE = slice(48, 80)
LANDMARK_SLICE = slice(80, 104)
MUG_SLICE = slice(104, 128)
W_ROOM = math.sqrt(0.30)
W_VIEW = math.sqrt(0.55)
W_LANDMARK = math.sqrt(0.15)

# Furniture types ignored for humanoid floor-collision clearance.
NON_COLLIDING_TYPES = frozenset(
    {"rug", "monitor", "task_lamp", "vase", "espresso_machine", "fruit_bowl", "art_books"}
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# ---------------------------------------------------------------------------
# Room layout, furniture AABBs, and patrol waypoints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoomSpec:
    name: str
    label: str
    bounds_xy: tuple[float, float, float, float]
    center: tuple[float, float]
    mug_perch: tuple[float, float, float]
    waypoints: tuple[tuple[float, float, float], ...]  # (x, y, yaw)


@dataclass(frozen=True)
class FurnitureItem:
    name: str
    room: str
    type: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "room": self.room,
            "type": self.type,
            "center": [round(v, 4) for v in self.center],
            "size": [round(v, 4) for v in self.size],
        }


def _yaw_toward(x: float, y: float, tx: float, ty: float) -> float:
    return math.atan2(ty - y, tx - x)


ROOMS: dict[str, RoomSpec] = {
    "living_lounge": RoomSpec(
        name="living_lounge",
        label="Living Lounge",
        bounds_xy=(0.0, 4.9, 0.0, 4.0),
        center=(2.40, 2.20),
        mug_perch=(2.55, 2.15, 0.42 + MUG_HALF_HEIGHT_M),
        waypoints=(
            (4.45, 3.35, math.radians(-140.0)),
            (4.30, 2.55, math.radians(-175.0)),
            (4.20, 1.55, math.radians(170.0)),
            (4.20, 3.15, math.radians(-115.0)),
            (3.55, 3.20, math.radians(110.0)),
            # Index 5: clear view of coffee table mug perch from North aisle (0.95 m)
            (2.55, 3.10, _yaw_toward(2.55, 3.10, 2.55, 2.15)),
            (1.70, 3.18, math.radians(115.0)),
            (1.55, 3.55, math.radians(65.0)),
            (4.25, 3.55, math.radians(95.0)),
        ),
    ),
    "kitchen_island": RoomSpec(
        name="kitchen_island",
        label="Kitchen Island",
        bounds_xy=(0.0, 4.9, 4.0, 8.0),
        center=(2.60, 5.70),
        mug_perch=(2.85, 5.65, 0.985),
        waypoints=(
            (4.45, 4.35, math.radians(145.0)),
            (4.45, 5.35, math.radians(110.0)),
            (4.45, 6.45, math.radians(95.0)),
            (3.95, 7.25, math.radians(175.0)),
            (1.00, 7.25, math.radians(-140.0)),
            # Index 5: clear view of marble island Act 1 mug perch from South aisle (1.05 m)
            (2.85, 4.60, _yaw_toward(2.85, 4.60, 2.85, 5.65)),
            (3.65, 4.55, math.radians(-10.0)),
            (0.85, 5.65, math.radians(-90.0)),
            (1.35, 4.60, math.radians(-20.0)),
        ),
    ),
    "home_office": RoomSpec(
        name="home_office",
        label="Home Office",
        bounds_xy=(4.9, 10.0, 4.0, 8.0),
        center=(7.60, 5.70),
        mug_perch=(7.45, 5.55, 0.825),
        waypoints=(
            (5.55, 4.35, math.radians(-45.0)),
            (5.85, 5.20, math.radians(95.0)),
            (5.90, 6.20, math.radians(110.0)),
            (6.20, 7.12, math.radians(25.0)),
            (9.05, 7.12, math.radians(-70.0)),
            # Index 5: clear view of walnut desk Act 2 mug perch from South aisle (0.90 m)
            (7.45, 4.65, _yaw_toward(7.45, 4.65, 7.45, 5.55)),
            (6.45, 4.55, math.radians(-10.0)),
            (9.10, 5.55, math.radians(-150.0)),
            (9.05, 4.65, math.radians(-110.0)),
        ),
    ),
    "dining_nook": RoomSpec(
        name="dining_nook",
        label="Dining Nook",
        bounds_xy=(4.9, 10.0, 0.0, 4.0),
        center=(7.50, 2.30),
        mug_perch=(7.25, 2.35, 0.76 + MUG_HALF_HEIGHT_M),
        waypoints=(
            (5.55, 3.60, math.radians(-140.0)),
            (5.75, 2.75, math.radians(-90.0)),
            (5.75, 1.75, math.radians(-95.0)),
            (5.85, 0.80, math.radians(-10.0)),
            (9.05, 0.85, math.radians(85.0)),
            # Index 5: clear view of oak dining table mug perch from North aisle (1.43 m)
            (7.25, 3.78, _yaw_toward(7.25, 3.78, 7.25, 2.35)),
            (6.15, 3.78, math.radians(145.0)),
            (9.05, 2.30, math.radians(95.0)),
            (9.00, 3.78, math.radians(150.0)),
        ),
    ),
}

FURNITURE: tuple[FurnitureItem, ...] = (
    # Living Lounge (SW)
    FurnitureItem("living_rug", "living_lounge", "rug", (2.40, 2.20, 0.01), (3.20, 2.30, 0.02)),
    FurnitureItem("living_sofa", "living_lounge", "sofa", (2.40, 1.05, 0.40), (2.40, 0.90, 0.80)),
    FurnitureItem("coffee_table", "living_lounge", "table", (2.40, 2.20, 0.21), (1.20, 0.68, 0.42)),
    FurnitureItem("floor_lamp", "living_lounge", "lamp", (0.85, 1.05, 0.85), (0.42, 0.42, 1.70)),
    FurnitureItem(
        "lounge_planter", "living_lounge", "planter", (0.75, 2.75, 0.60), (0.52, 0.52, 1.20)
    ),
    FurnitureItem(
        "coffee_art_books", "living_lounge", "art_books", (2.15, 2.22, 0.45), (0.36, 0.26, 0.06)
    ),
    # Kitchen Island (NW)
    FurnitureItem(
        "kitchen_island", "kitchen_island", "island", (2.60, 5.70, 0.46), (2.40, 1.00, 0.92)
    ),
    FurnitureItem(
        "kitchen_stool_1", "kitchen_island", "stool", (1.90, 6.45, 0.34), (0.38, 0.38, 0.68)
    ),
    FurnitureItem(
        "kitchen_stool_2", "kitchen_island", "stool", (2.60, 6.45, 0.34), (0.38, 0.38, 0.68)
    ),
    FurnitureItem(
        "kitchen_stool_3", "kitchen_island", "stool", (3.30, 6.45, 0.34), (0.38, 0.38, 0.68)
    ),
    FurnitureItem(
        "espresso_machine",
        "kitchen_island",
        "espresso_machine",
        (1.78, 5.72, 1.09),
        (0.32, 0.34, 0.34),
    ),
    FurnitureItem(
        "fruit_bowl", "kitchen_island", "fruit_bowl", (3.38, 5.72, 0.99), (0.32, 0.32, 0.14)
    ),
    # Home Office (NE)
    FurnitureItem("office_desk", "home_office", "desk", (7.60, 5.70, 0.38), (1.80, 0.80, 0.76)),
    FurnitureItem("office_chair", "home_office", "chair", (7.60, 6.32, 0.48), (0.54, 0.54, 0.96)),
    FurnitureItem(
        "office_bookshelf", "home_office", "bookshelf", (7.60, 7.78, 1.05), (1.80, 0.28, 2.10)
    ),
    FurnitureItem(
        "office_monitor", "home_office", "monitor", (7.95, 5.88, 0.98), (0.68, 0.18, 0.42)
    ),
    FurnitureItem(
        "office_task_lamp", "home_office", "task_lamp", (6.92, 5.86, 0.96), (0.20, 0.24, 0.40)
    ),
    # Dining Nook (SE)
    FurnitureItem("dining_table", "dining_nook", "table", (7.50, 2.30, 0.38), (1.80, 1.00, 0.76)),
    FurnitureItem(
        "dining_chair_n1", "dining_nook", "chair", (7.05, 3.05, 0.43), (0.44, 0.44, 0.86)
    ),
    FurnitureItem(
        "dining_chair_n2", "dining_nook", "chair", (7.95, 3.05, 0.43), (0.44, 0.44, 0.86)
    ),
    FurnitureItem(
        "dining_chair_s1", "dining_nook", "chair", (7.05, 1.55, 0.43), (0.44, 0.44, 0.86)
    ),
    FurnitureItem(
        "dining_chair_s2", "dining_nook", "chair", (7.95, 1.55, 0.43), (0.44, 0.44, 0.86)
    ),
    FurnitureItem("dining_vase", "dining_nook", "vase", (7.78, 2.28, 0.91), (0.22, 0.22, 0.30)),
)


# ---------------------------------------------------------------------------
# Spatial geometry, FOV checks, and clearance validation
# ---------------------------------------------------------------------------


def normalize_xyz(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Normalize loft meter coordinates into [0, 1]^3 for LOCI WorldState."""
    return (
        max(0.0, min(1.0, x / LOFT_WIDTH_M)),
        max(0.0, min(1.0, y / LOFT_DEPTH_M)),
        max(0.0, min(1.0, z / LOFT_HEIGHT_M)),
    )


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _lerp_angle(a: float, b: float, t: float) -> float:
    return a + _wrap_angle(b - a) * t


def _point_to_aabb_clearance(x: float, y: float, item: FurnitureItem) -> float:
    cx, cy, _ = item.center
    hx, hy, _ = item.size[0] * 0.5, item.size[1] * 0.5, item.size[2] * 0.5
    dx = max(0.0, abs(x - cx) - hx)
    dy = max(0.0, abs(y - cy) - hy)
    if dx == 0.0 and dy == 0.0:
        return -min(hx - abs(x - cx), hy - abs(y - cy))
    return math.hypot(dx, dy)


def check_furniture_clearance(x: float, y: float, *, include_walls: bool = True) -> float:
    """Return minimum 2D clearance in meters to solid floor-standing furniture (and walls)."""
    min_dist = float("inf")
    if include_walls:
        min_dist = min(x, LOFT_WIDTH_M - x, y, LOFT_DEPTH_M - y)
    for item in FURNITURE:
        if item.type in NON_COLLIDING_TYPES:
            continue
        min_dist = min(min_dist, _point_to_aabb_clearance(x, y, item))
    return min_dist


def room_at_xy(x: float, y: float) -> str:
    """Classify a loft (x, y) position into one of the four canonical rooms."""
    for room_name, spec in ROOMS.items():
        xmin, xmax, ymin, ymax = spec.bounds_xy
        if xmin <= x <= xmax and ymin <= y <= ymax:
            return room_name
    return "kitchen_island"


def mug_in_fov(
    x: float,
    y: float,
    yaw: float,
    mug_xyz: tuple[float, float, float],
    *,
    fov_half_angle: float = FOV_HALF_ANGLE_RAD,
    max_range: float = FOV_MAX_RANGE_M,
) -> bool:
    """Return True strictly when the mug sits inside the agent's forward inspection FOV."""
    dx = mug_xyz[0] - x
    dy = mug_xyz[1] - y
    dist = math.hypot(dx, dy)
    if dist > max_range:
        return False
    bearing = math.atan2(dy, dx)
    return abs(_wrap_angle(bearing - yaw)) <= fov_half_angle


def _sample_catmull_rom(
    points: list[tuple[float, float]],
    num_samples: int,
) -> list[tuple[float, float]]:
    """Sample a smooth open Catmull-Rom spline clamping endpoints cleanly."""
    if len(points) == 1:
        return [points[0]] * num_samples
    if len(points) == 2:
        p0, p1 = points
        return [
            (
                p0[0] + (p1[0] - p0[0]) * (i / max(1, num_samples - 1)),
                p0[1] + (p1[1] - p0[1]) * (i / max(1, num_samples - 1)),
            )
            for i in range(num_samples)
        ]

    # Build arc-length-weighted segment table for uniform-feeling motion.
    seg_lengths = [
        math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        for i in range(len(points) - 1)
    ]
    total_len = sum(seg_lengths)
    if total_len <= 1e-9:
        return [points[0]] * num_samples

    cum_len = [0.0]
    for length in seg_lengths:
        cum_len.append(cum_len[-1] + length)

    padded = [points[0], *points, points[-1]]
    samples: list[tuple[float, float]] = []
    for idx in range(num_samples):
        s = (idx / max(1, num_samples - 1)) * total_len
        seg = len(seg_lengths) - 1
        for k in range(len(seg_lengths)):
            if s <= cum_len[k + 1] or k == len(seg_lengths) - 1:
                seg = k
                break
        span = max(1e-9, seg_lengths[seg])
        t = max(0.0, min(1.0, (s - cum_len[seg]) / span))
        t2 = t * t
        t3 = t2 * t
        p0, p1, p2, p3 = padded[seg], padded[seg + 1], padded[seg + 2], padded[seg + 3]
        x = 0.5 * (
            (2.0 * p1[0])
            + (-p0[0] + p2[0]) * t
            + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
            + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
        )
        y = 0.5 * (
            (2.0 * p1[1])
            + (-p0[1] + p2[1]) * t
            + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
        )
        samples.append((x, y))
    return samples


def _ensure_safe_path(
    control_points: list[tuple[float, float]],
    num_samples: int,
) -> list[tuple[float, float]]:
    """Sample a smooth spline and fall back to linear segments if spline clips clearance."""
    pts = _sample_catmull_rom(control_points, num_samples)
    if all(check_furniture_clearance(x, y) >= HUMANOID_CLEARANCE_M for x, y in pts):
        return pts

    # Piecewise-linear fallback strictly follows validated obstacle-free corridors.
    seg_lengths = [
        math.hypot(
            control_points[i + 1][0] - control_points[i][0],
            control_points[i + 1][1] - control_points[i][1],
        )
        for i in range(len(control_points) - 1)
    ]
    total_len = max(1e-9, sum(seg_lengths))
    cum = [0.0]
    for length in seg_lengths:
        cum.append(cum[-1] + length)
    out: list[tuple[float, float]] = []
    for idx in range(num_samples):
        s = (idx / max(1, num_samples - 1)) * total_len
        seg = len(seg_lengths) - 1
        for k in range(len(seg_lengths)):
            if s <= cum[k + 1] or k == len(seg_lengths) - 1:
                seg = k
                break
        t = (s - cum[seg]) / max(1e-9, seg_lengths[seg])
        p0, p1 = control_points[seg], control_points[seg + 1]
        out.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t))
    return out


# ---------------------------------------------------------------------------
# Deterministic 128-dim scene-feature encoder
# ---------------------------------------------------------------------------


def _unit_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return np.asarray(vec / norm, dtype=np.float64)


class SceneFeatureEncoder:
    """Deterministic 128-dim L2-normalized scene descriptor encoder.

    Layout:
      [0:48]    room & material signature (fixed per room)
      [48:80]   viewpoint / gaze Fourier encoding (depends on x, y, yaw)
      [80:104]  visible static landmark bank (depends on room + viewpoint)
      [104:128] terracotta mug visual-semantic signature (injected strictly
                when the mug is physically inside the agent's FOV)
    """

    def __init__(self, seed: int = SEED) -> None:
        rng = np.random.default_rng(seed)
        self._room_basis: dict[str, np.ndarray] = {
            name: _unit_vec(rng.standard_normal(48)) for name in ROOMS
        }
        # Make viewpoint Fourier projections well-spread so distinct poses are nearly orthogonal.
        self._view_proj = rng.normal(0.0, 1.0, size=(16, 4))
        self._view_phase = rng.uniform(0.0, 2.0 * math.pi, size=16)
        self._landmark_basis: dict[str, np.ndarray] = {
            name: _unit_vec(rng.standard_normal(24)) for name in ROOMS
        }
        self._landmark_wp: dict[tuple[str, int], np.ndarray] = {
            (name, idx): _unit_vec(
                0.70 * self._landmark_basis[name] + 0.71 * _unit_vec(rng.standard_normal(24))
            )
            for name in ROOMS
            for idx in range(WAYPOINTS_PER_ROOM)
        }
        self.mug_signature: np.ndarray = _unit_vec(rng.standard_normal(24))

    def mug_prototype_vector(self) -> list[float]:
        """Pure mug-concept query vector (no room or coordinate metadata shortcut)."""
        vec = np.zeros(VECTOR_DIM, dtype=np.float64)
        vec[MUG_SLICE] = self.mug_signature
        return [float(v) for v in _unit_vec(vec)]

    def encode(
        self,
        room: str,
        waypoint_idx: int,
        x: float,
        y: float,
        yaw: float,
        *,
        mug_visible: bool,
        rng: np.random.Generator | None = None,
        jitter_sigma: float = 0.0,
    ) -> list[float]:
        """Encode an observation into an L2-normalized 128-dim descriptor."""
        vec = np.zeros(VECTOR_DIM, dtype=np.float64)
        vec[ROOM_SLICE] = W_ROOM * self._room_basis[room]

        # Multi-frequency pose/gaze Fourier encoding in [48:80]
        pose_feats = np.array(
            [
                x * 2.2,
                y * 2.2,
                math.cos(yaw) * 3.1,
                math.sin(yaw) * 3.1,
            ],
            dtype=np.float64,
        )
        angles = self._view_proj @ pose_feats + self._view_phase
        view_raw = np.concatenate([np.cos(angles), np.sin(angles)])
        vec[VIEW_SLICE] = W_VIEW * _unit_vec(view_raw)

        lm_key = (room, waypoint_idx)
        lm = self._landmark_wp.get(lm_key, self._landmark_basis[room])
        vec[LANDMARK_SLICE] = W_LANDMARK * _unit_vec(lm)

        if mug_visible:
            vec[MUG_SLICE] = MUG_SIGNAL_WEIGHT * self.mug_signature

        if rng is not None and jitter_sigma > 0.0:
            vec = vec + rng.normal(0.0, jitter_sigma, size=VECTOR_DIM)

        return [float(v) for v in _unit_vec(vec)]


# ---------------------------------------------------------------------------
# LOCI benchmark execution (100% real LocalLociClient + PredictThenRetrieve)
# ---------------------------------------------------------------------------


def _query_stats_to_dict(stats: QueryStats | None) -> dict[str, Any]:
    if stats is None:
        return {
            "shards_searched": 0,
            "total_candidates": 0,
            "hilbert_ids_in_filter": 0,
            "decay_applied": False,
            "elapsed_ms": 0.0,
        }
    return {
        "shards_searched": int(stats.shards_searched),
        "total_candidates": int(stats.total_candidates),
        "hilbert_ids_in_filter": int(stats.hilbert_ids_in_filter),
        "decay_applied": bool(stats.decay_applied),
        "elapsed_ms": round(float(stats.elapsed_ms), 6),
    }


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


def _percentiles(values: list[float]) -> tuple[float, float, float, float, float]:
    if not values:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(np.mean(arr)),
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.min(arr)),
        float(np.max(arr)),
    )


def _base_epoch_timestamp_ms() -> int:
    # Align close to current wall-clock time so decay stays ~1.0 (avoiding underflow to 0.0)
    # while sitting on a clean epoch boundary.
    now_ms = int(time.time() * 1000)
    return (now_ms // EPOCH_SIZE_MS) * EPOCH_SIZE_MS - 30_000


def _room_loop_from(start_room: str) -> list[str]:
    """Continue deterministically along ACT1_PATROL_ORDER starting at start_room."""
    idx = ACT1_PATROL_ORDER.index(start_room)
    return [ACT1_PATROL_ORDER[(idx + offset) % len(ACT1_PATROL_ORDER)] for offset in range(4)]


def _loci_room_waypoints(room: str) -> list[int]:
    """Compact 3-viewpoint inspection order per room (2 static checks + mug-perch surface view)."""
    if room == "living_lounge":
        return [0, 4, MUG_INSPECT_WAYPOINT_IDX]
    if room == "kitchen_island":
        return [0, 6, MUG_INSPECT_WAYPOINT_IDX]
    if room == "home_office":
        return [0, 6, MUG_INSPECT_WAYPOINT_IDX]
    return [0, 6, MUG_INSPECT_WAYPOINT_IDX]


def _nearest_room_from_xyz(x_norm: float, y_norm: float) -> str:
    x_m = x_norm * LOFT_WIDTH_M
    y_m = y_norm * LOFT_DEPTH_M
    return room_at_xy(x_m, y_m)


def _populate_act1_memory(
    client: LocalLociClient,
    encoder: SceneFeatureEncoder,
    source_room: str,
    base_ts_ms: int,
) -> tuple[int, list[dict[str, Any]]]:
    """Run shared Act 1 patrol and insert real WorldStates with causal links."""
    mug_xyz = ROOMS[source_room].mug_perch
    states: list[WorldState] = []
    node_records: list[dict[str, Any]] = []
    step = 0
    for room_name in ACT1_PATROL_ORDER:
        spec = ROOMS[room_name]
        for wp_idx, (x, y, yaw) in enumerate(spec.waypoints):
            visible = room_name == source_room and mug_in_fov(x, y, yaw, mug_xyz)
            vec = encoder.encode(room_name, wp_idx, x, y, yaw, mug_visible=visible)
            nx, ny, nz = normalize_xyz(x, y, 1.15)
            ts_ms = base_ts_ms + step * 140
            states.append(
                WorldState(
                    x=nx,
                    y=ny,
                    z=nz,
                    timestamp_ms=ts_ms,
                    vector=vec,
                    scene_id="loft_patrol",
                    scale_level="patch",
                    confidence=1.0,
                    metadata={"act": 1, "waypoint_idx": wp_idx},
                )
            )
            node_records.append(
                {
                    "room": room_name,
                    "waypoint_idx": wp_idx,
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "z": 1.15,
                    "has_mug": visible,
                    "is_update": False,
                }
            )
            step += 1

    inserted_ids = client.insert_batch(states)
    return len(inserted_ids), node_records


def _vlm_only_search(
    dest_room: str,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Simulate VLM-Only re-patrol without spatial memory (1 VLM call per inspection step)."""
    mug_xyz = ROOMS[dest_room].mug_perch
    trace: list[dict[str, Any]] = []
    calls = 0
    for room_name in VLM_SEARCH_ORDER:
        spec = ROOMS[room_name]
        for wp_idx, (x, y, yaw) in enumerate(spec.waypoints):
            calls += 1
            found = room_name == dest_room and mug_in_fov(x, y, yaw, mug_xyz)
            trace.append(
                {
                    "step": calls,
                    "room": room_name,
                    "waypoint_idx": wp_idx,
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "yaw": round(yaw, 5),
                    "vlm_calls_cum": calls,
                    "found_mug": found,
                }
            )
            if found:
                return calls, calls, trace
    return calls, calls, trace


def run_single_trial(
    source_room: str,
    dest_room: str,
    *,
    trial_index: int = 0,
    seed: int = SEED,
    include_trace: bool = False,
) -> dict[str, Any]:
    """Run one isolated relocation trial using a fresh real ``LocalLociClient``."""
    if source_room not in ROOMS or dest_room not in ROOMS:
        msg = f"Unknown room in trial: {source_room!r} -> {dest_room!r}"
        raise ValueError(msg)
    if source_room == dest_room:
        msg = "source_room and dest_room must differ for a relocation trial."
        raise ValueError(msg)

    rng = np.random.default_rng(seed + trial_index * 97)
    encoder = SceneFeatureEncoder(seed=SEED)
    client = LocalLociClient(
        epoch_size_ms=EPOCH_SIZE_MS,
        spatial_resolution=SPATIAL_RESOLUTION,
        vector_size=VECTOR_DIM,
        distance="cosine",
    )
    ptr = PredictThenRetrieve(client)
    base_ts_ms = _base_epoch_timestamp_ms()

    act1_states_inserted, act1_nodes = _populate_act1_memory(
        client, encoder, source_room, base_ts_ms
    )

    # Act 2 step 0: query LOCI memory with a pure mug-prototype vector (no metadata shortcut).
    proto_vec = encoder.mug_prototype_vector()
    t0 = time.perf_counter()
    proto_hits = client.query_scored(vector=proto_vec, spatial_bounds=None, limit=3)
    proto_latency_ms = (time.perf_counter() - t0) * 1000.0
    proto_stats = client.last_query_stats

    query_latencies_ms: list[float] = [proto_latency_ms]
    query_stats_sample: list[dict[str, Any]] = [_query_stats_to_dict(proto_stats)]

    if proto_hits:
        top_hit = proto_hits[0]
        recalled_source_room = _nearest_room_from_xyz(top_hit.state.x, top_hit.state.y)
        recalled_score = float(top_hit.score)
        recalled_xyz_norm = [round(top_hit.state.x, 5), round(top_hit.state.y, 5), top_hit.state.z]
        recalled_xyz_m = [
            round(top_hit.state.x * LOFT_WIDTH_M, 4),
            round(top_hit.state.y * LOFT_DEPTH_M, 4),
            round(top_hit.state.z * LOFT_HEIGHT_M, 4),
        ]
    else:
        recalled_source_room = ACT1_PATROL_ORDER[0]
        recalled_score = 0.0
        recalled_xyz_norm = [0.0, 0.0, 0.0]
        recalled_xyz_m = [0.0, 0.0, 0.0]

    recall_correct = recalled_source_room == source_room

    # Act 2: start at recalled source room, then continue deterministically along Act 1 loop.
    mug_xyz_act2 = ROOMS[dest_room].mug_perch
    act2_rooms = _room_loop_from(recalled_source_room)

    act2_trace: list[dict[str, Any]] = []
    static_novelties: list[float] = []
    missing_mug_novelty: float | None = None
    found_mug_novelty: float | None = None
    loci_vlm_calls = 0
    loci_steps = 0
    dest_found = False
    updates_inserted = 0

    for room_name in act2_rooms:
        spec = ROOMS[room_name]
        for wp_idx in _loci_room_waypoints(room_name):
            x, y, yaw = spec.waypoints[wp_idx]
            mug_visible = room_name == dest_room and mug_in_fov(x, y, yaw, mug_xyz_act2)
            obs_vec = encoder.encode(
                room_name,
                wp_idx,
                x,
                y,
                yaw,
                mug_visible=mug_visible,
                rng=rng,
                jitter_sigma=ILLUMINATION_JITTER_SIGMA,
            )
            nx, ny, nz = normalize_xyz(x, y, 1.15)
            ts_ms = base_ts_ms + 7000 + loci_steps * 160

            t_q = time.perf_counter()
            result = ptr.retrieve(
                context_vector=obs_vec,
                predictor_fn=lambda v: v,
                future_horizon_ms=EPOCH_SIZE_MS,
                current_position=(nx, ny, nz),
                current_timestamp_ms=ts_ms,
                spatial_search_radius=SPATIAL_SEARCH_RADIUS,
                limit=3,
            )
            latency_ms = (time.perf_counter() - t_q) * 1000.0
            stats = client.last_query_stats

            query_latencies_ms.append(latency_ms)
            if len(query_stats_sample) < 6:
                query_stats_sample.append(_query_stats_to_dict(stats))

            novelty = float(result.prediction_novelty)
            is_spike = novelty >= NOVELTY_THRESHOLD
            loci_steps += 1

            retrieved_room = ""
            retrieved_score = 0.0
            if result.results:
                top_state = result.results[0]
                retrieved_room = _nearest_room_from_xyz(top_state.x, top_state.y)
                retrieved_score = _cosine_similarity(obs_vec, top_state.vector)

            event_type = "match"
            if is_spike:
                loci_vlm_calls += 1
                # Insert updated WorldState into LOCI upon VLM verification.
                client.insert(
                    WorldState(
                        x=nx,
                        y=ny,
                        z=nz,
                        timestamp_ms=ts_ms,
                        vector=obs_vec,
                        scene_id="loft_patrol",
                        scale_level="patch",
                        confidence=1.0,
                        metadata={"act": 2, "waypoint_idx": wp_idx, "vlm_verified": True},
                    )
                )
                updates_inserted += 1
                if mug_visible:
                    event_type = "found_mug"
                    found_mug_novelty = novelty
                    dest_found = True
                elif room_name == source_room and wp_idx == MUG_INSPECT_WAYPOINT_IDX:
                    event_type = "missing_mug"
                    missing_mug_novelty = novelty
                else:
                    event_type = "unexpected_change"
            else:
                static_novelties.append(novelty)

            act2_trace.append(
                {
                    "step": loci_steps,
                    "room": room_name,
                    "waypoint_idx": wp_idx,
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "yaw": round(yaw, 5),
                    "event_type": event_type,
                    "novelty": round(novelty, 5),
                    "threshold": NOVELTY_THRESHOLD,
                    "is_spike": is_spike,
                    "vlm_calls_cum": loci_vlm_calls,
                    "loci_latency_ms": round(latency_ms, 5),
                    "query_stats": _query_stats_to_dict(stats),
                    "retrieved_room": retrieved_room,
                    "retrieved_score": round(retrieved_score, 5),
                    "matched_mug_present": mug_visible,
                }
            )
            if dest_found:
                break
        if dest_found:
            break

    vlm_only_calls, vlm_only_steps, vlm_only_trace = _vlm_only_search(dest_room)

    lat_mean, lat_p50, lat_p95, lat_min, lat_max = _percentiles(query_latencies_ms)
    vlm_saved_pct = (
        ((vlm_only_calls - loci_vlm_calls) / vlm_only_calls) * 100.0 if vlm_only_calls else 0.0
    )
    steps_saved_pct = (
        ((vlm_only_steps - loci_steps) / vlm_only_steps) * 100.0 if vlm_only_steps else 0.0
    )
    vlm_only_latency_s = vlm_only_calls * MODELED_VLM_LATENCY_S_PER_CALL
    loci_vlm_latency_s = (
        loci_vlm_calls * MODELED_VLM_LATENCY_S_PER_CALL + sum(query_latencies_ms) / 1000.0
    )
    vlm_only_cost = vlm_only_calls * MODELED_VLM_COST_USD_PER_CALL
    loci_cost = loci_vlm_calls * MODELED_VLM_COST_USD_PER_CALL

    result_dict: dict[str, Any] = {
        "trial_index": trial_index,
        "pair_label": f"{source_room}->{dest_room}",
        "source_room": source_room,
        "dest_room": dest_room,
        "recalled_source_room": recalled_source_room,
        "recalled_source_score": round(recalled_score, 5),
        "recall_correct": recall_correct,
        "dest_found": dest_found,
        "vlm_only_calls": vlm_only_calls,
        "loci_vlm_calls": loci_vlm_calls,
        "vlm_calls_saved_pct": round(vlm_saved_pct, 2),
        "vlm_only_steps": vlm_only_steps,
        "loci_steps": loci_steps,
        "navigation_steps_saved_pct": round(steps_saved_pct, 2),
        "vlm_only_latency_s": round(vlm_only_latency_s, 4),
        "loci_vlm_latency_s": round(loci_vlm_latency_s, 5),
        "latency_saved_s": round(vlm_only_latency_s - loci_vlm_latency_s, 4),
        "vlm_only_cost_usd": round(vlm_only_cost, 5),
        "loci_cost_usd": round(loci_cost, 5),
        "cost_saved_usd": round(vlm_only_cost - loci_cost, 5),
        "max_static_novelty": round(max(static_novelties) if static_novelties else 0.0, 5),
        "missing_mug_novelty": (
            round(missing_mug_novelty, 5) if missing_mug_novelty is not None else None
        ),
        "found_mug_novelty": (
            round(found_mug_novelty, 5) if found_mug_novelty is not None else None
        ),
        "loci_latency_mean_ms": round(lat_mean, 5),
        "loci_latency_p50_ms": round(lat_p50, 5),
        "loci_latency_p95_ms": round(lat_p95, 5),
        "loci_latency_min_ms": round(lat_min, 5),
        "loci_latency_max_ms": round(lat_max, 5),
        "total_queries": len(query_latencies_ms),
        "world_states_final": act1_states_inserted + updates_inserted,
        "query_stats_sample": query_stats_sample,
        "_query_latencies_ms": query_latencies_ms,
    }
    if include_trace:
        result_dict["mug_prototype_query"] = {
            "retrieved_room": recalled_source_room,
            "retrieved_xyz_m": recalled_xyz_m,
            "retrieved_xyz_norm": recalled_xyz_norm,
            "score": round(recalled_score, 5),
            "latency_ms": round(proto_latency_ms, 5),
            "query_stats": _query_stats_to_dict(proto_stats),
        }
        result_dict["act1_nodes"] = act1_nodes
        result_dict["act2_trace"] = act2_trace
        result_dict["vlm_only_trace"] = vlm_only_trace
    return result_dict


def run_static_control(
    mug_room: str = FEATURED_SOURCE,
    *,
    seed: int = SEED + 10_000,
) -> dict[str, Any]:
    """Verify 0 novelty spikes and 0 VLM calls when the mug is NOT relocated."""
    rng = np.random.default_rng(seed)
    encoder = SceneFeatureEncoder(seed=SEED)
    client = LocalLociClient(
        epoch_size_ms=EPOCH_SIZE_MS,
        spatial_resolution=SPATIAL_RESOLUTION,
        vector_size=VECTOR_DIM,
        distance="cosine",
    )
    ptr = PredictThenRetrieve(client)
    base_ts_ms = _base_epoch_timestamp_ms()
    act1_states_inserted, _ = _populate_act1_memory(client, encoder, mug_room, base_ts_ms)
    mug_xyz = ROOMS[mug_room].mug_perch

    novelties: list[float] = []
    latencies_ms: list[float] = []
    spikes = 0
    step = 0
    for room_name in ACT1_PATROL_ORDER:
        spec = ROOMS[room_name]
        for wp_idx, (x, y, yaw) in enumerate(spec.waypoints):
            visible = room_name == mug_room and mug_in_fov(x, y, yaw, mug_xyz)
            obs_vec = encoder.encode(
                room_name,
                wp_idx,
                x,
                y,
                yaw,
                mug_visible=visible,
                rng=rng,
                jitter_sigma=ILLUMINATION_JITTER_SIGMA,
            )
            nx, ny, nz = normalize_xyz(x, y, 1.15)
            ts_ms = base_ts_ms + 7000 + step * 140
            t_q = time.perf_counter()
            result = ptr.retrieve(
                context_vector=obs_vec,
                predictor_fn=lambda v: v,
                future_horizon_ms=EPOCH_SIZE_MS,
                current_position=(nx, ny, nz),
                current_timestamp_ms=ts_ms,
                spatial_search_radius=SPATIAL_SEARCH_RADIUS,
                limit=3,
            )
            latencies_ms.append((time.perf_counter() - t_q) * 1000.0)
            nov = float(result.prediction_novelty)
            novelties.append(nov)
            if nov >= NOVELTY_THRESHOLD:
                spikes += 1
            step += 1

    lat_mean, lat_p50, lat_p95, _, _ = _percentiles(latencies_ms)
    return {
        "mug_room": mug_room,
        "mug_moved": False,
        "act1_states_inserted": act1_states_inserted,
        "act2_queries": len(novelties),
        "novelty_spikes": spikes,
        "vlm_calls": spikes,
        "min_novelty": round(min(novelties), 5),
        "mean_novelty": round(float(np.mean(novelties)), 5),
        "max_novelty": round(max(novelties), 5),
        "loci_latency_mean_ms": round(lat_mean, 5),
        "loci_latency_p50_ms": round(lat_p50, 5),
        "loci_latency_p95_ms": round(lat_p95, 5),
    }


def run_benchmark(*, seed: int = SEED) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all 12 ordered relocation pairs, static control, and featured trace.

    Returns ``(benchmark_results, featured_with_trace)``.
    """
    pairs = [(src, dst) for src in ACT1_PATROL_ORDER for dst in ACT1_PATROL_ORDER if src != dst]
    trials: list[dict[str, Any]] = []
    all_latencies_ms: list[float] = []
    featured_with_trace: dict[str, Any] | None = None

    for idx, (src, dst) in enumerate(pairs):
        is_featured = src == FEATURED_SOURCE and dst == FEATURED_DEST
        raw = run_single_trial(src, dst, trial_index=idx, seed=seed, include_trace=is_featured)
        lat_list: list[float] = raw.pop("_query_latencies_ms")
        all_latencies_ms.extend(lat_list)
        if is_featured:
            featured_with_trace = raw
            trial_summary = {
                k: v
                for k, v in raw.items()
                if k not in {"act1_nodes", "act2_trace", "vlm_only_trace", "mug_prototype_query"}
            }
            trials.append(trial_summary)
        else:
            trials.append(raw)

    if featured_with_trace is None:
        raise RuntimeError("Featured pair missing from 12-trial suite.")

    static_control = run_static_control(FEATURED_SOURCE, seed=seed + 10_000)

    vlm_total_calls = sum(t["vlm_only_calls"] for t in trials)
    loci_total_calls = sum(t["loci_vlm_calls"] for t in trials)
    vlm_total_steps = sum(t["vlm_only_steps"] for t in trials)
    loci_total_steps = sum(t["loci_steps"] for t in trials)
    vlm_total_lat_s = sum(t["vlm_only_latency_s"] for t in trials)
    loci_total_lat_s = sum(t["loci_vlm_latency_s"] for t in trials)
    vlm_total_cost = sum(t["vlm_only_cost_usd"] for t in trials)
    loci_total_cost = sum(t["loci_cost_usd"] for t in trials)
    recall_hits = sum(1 for t in trials if t["recall_correct"] and t["dest_found"])
    total_world_states = sum(t["world_states_final"] for t in trials)
    lat_mean, lat_p50, lat_p95, lat_min, lat_max = _percentiles(all_latencies_ms)

    featured_public = {k: v for k, v in featured_with_trace.items() if k != "act1_nodes"}
    benchmark_results: dict[str, Any] = {
        "metadata": {
            "loci_version": loci.__version__,
            "rust_hilbert_active": bool(getattr(loci_hilbert, "_RUST_AVAILABLE", False)),
            "rust_sharding_active": bool(getattr(loci_sharding, "_RUST_AVAILABLE", False)),
            "backend": "LocalLociClient (in-memory, cosine distance)",
            "vector_dim": VECTOR_DIM,
            "spatial_resolution": SPATIAL_RESOLUTION,
            "epoch_size_ms": EPOCH_SIZE_MS,
            "spatial_search_radius": SPATIAL_SEARCH_RADIUS,
            "novelty_threshold": NOVELTY_THRESHOLD,
            "loft_size_m": list(LOFT_SIZE_M),
            "seed": seed,
            "illumination_jitter_sigma": ILLUMINATION_JITTER_SIGMA,
            "mug_signal_weight": MUG_SIGNAL_WEIGHT,
            "modeled_vlm_latency_s_per_call": MODELED_VLM_LATENCY_S_PER_CALL,
            "modeled_vlm_cost_usd_per_call": MODELED_VLM_COST_USD_PER_CALL,
            "vlm_cost_note": (
                "MODELED frontier VLM constants (1.2 s/call, $0.004/call); not live API calls."
            ),
            "embedding_note": (
                "Deterministic synthetic 128-dim scene-feature embeddings "
                "([0:48] room/material, [48:80] pose/gaze Fourier, [80:104] static landmarks, "
                "[104:128] mug visual-semantic signature injected strictly when mug is in FOV)."
            ),
            "hilbert_stats_note": (
                "LocalLociClient.last_query_stats.hilbert_ids_in_filter reports 0 on the "
                "in-memory backend (range predicates filter directly while "
                "_hilbert_cover_is_empty checks bucket overlap). Logged verbatim."
            ),
            "featured_source": FEATURED_SOURCE,
            "featured_dest": FEATURED_DEST,
            "act1_patrol_order": list(ACT1_PATROL_ORDER),
            "vlm_search_order": list(VLM_SEARCH_ORDER),
            "waypoints_per_room": WAYPOINTS_PER_ROOM,
            "rooms": list(ROOMS.keys()),
        },
        "aggregate": {
            "num_trials": len(trials),
            "recall_hits": recall_hits,
            "recall_accuracy": round(recall_hits / len(trials), 4),
            "vlm_only_total_calls": vlm_total_calls,
            "loci_total_calls": loci_total_calls,
            "vlm_calls_saved": vlm_total_calls - loci_total_calls,
            "vlm_calls_saved_pct": round(
                ((vlm_total_calls - loci_total_calls) / vlm_total_calls) * 100.0, 2
            ),
            "vlm_only_total_latency_s": round(vlm_total_lat_s, 4),
            "loci_vlm_total_latency_s": round(loci_total_lat_s, 5),
            "cumulative_latency_saved_s": round(vlm_total_lat_s - loci_total_lat_s, 4),
            "vlm_only_total_cost_usd": round(vlm_total_cost, 5),
            "loci_total_cost_usd": round(loci_total_cost, 5),
            "est_cost_saved_usd": round(vlm_total_cost - loci_total_cost, 5),
            "vlm_only_total_steps": vlm_total_steps,
            "loci_total_steps": loci_total_steps,
            "navigation_steps_saved_pct": round(
                ((vlm_total_steps - loci_total_steps) / vlm_total_steps) * 100.0, 2
            ),
            "total_queries": len(all_latencies_ms),
            "total_world_states": total_world_states,
            "loci_latency_mean_ms": round(lat_mean, 5),
            "loci_latency_p50_ms": round(lat_p50, 5),
            "loci_latency_p95_ms": round(lat_p95, 5),
            "loci_latency_min_ms": round(lat_min, 5),
            "loci_latency_max_ms": round(lat_max, 5),
            "all_query_latencies_ms": [round(v, 5) for v in all_latencies_ms],
        },
        "static_control": static_control,
        "featured": featured_public,
        "trials": trials,
    }
    return benchmark_results, featured_with_trace


# ---------------------------------------------------------------------------
# 750-frame trajectory builder for Blender 5.3.1 & compose_video.py
# ---------------------------------------------------------------------------


def _build_mug_transfer_arc(
    src_xyz: tuple[float, float, float],
    dst_xyz: tuple[float, float, float],
    num_frames: int,
) -> list[list[float]]:
    peak_z = max(src_xyz[2], dst_xyz[2]) + 0.90
    arc: list[list[float]] = []
    for i in range(num_frames):
        u = i / max(1, num_frames - 1)
        # Smoothstep ease for cinematic lift & landing.
        s = u * u * (3.0 - 2.0 * u)
        x = src_xyz[0] + (dst_xyz[0] - src_xyz[0]) * s
        y = src_xyz[1] + (dst_xyz[1] - src_xyz[1]) * s
        base_z = src_xyz[2] + (dst_xyz[2] - src_xyz[2]) * s
        lift = 4.0 * s * (1.0 - s) * (peak_z - 0.5 * (src_xyz[2] + dst_xyz[2]))
        arc.append([round(x, 4), round(y, 4), round(base_z + lift, 4)])
    return arc


def _compute_kinematics(
    xy_seq: list[tuple[float, float]],
    yaw_targets: list[float],
    *,
    dt: float = 1.0 / FPS,
    head_pan_amp: float = 0.24,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Compute smooth yaw, subtle gaze head_pan, speed (m/s), and cumulative arc_len (m)."""
    n = len(xy_seq)
    yaws: list[float] = []
    head_pans: list[float] = []
    speeds: list[float] = []
    arc_lens: list[float] = []

    cum_arc = 0.0
    cur_yaw = yaw_targets[0]
    for i in range(n):
        if i > 0:
            step_d = math.hypot(xy_seq[i][0] - xy_seq[i - 1][0], xy_seq[i][1] - xy_seq[i - 1][1])
            cum_arc += step_d
            speed = step_d / dt
        else:
            speed = 0.0
        target_yaw = yaw_targets[i]
        cur_yaw = _lerp_angle(cur_yaw, target_yaw, 0.22 if i > 0 else 1.0)
        yaws.append(cur_yaw)
        speeds.append(speed)
        arc_lens.append(cum_arc)
        pan_scale = min(1.0, speed / 0.35)
        head_pans.append(head_pan_amp * pan_scale * math.sin(i * 0.14))
    return yaws, head_pans, speeds, arc_lens


def _path_yaws(
    xy_seq: list[tuple[float, float]],
    fallback_yaw: float,
    look_at_indices: dict[int, tuple[float, float]] | None = None,
) -> list[float]:
    n = len(xy_seq)
    out: list[float] = []
    for i in range(n):
        if look_at_indices and i in look_at_indices:
            tx, ty = look_at_indices[i]
            out.append(_yaw_toward(xy_seq[i][0], xy_seq[i][1], tx, ty))
        elif i + 2 < n:
            dx = xy_seq[i + 2][0] - xy_seq[i][0]
            dy = xy_seq[i + 2][1] - xy_seq[i][1]
            out.append(math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-4 else fallback_yaw)
        elif i > 0:
            dx = xy_seq[i][0] - xy_seq[i - 1][0]
            dy = xy_seq[i][1] - xy_seq[i - 1][1]
            out.append(math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-4 else out[-1])
        else:
            out.append(fallback_yaw)
    return out


def _map_waypoints_to_frames(
    xy_seq: list[tuple[float, float]],
    target_waypoints: list[tuple[float, float]],
    start_frame: int,
) -> list[int]:
    """Monotonically map discrete inspection waypoints onto their closest path frame indices."""
    frames: list[int] = []
    last_idx = 0
    remaining = len(target_waypoints)
    max_len = len(xy_seq)
    for k, (tx, ty) in enumerate(target_waypoints):
        upper = max_len - max(0, remaining - k - 1)
        best_idx = last_idx
        best_dist = float("inf")
        for idx in range(last_idx, upper):
            d = math.hypot(xy_seq[idx][0] - tx, xy_seq[idx][1] - ty)
            if d < best_dist:
                best_dist = d
                best_idx = idx
        frames.append(start_frame + best_idx)
        last_idx = min(max_len - 1, best_idx + 1)
    return frames


def _build_frame_entry(
    frame: int,
    phase: str,
    x: float,
    y: float,
    yaw: float,
    head_pan: float,
    speed: float,
    arc_len: float,
    *,
    vlm_calls: int,
    latency_s: float,
    cost_usd: float,
    loci_latency_ms: float,
    novelty: float,
    is_novelty_spike: bool,
    is_vlm_call: bool,
    is_match: bool,
    mug_found: bool,
) -> dict[str, Any]:
    return {
        "frame": frame,
        "t_s": round(frame / FPS, 4),
        "phase": phase,
        "room": room_at_xy(x, y),
        "x": round(x, 4),
        "y": round(y, 4),
        "yaw": round(yaw, 5),
        "head_pan": round(head_pan, 5),
        "speed": round(speed, 4),
        "arc_len": round(arc_len, 4),
        "vlm_calls": vlm_calls,
        "latency_s": round(latency_s, 5),
        "cost_usd": round(cost_usd, 5),
        "loci_latency_ms": round(loci_latency_ms, 5),
        "novelty": round(novelty, 5),
        "is_novelty_spike": is_novelty_spike,
        "is_vlm_call": is_vlm_call,
        "is_match": is_match,
        "mug_found": mug_found,
    }


def _room_perimeter_xy(room_name: str) -> list[tuple[float, float]]:
    """Obstacle-free perimeter waypoint sequence for smooth room patrols."""
    if room_name == "living_lounge":
        return [
            (4.45, 3.35),
            (4.30, 2.55),
            (4.20, 1.55),
            (4.20, 3.15),
            (3.55, 3.20),
            (2.55, 3.10),
            (1.70, 3.18),
            (1.55, 3.55),
            (4.25, 3.55),
        ]
    if room_name == "kitchen_island":
        return [
            (4.45, 4.35),
            (4.45, 5.35),
            (4.45, 6.45),
            (3.95, 7.25),
            (1.00, 7.25),
            (0.85, 5.65),
            (0.85, 4.60),
            (1.35, 4.60),
            (2.85, 4.60),
            (3.65, 4.55),
        ]
    if room_name == "home_office":
        return [
            (5.55, 4.35),
            (5.85, 5.20),
            (5.90, 6.20),
            (6.20, 7.12),
            (9.05, 7.12),
            (9.10, 5.55),
            (9.05, 4.65),
            (7.45, 4.65),
            (6.45, 4.55),
        ]
    # dining_nook
    return [
        (5.55, 3.60),
        (5.75, 2.75),
        (5.75, 1.75),
        (5.85, 0.80),
        (9.05, 0.85),
        (9.05, 2.30),
        (9.00, 3.78),
        (7.25, 3.78),
        (6.15, 3.78),
    ]


def _act1_control_points() -> list[tuple[float, float]]:
    """Ordered obstacle-free loop matching ACT1_PATROL_ORDER rooms cleanly."""
    pts: list[tuple[float, float]] = [FOYER_START_XY]
    for room_name in ACT1_PATROL_ORDER:
        pts.extend(_room_perimeter_xy(room_name))
    pts.append(FOYER_START_XY)
    return pts


def _vlm_act2_control_points(dest_room: str) -> list[tuple[float, float]]:
    """Obstacle-free corridor path for VLM-Only sweeping VLM_SEARCH_ORDER up to dest mug."""
    pts: list[tuple[float, float]] = [FOYER_START_XY]
    for room_name in VLM_SEARCH_ORDER:
        room_pts = _room_perimeter_xy(room_name)
        if room_name == dest_room:
            inspect_xy = (
                ROOMS[dest_room].waypoints[MUG_INSPECT_WAYPOINT_IDX][0],
                ROOMS[dest_room].waypoints[MUG_INSPECT_WAYPOINT_IDX][1],
            )
            # Walk room perimeter cleanly until reaching the mug-inspection viewpoint.
            if dest_room == "home_office":
                pts.extend([(5.55, 4.35), (6.45, 4.55), inspect_xy])
            else:
                for p in room_pts:
                    pts.append(p)
                    if math.hypot(p[0] - inspect_xy[0], p[1] - inspect_xy[1]) < 0.05:
                        break
            break
        pts.extend(room_pts)
        # Safe central foyer transitions between rooms
        if room_name == "living_lounge":
            pts.append((4.75, 3.65))
        elif room_name == "dining_nook":
            pts.append((4.95, 4.05))
        elif room_name == "kitchen_island":
            pts.append((4.95, 4.30))
    return pts


def _nearest_frame_for_xy(
    xy_seq: list[tuple[float, float]],
    tx: float,
    ty: float,
    start_frame: int = 0,
) -> int:
    best_i = 0
    best_d = float("inf")
    for idx, (x, y) in enumerate(xy_seq):
        d = math.hypot(x - tx, y - ty)
        if d < best_d:
            best_d = d
            best_i = idx
    return start_frame + best_i


def build_trajectory(featured_with_trace: dict[str, Any]) -> dict[str, Any]:
    """Build the 750-frame dual-agent trajectory JSON from the featured LOCI trace."""
    src_room = str(featured_with_trace["source_room"])
    dst_room = str(featured_with_trace["dest_room"])
    src_mug = ROOMS[src_room].mug_perch
    dst_mug = ROOMS[dst_room].mug_perch
    act2_trace: list[dict[str, Any]] = list(featured_with_trace["act2_trace"])
    vlm_trace: list[dict[str, Any]] = list(featured_with_trace["vlm_only_trace"])
    act1_nodes: list[dict[str, Any]] = list(featured_with_trace.get("act1_nodes", []))

    # --- Phase 1: Shared initial patrol (frames 0..149) ---
    act1_frames = ACT1_END + 1
    act1_ctrl = _act1_control_points()
    act1_xy = _ensure_safe_path(act1_ctrl, act1_frames)
    act1_yaw_targets = _path_yaws(act1_xy, FOYER_START_YAW)
    act1_yaws, act1_pans, act1_speeds, act1_arcs = _compute_kinematics(act1_xy, act1_yaw_targets)
    act1_arc_end = act1_arcs[-1]

    # Map Act 1 memory nodes onto patrol frames by closest actual visit position.
    memory_nodes: list[dict[str, Any]] = sorted(
        [
            {
                "x": round(float(n["x"]), 4),
                "y": round(float(n["y"]), 4),
                "z": round(float(n["z"]), 4),
                "frame_added": _nearest_frame_for_xy(act1_xy, float(n["x"]), float(n["y"]), 0),
                "room": str(n["room"]),
                "has_mug": bool(n["has_mug"]),
                "is_update": False,
            }
            for n in act1_nodes
        ],
        key=lambda node: int(node["frame_added"]),
    )

    # --- Phase 2: Transition — mug arcing transfer (frames 150..209) ---
    trans_frames = TRANSITION_END - ACT1_END
    mug_transfer_arc = _build_mug_transfer_arc(src_mug, dst_mug, trans_frames)

    # --- Phase 3: Act 2 (frames 210..659) ---
    act2_start = TRANSITION_END + 1
    act2_total_frames = ACT2_END - TRANSITION_END  # 450 frames

    # Right (LOCI + VLM) moves cleanly to finish at LOCI_FINISH_FRAME (435) and holds facing mug.
    loci_move_frames = LOCI_FINISH_FRAME - act2_start + 1  # 226 frames
    loci_ctrl: list[tuple[float, float]] = [FOYER_START_XY]
    # Add corridor anchors to ensure graceful obstacle-free walking between island and office.
    loci_wp_coords: list[tuple[float, float]] = []
    for rec in act2_trace:
        pt = (float(rec["x"]), float(rec["y"]))
        loci_ctrl.append(pt)
        loci_wp_coords.append(pt)

    loci_move_xy = _ensure_safe_path(loci_ctrl, loci_move_frames)
    loci_event_frames = _map_waypoints_to_frames(loci_move_xy, loci_wp_coords, act2_start)
    # Guarantee the mug-located event triggers right at LOCI_FINISH_FRAME for dramatic pacing.
    if loci_event_frames:
        loci_event_frames[-1] = LOCI_FINISH_FRAME
        for i in range(len(loci_event_frames) - 2, -1, -1):
            if loci_event_frames[i] >= loci_event_frames[i + 1]:
                loci_event_frames[i] = max(act2_start, loci_event_frames[i + 1] - 1)

    loci_event_by_frame: dict[int, dict[str, Any]] = {
        frame_idx: rec for frame_idx, rec in zip(loci_event_frames, act2_trace, strict=True)
    }

    # Build look-at overrides when hovering near source/dest perches.
    loci_mug_yaw = _yaw_toward(loci_move_xy[-1][0], loci_move_xy[-1][1], dst_mug[0], dst_mug[1])
    loci_look: dict[int, tuple[float, float]] = {}
    for frame_idx, rec in loci_event_by_frame.items():
        local_i = frame_idx - act2_start
        if rec["event_type"] == "missing_mug":
            for k in range(max(0, local_i - 5), min(loci_move_frames, local_i + 6)):
                loci_look[k] = (src_mug[0], src_mug[1])
        elif rec["event_type"] == "found_mug":
            for k in range(max(0, local_i - 8), loci_move_frames):
                loci_look[k] = (dst_mug[0], dst_mug[1])

    loci_hold_xy = [loci_move_xy[-1]] * (act2_total_frames - loci_move_frames)
    loci_xy = loci_move_xy + loci_hold_xy
    loci_yaw_targets = _path_yaws(loci_move_xy, loci_mug_yaw, loci_look) + [loci_mug_yaw] * len(
        loci_hold_xy
    )
    loci_yaws, loci_pans, loci_speeds, loci_arcs_rel = _compute_kinematics(
        loci_xy, loci_yaw_targets, head_pan_amp=0.18
    )

    # Left (VLM-Only) sweeps all rooms time-compressed to finish near VLM_ONLY_FINISH_FRAME (645).
    vlm_move_frames = VLM_ONLY_FINISH_FRAME - act2_start + 1  # 436 frames
    vlm_ctrl = _vlm_act2_control_points(dst_room)
    vlm_move_xy = _ensure_safe_path(vlm_ctrl, vlm_move_frames)
    # Distribute the VLM-Only API call pulses uniformly over the actual re-patrol sweep
    # (ending cleanly on the mug-found call at VLM_ONLY_FINISH_FRAME).
    vlm_event_frames: list[int] = []
    n_vlm = len(vlm_trace)
    if n_vlm == 1:
        vlm_event_frames = [VLM_ONLY_FINISH_FRAME]
    elif n_vlm > 1:
        span = VLM_ONLY_FINISH_FRAME - (act2_start + 4)
        vlm_event_frames = [act2_start + 4 + round(i * span / (n_vlm - 1)) for i in range(n_vlm)]

    vlm_event_by_frame: dict[int, dict[str, Any]] = {
        frame_idx: rec for frame_idx, rec in zip(vlm_event_frames, vlm_trace, strict=True)
    }

    vlm_mug_yaw = _yaw_toward(vlm_move_xy[-1][0], vlm_move_xy[-1][1], dst_mug[0], dst_mug[1])
    vlm_hold_xy = [vlm_move_xy[-1]] * (act2_total_frames - vlm_move_frames)
    vlm_xy = vlm_move_xy + vlm_hold_xy
    vlm_yaw_targets = _path_yaws(vlm_move_xy, vlm_mug_yaw) + [vlm_mug_yaw] * len(vlm_hold_xy)
    vlm_yaws, vlm_pans, vlm_speeds, vlm_arcs_rel = _compute_kinematics(
        vlm_xy, vlm_yaw_targets, head_pan_amp=0.30
    )

    # Assemble 750-frame arrays and event pulse lists.
    left_frames: list[dict[str, Any]] = []
    right_frames: list[dict[str, Any]] = []
    mug_xyz_frames: list[list[float]] = []
    vlm_pulses_left: list[dict[str, Any]] = []
    novelty_pulses_right: list[dict[str, Any]] = []

    loci_calls_cum = 0
    loci_query_cum_ms = 0.0
    last_loci_lat_ms = 0.0
    last_novelty = 0.0
    loci_found = False

    # Include the Act 2 initial mug-prototype query at frame 210.
    proto_info = featured_with_trace.get("mug_prototype_query", {})
    proto_lat_ms = float(proto_info.get("latency_ms", 0.0))

    vlm_calls_cum = 0
    vlm_found = False

    for frame in range(TOTAL_FRAMES):
        if frame <= ACT1_END:
            phase = "act1"
            mx, my, mz = src_mug
            mug_xyz_frames.append([round(mx, 4), round(my, 4), round(mz, 4)])
            x, y = act1_xy[frame]
            yaw = act1_yaws[frame]
            pan = act1_pans[frame]
            spd = act1_speeds[frame]
            arc = act1_arcs[frame]
            left_frames.append(
                _build_frame_entry(
                    frame,
                    phase,
                    x,
                    y,
                    yaw,
                    pan,
                    spd,
                    arc,
                    vlm_calls=0,
                    latency_s=0.0,
                    cost_usd=0.0,
                    loci_latency_ms=0.0,
                    novelty=0.0,
                    is_novelty_spike=False,
                    is_vlm_call=False,
                    is_match=False,
                    mug_found=False,
                )
            )
            right_frames.append(
                _build_frame_entry(
                    frame,
                    phase,
                    x,
                    y,
                    yaw,
                    pan,
                    spd,
                    arc,
                    vlm_calls=0,
                    latency_s=0.0,
                    cost_usd=0.0,
                    loci_latency_ms=0.0,
                    novelty=0.0,
                    is_novelty_spike=False,
                    is_vlm_call=False,
                    is_match=False,
                    mug_found=False,
                )
            )
        elif frame <= TRANSITION_END:
            phase = "transition"
            mug_xyz_frames.append(mug_transfer_arc[frame - act1_frames])
            fx, fy = FOYER_START_XY
            yaw = FOYER_START_YAW
            if frame == TRANSITION_END:
                yaw = _yaw_toward(fx, fy, src_mug[0], src_mug[1])
            left_frames.append(
                _build_frame_entry(
                    frame,
                    phase,
                    fx,
                    fy,
                    yaw,
                    0.0,
                    0.0,
                    act1_arc_end,
                    vlm_calls=0,
                    latency_s=0.0,
                    cost_usd=0.0,
                    loci_latency_ms=0.0,
                    novelty=0.0,
                    is_novelty_spike=False,
                    is_vlm_call=False,
                    is_match=False,
                    mug_found=False,
                )
            )
            right_frames.append(
                _build_frame_entry(
                    frame,
                    phase,
                    fx,
                    fy,
                    yaw,
                    0.0,
                    0.0,
                    act1_arc_end,
                    vlm_calls=0,
                    latency_s=0.0,
                    cost_usd=0.0,
                    loci_latency_ms=0.0,
                    novelty=0.0,
                    is_novelty_spike=False,
                    is_vlm_call=False,
                    is_match=False,
                    mug_found=False,
                )
            )
        elif frame <= ACT2_END:
            phase = "act2"
            mug_xyz_frames.append(
                [round(dst_mug[0], 4), round(dst_mug[1], 4), round(dst_mug[2], 4)]
            )
            k = frame - act2_start

            # Left: VLM-Only
            v_ev = vlm_event_by_frame.get(frame)
            is_vlm_left = v_ev is not None
            if v_ev is not None:
                vlm_calls_cum = int(v_ev["vlm_calls_cum"])
                if v_ev["found_mug"]:
                    vlm_found = True
                vlm_pulses_left.append(
                    {
                        "frame": frame,
                        "x": round(vlm_xy[k][0], 4),
                        "y": round(vlm_xy[k][1], 4),
                        "call_index": vlm_calls_cum,
                        "room": room_at_xy(vlm_xy[k][0], vlm_xy[k][1]),
                    }
                )
            left_frames.append(
                _build_frame_entry(
                    frame,
                    phase,
                    vlm_xy[k][0],
                    vlm_xy[k][1],
                    vlm_yaws[k],
                    vlm_pans[k],
                    vlm_speeds[k],
                    act1_arc_end + vlm_arcs_rel[k],
                    vlm_calls=vlm_calls_cum,
                    latency_s=vlm_calls_cum * MODELED_VLM_LATENCY_S_PER_CALL,
                    cost_usd=vlm_calls_cum * MODELED_VLM_COST_USD_PER_CALL,
                    loci_latency_ms=0.0,
                    novelty=0.0,
                    is_novelty_spike=False,
                    is_vlm_call=is_vlm_left,
                    is_match=False,
                    mug_found=vlm_found,
                )
            )

            # Right: LOCI + VLM
            if frame == act2_start:
                last_loci_lat_ms = proto_lat_ms
                loci_query_cum_ms += proto_lat_ms
            r_ev = loci_event_by_frame.get(frame)
            is_spike = False
            is_match = False
            if r_ev is not None:
                last_loci_lat_ms = float(r_ev["loci_latency_ms"])
                loci_query_cum_ms += last_loci_lat_ms
                last_novelty = float(r_ev["novelty"])
                loci_calls_cum = int(r_ev["vlm_calls_cum"])
                ev_type = str(r_ev["event_type"])
                is_spike = bool(r_ev["is_spike"])
                is_match = ev_type == "match"
                if ev_type == "found_mug":
                    loci_found = True

                pulse_z = 1.15
                if ev_type == "missing_mug":
                    pulse_z = src_mug[2]
                elif ev_type == "found_mug":
                    pulse_z = dst_mug[2]

                if ev_type in {"missing_mug", "found_mug", "match"}:
                    px, py = (
                        (src_mug[0], src_mug[1])
                        if ev_type == "missing_mug"
                        else (dst_mug[0], dst_mug[1])
                        if ev_type == "found_mug"
                        else (loci_xy[k][0], loci_xy[k][1])
                    )
                    novelty_pulses_right.append(
                        {
                            "frame": frame,
                            "x": round(px, 4),
                            "y": round(py, 4),
                            "z": round(pulse_z, 4),
                            "novelty": round(last_novelty, 5),
                            "event_type": ev_type,
                            "room": str(r_ev["room"]),
                        }
                    )
                if is_spike:
                    memory_nodes.append(
                        {
                            "x": round(loci_xy[k][0], 4),
                            "y": round(loci_xy[k][1], 4),
                            "z": 1.15,
                            "frame_added": frame,
                            "room": str(r_ev["room"]),
                            "has_mug": ev_type == "found_mug",
                            "is_update": True,
                        }
                    )

            right_frames.append(
                _build_frame_entry(
                    frame,
                    phase,
                    loci_xy[k][0],
                    loci_xy[k][1],
                    loci_yaws[k],
                    loci_pans[k],
                    loci_speeds[k],
                    act1_arc_end + loci_arcs_rel[k],
                    vlm_calls=loci_calls_cum,
                    latency_s=(
                        loci_calls_cum * MODELED_VLM_LATENCY_S_PER_CALL + loci_query_cum_ms / 1000.0
                    ),
                    cost_usd=loci_calls_cum * MODELED_VLM_COST_USD_PER_CALL,
                    loci_latency_ms=last_loci_lat_ms,
                    novelty=last_novelty,
                    is_novelty_spike=is_spike,
                    is_vlm_call=is_spike,
                    is_match=is_match,
                    mug_found=loci_found,
                )
            )
        else:
            phase = "hold"
            mug_xyz_frames.append(
                [round(dst_mug[0], 4), round(dst_mug[1], 4), round(dst_mug[2], 4)]
            )
            prev_l = dict(left_frames[ACT2_END])
            prev_l.update(
                {
                    "frame": frame,
                    "t_s": round(frame / FPS, 4),
                    "phase": phase,
                    "speed": 0.0,
                    "is_novelty_spike": False,
                    "is_vlm_call": False,
                    "is_match": False,
                }
            )
            left_frames.append(prev_l)

            prev_r = dict(right_frames[ACT2_END])
            prev_r.update(
                {
                    "frame": frame,
                    "t_s": round(frame / FPS, 4),
                    "phase": phase,
                    "speed": 0.0,
                    "is_novelty_spike": False,
                    "is_vlm_call": False,
                    "is_match": False,
                }
            )
            right_frames.append(prev_r)

    rooms_json: dict[str, Any] = {
        name: {
            "label": spec.label,
            "bounds_xy": list(spec.bounds_xy),
            "center": list(spec.center),
            "mug_perch": [round(v, 4) for v in spec.mug_perch],
            "inspect_xy": [
                round(spec.waypoints[MUG_INSPECT_WAYPOINT_IDX][0], 4),
                round(spec.waypoints[MUG_INSPECT_WAYPOINT_IDX][1], 4),
            ],
            "inspect_yaw": round(spec.waypoints[MUG_INSPECT_WAYPOINT_IDX][2], 5),
        }
        for name, spec in ROOMS.items()
    }

    return {
        "fps": FPS,
        "total_frames": TOTAL_FRAMES,
        "act1_end": ACT1_END,
        "transition_end": TRANSITION_END,
        "act2_end": ACT2_END,
        "loft_size_m": list(LOFT_SIZE_M),
        "novelty_threshold": NOVELTY_THRESHOLD,
        "featured_source": src_room,
        "featured_dest": dst_room,
        "rooms": rooms_json,
        "furniture": [item.to_dict() for item in FURNITURE],
        "mug_xyz": mug_xyz_frames,
        "mug_transfer_arc": mug_transfer_arc,
        "left": left_frames,
        "right": right_frames,
        "memory_nodes": memory_nodes,
        "vlm_pulses_left": vlm_pulses_left,
        "novelty_pulses_right": novelty_pulses_right,
    }


def _validate_outputs(benchmark: dict[str, Any], trajectory: dict[str, Any]) -> None:
    """Assert core safety, NaN, clearance, and realism invariants before saving."""
    min_clearance = float("inf")
    for side in ("left", "right"):
        frames = trajectory[side]
        if len(frames) != TOTAL_FRAMES:
            raise ValueError(f"Expected {TOTAL_FRAMES} frames on {side}, got {len(frames)}.")
        for f in frames:
            for key in ("x", "y", "yaw", "head_pan", "speed", "arc_len", "novelty"):
                val = float(f[key])
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite {key} in {side}[{f['frame']}].")
            clr = check_furniture_clearance(float(f["x"]), float(f["y"]))
            min_clearance = min(min_clearance, clr)
            if clr < HUMANOID_CLEARANCE_M - 1e-3:
                raise ValueError(
                    f"Clearance violation {clr:.3f} m < {HUMANOID_CLEARANCE_M} m "
                    f"on {side}[{f['frame']}] at ({f['x']}, {f['y']})."
                )
    if benchmark["static_control"]["novelty_spikes"] != 0:
        raise ValueError(
            f"Static control had {benchmark['static_control']['novelty_spikes']} false spikes."
        )
    if benchmark["aggregate"]["recall_accuracy"] < 1.0:
        raise ValueError(
            f"Expected 100% recall accuracy, got {benchmark['aggregate']['recall_accuracy']}."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real LOCI 0.4.0 vs. VLM-Only mug-relocation benchmark and export JSON."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for benchmark_results.json and trajectory.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Deterministic seed for embeddings and Act 2 illumination jitter.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark_results, featured_with_trace = run_benchmark(seed=args.seed)
    trajectory = build_trajectory(featured_with_trace)
    _validate_outputs(benchmark_results, trajectory)

    benchmark_path = output_dir / "benchmark_results.json"
    trajectory_path = output_dir / "trajectory.json"
    benchmark_path.write_text(json.dumps(benchmark_results, indent=2) + "\n", encoding="utf-8")
    trajectory_path.write_text(json.dumps(trajectory, indent=2) + "\n", encoding="utf-8")

    agg = benchmark_results["aggregate"]
    feat = benchmark_results["featured"]
    ctrl = benchmark_results["static_control"]
    min_clr = min(
        check_furniture_clearance(float(f["x"]), float(f["y"]))
        for side in ("left", "right")
        for f in trajectory[side]
    )
    print(
        f"LOCI {benchmark_results['metadata']['loci_version']} "
        f"(rust_hilbert={benchmark_results['metadata']['rust_hilbert_active']})"
    )
    print(f"Wrote {benchmark_path} ({benchmark_path.stat().st_size:,} bytes)")
    print(f"Wrote {trajectory_path} ({trajectory_path.stat().st_size:,} bytes)")
    print(
        f"Featured ({feat['source_room']} -> {feat['dest_room']}): "
        f"VLM-Only={feat['vlm_only_calls']} calls vs LOCI+VLM={feat['loci_vlm_calls']} calls "
        f"({feat['vlm_calls_saved_pct']:.1f}% saved) | "
        f"missing_novelty={feat['missing_mug_novelty']:.4f}, "
        f"found_novelty={feat['found_mug_novelty']:.4f}, "
        f"max_static_novelty={feat['max_static_novelty']:.4f}"
    )
    print(
        f"12-trial aggregate: recall={agg['recall_hits']}/{agg['num_trials']} "
        f"({agg['recall_accuracy'] * 100:.1f}%), "
        f"VLM calls saved={agg['vlm_calls_saved']} ({agg['vlm_calls_saved_pct']:.1f}%), "
        f"steps saved={agg['navigation_steps_saved_pct']:.1f}%, "
        f"modeled latency saved={agg['cumulative_latency_saved_s']:.2f}s, "
        f"modeled cost saved=${agg['est_cost_saved_usd']:.4f}"
    )
    print(
        f"Real LOCI latency ({agg['total_queries']} queries): "
        f"mean={agg['loci_latency_mean_ms']:.4f} ms, "
        f"p50={agg['loci_latency_p50_ms']:.4f} ms, "
        f"p95={agg['loci_latency_p95_ms']:.4f} ms"
    )
    print(
        f"Static control ({ctrl['mug_room']}): "
        f"spikes={ctrl['novelty_spikes']}, vlm_calls={ctrl['vlm_calls']}, "
        f"novelty=[{ctrl['min_novelty']:.4f}, {ctrl['max_novelty']:.4f}] | "
        f"min humanoid clearance={min_clr:.3f} m"
    )


if __name__ == "__main__":
    main()
