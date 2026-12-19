"""AI2-THOR FloorPlan1 multi-pass patrol capture, mutations, and grid navigation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from ai2thor.controller import Controller
from PIL import Image

from examples.ai2thor_benchmark.contracts import (
    BASE_TS_MS,
    DEFAULT_SCENE,
    STEP_INTERVAL_MS,
    CapturedFrame,
    ObjectMutation,
    SceneCapture,
    TopDownTransform,
    Waypoint,
)

DEFAULT_GRID_STEP: float = 0.25
MIN_BBOX_AREA_PX: int = 120
TOPDOWN_ORTHO_SIZE: float = 2.85
TOPDOWN_CENTER_X: float = -0.013
TOPDOWN_CENTER_Z: float = -0.185

# Verified FloorPlan1 objectIds (confirmed against AI2-THOR 5.0.0).
OBJ_MUG = "Mug|-01.76|+00.90|-00.62"
OBJ_APPLE = "Apple|-00.47|+01.15|+00.48"
OBJ_BOWL = "Bowl|+00.27|+01.10|-00.75"
OBJ_BREAD = "Bread|-00.52|+01.17|-00.03"
OBJ_POT = "Pot|-01.22|+00.90|-02.36"
OBJ_BOOK = "Book|+00.15|+01.10|+00.62"
OBJ_KETTLE = "Kettle|+01.04|+00.90|-02.60"

FLOORPLAN1_RECALL_TARGETS: tuple[str, ...] = (
    OBJ_MUG,
    OBJ_APPLE,
    OBJ_BOOK,
    OBJ_BOWL,
    OBJ_KETTLE,
    OBJ_POT,
)

FLOORPLAN1_OBJECT_LABELS: dict[str, str] = {
    OBJ_MUG: "Mug",
    OBJ_APPLE: "Apple",
    OBJ_BOWL: "Bowl",
    OBJ_BREAD: "Bread",
    OBJ_POT: "Pot",
    OBJ_BOOK: "Book",
    OBJ_KETTLE: "Kettle",
}


@dataclass(frozen=True)
class WaypointSpec:
    """Declarative patrol stop snapped to the nearest reachable position."""

    name: str
    approx_x: float
    approx_z: float
    look_x: float
    look_z: float
    horizon: float


@dataclass(frozen=True)
class MutationSpec:
    """Declarative scene mutation applied before pass_index (2 or 3)."""

    pass_index: int
    object_id: str
    label: str
    action: str  # "move" | "remove" | "restore"
    target_pos: tuple[float, float, float] | None
    target_rot: tuple[float, float, float] | None
    event_label: str
    description: str


@dataclass(frozen=True)
class GridGraph:
    """4-connected reachable floor grid graph built from AI2-THOR positions."""

    grid_step: float
    origin_x: float
    origin_z: float
    coord_to_xz: dict[tuple[int, int], tuple[float, float]]
    adjacency: dict[tuple[int, int], tuple[tuple[int, int], ...]]


# 30-stop perimeter loop around the central island and outer walls of FloorPlan1.
# Mixes close countertop hero views with corridor/wall views so Pass 2/3 stay
# ~65-75% familiar and ~25-35% mutated.
FLOORPLAN1_FULL_WAYPOINT_SPECS: tuple[WaypointSpec, ...] = (
    # North-west start & north wall (familiar corridor/wall views)
    WaypointSpec("nw_fridge_view", -1.00, 1.50, -2.10, 1.85, 8.0),
    WaypointSpec("nw_north_door", -0.50, 1.75, -0.50, 2.55, 5.0),
    WaypointSpec("n_window_left", 0.00, 2.00, 0.00, 2.56, 5.0),
    WaypointSpec("n_wall_center", 0.50, 1.75, 0.50, 2.56, 5.0),
    WaypointSpec("ne_wall_corner", 1.25, 1.75, 2.40, 2.30, 5.0),
    WaypointSpec("ne_east_wall_north", 1.75, 1.50, 2.47, 1.50, 8.0),
    # East side looking west at north-east island (Book hero)
    WaypointSpec("e_island_book", 1.25, 0.75, 0.15, 0.62, 18.0),
    WaypointSpec("e_wall_upper", 2.00, 0.75, 2.47, 0.75, 8.0),
    WaypointSpec("e_wall_mid", 2.00, 0.25, 2.47, 0.25, 8.0),
    WaypointSpec("e_island_center", 1.25, 0.00, 0.15, 0.00, 18.0),
    WaypointSpec("e_wall_lower", 2.00, -0.50, 2.47, -0.50, 8.0),
    # East side looking west at south-east island (Bowl hero)
    WaypointSpec("e_island_bowl", 1.25, -0.75, 0.27, -0.75, 18.0),
    WaypointSpec("se_east_wall", 2.00, -1.25, 2.47, -1.25, 8.0),
    WaypointSpec("se_corner_east", 1.75, -1.75, 2.47, -2.30, 8.0),
    # South counter (Kettle hero — close stand-off for crisp visibility)
    WaypointSpec("s_kettle_counter", 1.25, -2.00, 1.04, -2.60, 24.0),
    WaypointSpec("s_pan_counter", 0.50, -1.75, 0.50, -2.55, 22.0),
    # South stove (Pot destination — close stand-off)
    WaypointSpec("s_stove_front", -0.25, -1.50, -0.45, -2.42, 22.0),
    # South-west corner (Pot initial pose & sink)
    WaypointSpec("sw_pot_corner", -1.25, -1.75, -1.22, -2.36, 24.0),
    WaypointSpec("sw_sink_view", -1.00, -1.50, -1.90, -1.50, 18.0),
    # West counter (Mug hero — close stand-off)
    WaypointSpec("w_lettuce_counter", -1.25, -1.00, -1.81, -0.94, 22.0),
    WaypointSpec("w_mug_coffee", -1.25, -0.50, -1.76, -0.56, 22.0),
    WaypointSpec("w_toaster_counter", -1.25, 0.25, -1.78, 0.22, 22.0),
    # West side looking east at central island (Bread & Apple heroes)
    WaypointSpec("w_island_bread", -1.00, 0.00, -0.52, -0.03, 18.0),
    WaypointSpec("w_island_apple", -1.00, 0.50, -0.47, 0.48, 18.0),
    # Familiar perimeter / transit views
    WaypointSpec("nw_island_edge", -1.00, 1.00, -0.10, 1.80, 8.0),
    WaypointSpec("n_corridor_east", 0.75, 1.25, 1.80, 1.60, 8.0),
    WaypointSpec("e_corridor_mid", 1.50, -0.25, 2.45, 0.40, 8.0),
    WaypointSpec("se_south_wall", 1.75, -1.75, 2.45, -1.75, 8.0),
    WaypointSpec("nw_fridge_side", -1.50, 1.75, -2.10, 1.55, 8.0),
    WaypointSpec("n_mid_east_look", 0.25, 1.50, 1.80, 2.20, 5.0),
)

# 14-stop quick route covering every mutation hero + familiar corridor views.
FLOORPLAN1_QUICK_WAYPOINT_SPECS: tuple[WaypointSpec, ...] = (
    WaypointSpec("nw_north_door", -0.50, 1.75, -0.50, 2.55, 5.0),
    WaypointSpec("n_window_left", 0.00, 2.00, 0.00, 2.56, 5.0),
    WaypointSpec("ne_wall_corner", 1.25, 1.75, 2.40, 2.30, 5.0),
    WaypointSpec("e_island_book", 1.25, 0.75, 0.15, 0.62, 18.0),
    WaypointSpec("e_wall_mid", 2.00, 0.25, 2.47, 0.25, 8.0),
    WaypointSpec("e_island_bowl", 1.25, -0.75, 0.27, -0.75, 18.0),
    WaypointSpec("se_east_wall", 2.00, -1.25, 2.47, -1.25, 8.0),
    WaypointSpec("s_kettle_counter", 1.25, -2.00, 1.04, -2.60, 24.0),
    WaypointSpec("s_stove_front", -0.25, -1.50, -0.45, -2.42, 22.0),
    WaypointSpec("sw_pot_corner", -1.25, -1.75, -1.22, -2.36, 24.0),
    WaypointSpec("w_mug_coffee", -1.25, -0.50, -1.76, -0.56, 22.0),
    WaypointSpec("w_island_bread", -1.00, 0.00, -0.52, -0.03, 18.0),
    WaypointSpec("w_island_apple", -1.00, 0.50, -0.47, 0.48, 18.0),
    WaypointSpec("n_mid_east_look", 0.25, 1.50, 1.80, 2.20, 5.0),
)

# Verified non-overlapping countertop mutations across Pass 2 and Pass 3.
FLOORPLAN1_MUTATIONS: tuple[MutationSpec, ...] = (
    # Pass 2: 5 mutations relative to Pass 1 baseline
    MutationSpec(
        pass_index=2,
        object_id=OBJ_MUG,
        label="Mug",
        action="move",
        target_pos=(-1.72, 0.96, 0.36),
        target_rot=None,
        event_label="MUG MOVED",
        description="Move Mug north along west counter beside Toaster",
    ),
    MutationSpec(
        pass_index=2,
        object_id=OBJ_APPLE,
        label="Apple",
        action="remove",
        target_pos=None,
        target_rot=None,
        event_label="APPLE REMOVED",
        description="Remove Apple from north-west edge of central island",
    ),
    MutationSpec(
        pass_index=2,
        object_id=OBJ_BOWL,
        label="Bowl",
        action="move",
        target_pos=(0.24, 1.15, -0.20),
        target_rot=None,
        event_label="BOWL MOVED",
        description="Move Bowl north along east side of central island",
    ),
    MutationSpec(
        pass_index=2,
        object_id=OBJ_BREAD,
        label="Bread",
        action="remove",
        target_pos=None,
        target_rot=None,
        event_label="BREAD REMOVED",
        description="Remove Bread loaf from west side of central island",
    ),
    MutationSpec(
        pass_index=2,
        object_id=OBJ_POT,
        label="Pot",
        action="move",
        target_pos=(-0.47, 0.98, -2.37),
        target_rot=None,
        event_label="POT MOVED",
        description="Move Pot from south-west counter onto front-left StoveBurner",
    ),
    # Pass 3: 4 new mutations relative to Pass 2 state
    MutationSpec(
        pass_index=3,
        object_id=OBJ_APPLE,
        label="Apple",
        action="restore",
        target_pos=None,
        target_rot=None,
        event_label="APPLE RESTORED",
        description="Restore Apple to north-west edge of central island",
    ),
    MutationSpec(
        pass_index=3,
        object_id=OBJ_BREAD,
        label="Bread",
        action="restore",
        target_pos=None,
        target_rot=None,
        event_label="BREAD RESTORED",
        description="Restore Bread loaf to west side of central island",
    ),
    MutationSpec(
        pass_index=3,
        object_id=OBJ_BOOK,
        label="Book",
        action="move",
        target_pos=(0.16, 1.16, 0.25),
        target_rot=None,
        event_label="BOOK MOVED",
        description="Move Book south along east side of central island",
    ),
    MutationSpec(
        pass_index=3,
        object_id=OBJ_KETTLE,
        label="Kettle",
        action="remove",
        target_pos=None,
        target_rot=None,
        event_label="KETTLE REMOVED",
        description="Remove Kettle from south counter",
    ),
)


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def normalize_position(
    x: float,
    y: float,
    z: float,
    bounds: dict[str, float],
) -> tuple[float, float, float]:
    """Normalize world (x, y, z) meters into [0, 1]^3 using scene bounds."""
    span_x = max(bounds["max_x"] - bounds["min_x"], 1e-6)
    span_y = max(bounds["max_y"] - bounds["min_y"], 1e-6)
    span_z = max(bounds["max_z"] - bounds["min_z"], 1e-6)
    return (
        _clamp01((x - bounds["min_x"]) / span_x),
        _clamp01((y - bounds["min_y"]) / span_y),
        _clamp01((z - bounds["min_z"]) / span_z),
    )


def grid_coord_for_xz(
    x: float,
    z: float,
    grid_step: float = DEFAULT_GRID_STEP,
    origin_x: float = 0.0,
    origin_z: float = 0.0,
) -> tuple[int, int]:
    """Snap world (x, z) meters to integer grid cell indices."""
    return (
        round((x - origin_x) / grid_step),
        round((z - origin_z) / grid_step),
    )


def _yaw_looking_at(ax: float, az: float, tx: float, tz: float) -> float:
    """Compute AI2-THOR yaw (0=+z, 90=+x) from (ax, az) toward (tx, tz)."""
    return (math.degrees(math.atan2(tx - ax, tz - az)) + 360.0) % 360.0


def _snap_to_reachable(
    reachable_positions: tuple[tuple[float, float, float], ...],
    target_x: float,
    target_z: float,
) -> tuple[float, float, float]:
    """Return the reachable (x, y, z) closest in XZ to (target_x, target_z)."""
    return min(
        reachable_positions,
        key=lambda p: (p[0] - target_x) ** 2 + (p[2] - target_z) ** 2,
    )


def build_grid_graph(
    positions: tuple[tuple[float, float, float], ...] | list[tuple[float, float, float]],
    grid_step: float = DEFAULT_GRID_STEP,
) -> GridGraph:
    """Build a 4-connected BFS graph from AI2-THOR reachable positions."""
    if not positions:
        raise ValueError("Cannot build grid graph from empty reachable positions")

    origin_x = min(p[0] for p in positions)
    origin_z = min(p[2] for p in positions)

    coord_to_xz: dict[tuple[int, int], tuple[float, float]] = {}
    for x, _y, z in positions:
        coord = grid_coord_for_xz(x, z, grid_step, origin_x, origin_z)
        coord_to_xz[coord] = (float(x), float(z))

    neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1))
    adjacency: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    for gx, gz in coord_to_xz:
        adjacency[(gx, gz)] = tuple(
            (gx + dx, gz + dz) for dx, dz in neighbors if (gx + dx, gz + dz) in coord_to_xz
        )

    return GridGraph(
        grid_step=grid_step,
        origin_x=origin_x,
        origin_z=origin_z,
        coord_to_xz=coord_to_xz,
        adjacency=adjacency,
    )


def _nearest_graph_node(
    graph: GridGraph,
    pos_xz: tuple[float, float],
) -> tuple[int, int]:
    exact = grid_coord_for_xz(pos_xz[0], pos_xz[1], graph.grid_step, graph.origin_x, graph.origin_z)
    if exact in graph.coord_to_xz:
        return exact
    return min(
        graph.coord_to_xz,
        key=lambda c: (
            (graph.coord_to_xz[c][0] - pos_xz[0]) ** 2 + (graph.coord_to_xz[c][1] - pos_xz[1]) ** 2
        ),
    )


def shortest_grid_path(
    graph: GridGraph,
    start_xz: tuple[float, float],
    goal_xz: tuple[float, float],
) -> list[tuple[float, float]]:
    """Compute shortest 4-connected BFS path between two world (x, z) positions."""
    start = _nearest_graph_node(graph, start_xz)
    goal = _nearest_graph_node(graph, goal_xz)
    if start == goal:
        return [graph.coord_to_xz[start]]

    queue: deque[tuple[int, int]] = deque([start])
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while queue:
        current = queue.popleft()
        if current == goal:
            break
        for nxt in graph.adjacency[current]:
            if nxt not in came_from:
                came_from[nxt] = current
                queue.append(nxt)

    if goal not in came_from:
        raise ValueError(f"No reachable path from {start_xz} to {goal_xz}")

    nodes: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = goal
    while cur is not None:
        nodes.append(cur)
        cur = came_from[cur]
    nodes.reverse()
    return [graph.coord_to_xz[n] for n in nodes]


def path_length_m(path_xz: list[tuple[float, float]] | tuple[tuple[float, float], ...]) -> float:
    """Compute polyline Euclidean length in meters."""
    if len(path_xz) < 2:
        return 0.0
    total = 0.0
    for (x0, z0), (x1, z1) in zip(path_xz, path_xz[1:], strict=False):
        total += math.hypot(x1 - x0, z1 - z0)
    return float(total)


def blind_sweep_path(
    graph: GridGraph,
    waypoints: tuple[Waypoint, ...] | list[Waypoint],
    start_waypoint_index: int,
    target_waypoint_indices: tuple[int, ...] | frozenset[int] | set[int],
) -> tuple[list[tuple[float, float]], bool]:
    """Walk canonical patrol order from start_waypoint_index until hitting a target."""
    if not waypoints:
        return ([], False)
    n = len(waypoints)
    targets = set(target_waypoint_indices)
    start_idx = start_waypoint_index % n
    start_wp = waypoints[start_idx]
    path: list[tuple[float, float]] = [(start_wp.x, start_wp.z)]
    if start_idx in targets:
        return (path, True)

    current_xz = (start_wp.x, start_wp.z)
    for offset in range(1, n):
        idx = (start_idx + offset) % n
        wp = waypoints[idx]
        seg = shortest_grid_path(graph, current_xz, (wp.x, wp.z))
        if len(seg) > 1:
            path.extend(seg[1:])
        current_xz = (wp.x, wp.z)
        if idx in targets:
            return (path, True)

    return (path, False)


def _extract_bounds(scene_bounds: dict[str, Any]) -> dict[str, float]:
    corners = scene_bounds["cornerPoints"]
    xs = [float(p[0]) for p in corners]
    ys = [float(p[1]) for p in corners]
    zs = [float(p[2]) for p in corners]
    return {
        "min_x": min(xs),
        "max_x": max(xs),
        "min_y": min(ys),
        "max_y": max(ys),
        "min_z": min(zs),
        "max_z": max(zs),
    }


def _crop_and_resize_square(frame: np.ndarray, size: int) -> np.ndarray:
    """Center-crop a landscape/portrait RGB frame to a square matching orthoSize."""
    h, w = frame.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    square = frame[y0 : y0 + side, x0 : x0 + side]
    if square.shape[0] == size and square.shape[1] == size:
        return np.ascontiguousarray(square, dtype=np.uint8)
    pil = Image.fromarray(square).resize((size, size), Image.Resampling.LANCZOS)
    return np.ascontiguousarray(np.asarray(pil, dtype=np.uint8))


def _clip_bboxes(
    raw_bboxes: dict[str, Any] | None,
    width: int,
    height: int,
    min_area: int = 1,
) -> dict[str, tuple[int, int, int, int]]:
    if not raw_bboxes:
        return {}
    clipped: dict[str, tuple[int, int, int, int]] = {}
    for oid, coords in raw_bboxes.items():
        x1 = max(0, min(width, int(coords[0])))
        y1 = max(0, min(height, int(coords[1])))
        x2 = max(0, min(width, int(coords[2])))
        y2 = max(0, min(height, int(coords[3])))
        if x2 > x1 and y2 > y1 and (x2 - x1) * (y2 - y1) >= min_area:
            clipped[str(oid)] = (x1, y1, x2, y2)
    return clipped


def _apply_mutation(controller: Controller, spec: MutationSpec) -> None:
    if spec.action == "move":
        if spec.target_pos is None:
            raise ValueError(f"Move mutation for {spec.object_id} missing target_pos")
        tx, ty, tz = spec.target_pos
        event = controller.step(
            action="PlaceObjectAtPoint",
            objectId=spec.object_id,
            position={"x": tx, "y": ty, "z": tz},
        )
    elif spec.action == "remove":
        event = controller.step(action="DisableObject", objectId=spec.object_id)
    elif spec.action == "restore":
        event = controller.step(action="EnableObject", objectId=spec.object_id)
    else:
        raise ValueError(f"Unsupported mutation action: {spec.action!r}")

    if not event.metadata.get("lastActionSuccess", False):
        err = event.metadata.get("errorMessage", "")
        raise RuntimeError(f"Mutation {spec.action} on {spec.object_id} failed: {err}")


def _visible_in_frame(object_id: str, bboxes: dict[str, tuple[int, int, int, int]]) -> bool:
    box = bboxes.get(object_id)
    if box is None:
        return False
    return (box[2] - box[0]) * (box[3] - box[1]) >= MIN_BBOX_AREA_PX


def _is_object_active_relative_to_baseline(
    object_id: str,
    applied_specs: list[MutationSpec],
) -> bool:
    """Return True if applied mutations leave object_id changed vs Pass 1."""
    last_action: str | None = None
    for spec in applied_specs:
        if spec.object_id == object_id:
            last_action = spec.action
    return last_action in {"move", "remove"}


class FloorPlan1Scene:
    """Deterministic 3-pass AI2-THOR FloorPlan1 capture harness."""

    def __init__(
        self,
        quick: bool = False,
        rgb_size: tuple[int, int] = (640, 480),
        topdown_size: int = 512,
        base_ts_ms: int = BASE_TS_MS,
        grid_step: float = DEFAULT_GRID_STEP,
    ) -> None:
        self.quick = quick
        self.rgb_size = rgb_size
        self.topdown_size = topdown_size
        self.base_ts_ms = base_ts_ms
        self.grid_step = grid_step

    def _build_waypoints(
        self,
        reachable_positions: tuple[tuple[float, float, float], ...],
        bounds: dict[str, float],
    ) -> tuple[Waypoint, ...]:
        specs = FLOORPLAN1_QUICK_WAYPOINT_SPECS if self.quick else FLOORPLAN1_FULL_WAYPOINT_SPECS
        waypoints: list[Waypoint] = []
        for idx, spec in enumerate(specs):
            x, y, z = _snap_to_reachable(reachable_positions, spec.approx_x, spec.approx_z)
            yaw = _yaw_looking_at(x, z, spec.look_x, spec.look_z)
            norm_x, norm_y, norm_z = normalize_position(x, y, z, bounds)
            gc = grid_coord_for_xz(x, z, self.grid_step)
            waypoints.append(
                Waypoint(
                    index=idx,
                    name=spec.name,
                    x=float(x),
                    y=float(y),
                    z=float(z),
                    yaw=float(yaw),
                    horizon=float(spec.horizon),
                    norm_x=norm_x,
                    norm_y=norm_y,
                    norm_z=norm_z,
                    grid_coord=gc,
                )
            )
        return tuple(waypoints)

    def _capture_pass(
        self,
        controller: Controller,
        waypoints: tuple[Waypoint, ...],
        pass_index: int,
    ) -> list[dict[str, Any]]:
        """Teleport through every waypoint and capture synchronized RGB/topdown frames."""
        # Settle exposure and physics briefly before sampling step 0.
        if waypoints:
            first = waypoints[0]
            controller.step(
                action="Teleport",
                position={"x": first.x, "y": first.y, "z": first.z},
                rotation={"x": 0.0, "y": first.yaw, "z": 0.0},
                horizon=first.horizon,
                standing=True,
            )
            for _ in range(3):
                controller.step(action="Pass")

        width, height = self.rgb_size
        raw_frames: list[dict[str, Any]] = []
        for step_index, wp in enumerate(waypoints):
            ev = controller.step(
                action="Teleport",
                position={"x": wp.x, "y": wp.y, "z": wp.z},
                rotation={"x": 0.0, "y": wp.yaw, "z": 0.0},
                horizon=wp.horizon,
                standing=True,
            )
            agent_meta = ev.metadata["agent"]
            agent_pos_raw = agent_meta["position"]
            agent_pos = (
                float(agent_pos_raw["x"]),
                float(agent_pos_raw["y"]),
                float(agent_pos_raw["z"]),
            )
            agent_yaw = float(agent_meta["rotation"]["y"])
            visible_ids = frozenset(
                str(o["objectId"]) for o in ev.metadata["objects"] if o.get("visible", False)
            )
            bboxes = _clip_bboxes(ev.instance_detections2D, width, height)
            topdown_raw = ev.third_party_camera_frames[0]
            topdown_rgb = _crop_and_resize_square(topdown_raw, self.topdown_size)
            ts_ms = self.base_ts_ms + ((pass_index - 1) * len(waypoints) + step_index) * (
                STEP_INTERVAL_MS
            )
            raw_frames.append(
                {
                    "pass_index": pass_index,
                    "step_index": step_index,
                    "waypoint": wp,
                    "timestamp_ms": ts_ms,
                    "rgb": np.ascontiguousarray(ev.frame.copy(), dtype=np.uint8),
                    "topdown_rgb": topdown_rgb,
                    "agent_pos": agent_pos,
                    "agent_yaw": agent_yaw,
                    "visible_object_ids": visible_ids,
                    "object_bboxes": bboxes,
                }
            )
        return raw_frames

    def capture(self) -> SceneCapture:
        """Run AI2-THOR FloorPlan1 for Passes 1, 2, and 3 and return SceneCapture."""
        width, height = self.rgb_size
        controller = Controller(
            scene=DEFAULT_SCENE,
            width=width,
            height=height,
            renderInstanceSegmentation=True,
        )
        try:
            init_ev = controller.step(action="Pass")
            bounds = _extract_bounds(init_ev.metadata["sceneBounds"])

            rp_raw = controller.step(action="GetReachablePositions").metadata["actionReturn"]
            reachable_positions = tuple(
                (float(p["x"]), float(p["y"]), float(p["z"])) for p in rp_raw
            )
            waypoints = self._build_waypoints(reachable_positions, bounds)

            # Configure orthographic top-down camera matching TopDownTransform.
            map_props = controller.step(
                action="GetMapViewCameraProperties",
                raise_for_failure=True,
            ).metadata["actionReturn"]
            cam_y = float(map_props["position"]["y"])
            controller.step(
                action="AddThirdPartyCamera",
                position={"x": TOPDOWN_CENTER_X, "y": cam_y, "z": TOPDOWN_CENTER_Z},
                rotation={"x": 90.0, "y": 0.0, "z": 0.0},
                orthographic=True,
                orthographicSize=TOPDOWN_ORTHO_SIZE,
                skyboxColor="black",
                renderImage=True,
            )
            topdown_transform = TopDownTransform(
                world_center_x=TOPDOWN_CENTER_X,
                world_center_z=TOPDOWN_CENTER_Z,
                ortho_size=TOPDOWN_ORTHO_SIZE,
                image_size=self.topdown_size,
            )

            # Extra warmup so Unity auto-exposure settles before Pass 1 step 0.
            for _ in range(5):
                controller.step(action="Pass")

            raw_by_pass: dict[int, list[dict[str, Any]]] = {}
            raw_by_pass[1] = self._capture_pass(controller, waypoints, pass_index=1)

            specs_by_pass: dict[int, list[MutationSpec]] = {2: [], 3: []}
            for spec in FLOORPLAN1_MUTATIONS:
                specs_by_pass[spec.pass_index].append(spec)

            applied_specs: list[MutationSpec] = []
            resolved_mutations: list[ObjectMutation] = []

            for pass_index in (2, 3):
                for spec in specs_by_pass[pass_index]:
                    _apply_mutation(controller, spec)
                    applied_specs.append(spec)
                # Let physics settle after applying mutations.
                for _ in range(3):
                    controller.step(action="Pass")
                raw_by_pass[pass_index] = self._capture_pass(
                    controller,
                    waypoints,
                    pass_index=pass_index,
                )

            # Compute exact ground-truth affected waypoints per mutation from rendered bboxes.
            mutations_by_pass: dict[int, list[ObjectMutation]] = {1: [], 2: [], 3: []}
            spec_to_event_label: dict[tuple[int, str, str], str] = {}
            for pass_index in (2, 3):
                prev_raw = raw_by_pass[pass_index - 1]
                curr_raw = raw_by_pass[pass_index]
                for spec in specs_by_pass[pass_index]:
                    affected = tuple(
                        wp.index
                        for wp, p_rec, c_rec in zip(waypoints, prev_raw, curr_raw, strict=True)
                        if _visible_in_frame(spec.object_id, p_rec["object_bboxes"])
                        or _visible_in_frame(spec.object_id, c_rec["object_bboxes"])
                    )
                    mut = ObjectMutation(
                        pass_index=spec.pass_index,
                        object_id=spec.object_id,
                        label=spec.label,
                        action=spec.action,
                        target_pos=spec.target_pos,
                        target_rot=spec.target_rot,
                        waypoint_indices=affected,
                        description=spec.description,
                    )
                    resolved_mutations.append(mut)
                    mutations_by_pass[pass_index].append(mut)
                    spec_to_event_label[(spec.pass_index, spec.object_id, spec.action)] = (
                        spec.event_label
                    )

            # Track active mutations (still differing from Pass 1 baseline) per waypoint.
            baseline_raw = raw_by_pass[1]
            frames_by_pass: dict[int, tuple[CapturedFrame, ...]] = {}
            cumulative_specs: list[MutationSpec] = []
            cumulative_muts: list[ObjectMutation] = []

            for pass_index in (1, 2, 3):
                if pass_index > 1:
                    cumulative_specs.extend(specs_by_pass[pass_index])
                    cumulative_muts.extend(mutations_by_pass[pass_index])

                pass_frames: list[CapturedFrame] = []
                for wp_idx, rec in enumerate(raw_by_pass[pass_index]):
                    event_labels_list: list[str] = []
                    for mut in mutations_by_pass[pass_index]:
                        if wp_idx in mut.waypoint_indices:
                            event_labels_list.append(
                                spec_to_event_label[(mut.pass_index, mut.object_id, mut.action)]
                            )

                    active_for_view: list[ObjectMutation] = []
                    seen_active_ids: set[str] = set()
                    for mut in reversed(cumulative_muts):
                        if mut.object_id in seen_active_ids:
                            continue
                        if not _is_object_active_relative_to_baseline(
                            mut.object_id, cumulative_specs
                        ):
                            continue
                        if (
                            wp_idx in mut.waypoint_indices
                            or _visible_in_frame(
                                mut.object_id, baseline_raw[wp_idx]["object_bboxes"]
                            )
                            or _visible_in_frame(mut.object_id, rec["object_bboxes"])
                        ):
                            seen_active_ids.add(mut.object_id)
                            active_for_view.append(mut)
                    active_for_view.reverse()

                    event_labels = tuple(event_labels_list)
                    pass_frames.append(
                        CapturedFrame(
                            pass_index=rec["pass_index"],
                            step_index=rec["step_index"],
                            waypoint=rec["waypoint"],
                            timestamp_ms=rec["timestamp_ms"],
                            rgb=rec["rgb"],
                            topdown_rgb=rec["topdown_rgb"],
                            agent_pos=rec["agent_pos"],
                            agent_yaw=rec["agent_yaw"],
                            visible_object_ids=rec["visible_object_ids"],
                            object_bboxes=rec["object_bboxes"],
                            active_mutations=tuple(active_for_view),
                            is_mutated_view=bool(event_labels),
                            event_labels=event_labels,
                        )
                    )
                frames_by_pass[pass_index] = tuple(pass_frames)

            return SceneCapture(
                scene_name=DEFAULT_SCENE,
                bounds=bounds,
                waypoints=waypoints,
                reachable_positions=reachable_positions,
                grid_step=self.grid_step,
                topdown_transform=topdown_transform,
                mutations=tuple(resolved_mutations),
                frames_by_pass=frames_by_pass,
                base_ts_ms=self.base_ts_ms,
                recall_targets=FLOORPLAN1_RECALL_TARGETS,
                object_labels=dict(FLOORPLAN1_OBJECT_LABELS),
            )
        finally:
            controller.stop()


def capture_scene(
    quick: bool = False,
    rgb_size: tuple[int, int] = (640, 480),
    topdown_size: int = 512,
    base_ts_ms: int = BASE_TS_MS,
) -> SceneCapture:
    """Capture a 3-pass AI2-THOR FloorPlan1 patrol dataset."""
    return FloorPlan1Scene(
        quick=quick,
        rgb_size=rgb_size,
        topdown_size=topdown_size,
        base_ts_ms=base_ts_ms,
    ).capture()
