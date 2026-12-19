"""Procedural multi-room MuJoCo arena, layout definitions, and path planning."""

from __future__ import annotations

import heapq
import math
from typing import Final

# ---------------------------------------------------------------------------
# Arena & robot geometry constants (single source of truth)
# ---------------------------------------------------------------------------
ARENA_HALF_SIZE: Final[float] = 4.0
WALL_HEIGHT: Final[float] = 0.85
WALL_THICKNESS: Final[float] = 0.16
DOORWAY_WIDTH: Final[float] = 1.30
ROBOT_RADIUS: Final[float] = 0.21

ROOMS: Final[tuple[str, ...]] = ("NW", "NE", "SW", "SE")
ROOM_NAMES: Final[dict[str, str]] = {
    "NW": "Optics Lab",
    "NE": "Storage Bay",
    "SW": "Staging Zone",
    "SE": "Workshop",
}

ROOM_BOUNDS: Final[dict[str, tuple[float, float, float, float]]] = {
    "NW": (-4.0, 0.0, 0.0, 4.0),
    "NE": (0.0, 4.0, 0.0, 4.0),
    "SW": (-4.0, 0.0, -4.0, 0.0),
    "SE": (0.0, 4.0, -4.0, 0.0),
}

ROOM_CENTERS: Final[dict[str, tuple[float, float]]] = {
    "NW": (-2.0, 2.0),
    "NE": (2.0, 2.0),
    "SW": (-2.0, -2.0),
    "SE": (2.0, -2.0),
}

DOORWAY_CENTERS: Final[dict[str, tuple[float, float]]] = {
    "N": (0.0, 2.0),
    "S": (0.0, -2.0),
    "W": (-2.0, 0.0),
    "E": (2.0, 0.0),
}

RL_SPAWN_POS: Final[tuple[float, float]] = (-2.2, -2.2)
RL_TARGET_POS: Final[tuple[float, float]] = (2.5, 2.5)
RL_TARGET_OBJECT: Final[str] = "yellow_toolbox"

# ---------------------------------------------------------------------------
# Semantic object catalog
# ---------------------------------------------------------------------------
OBJECT_SPECS: Final[dict[str, dict[str, object]]] = {
    "red_mug": {
        "label": "red_mug",
        "color_rgb": (0.91, 0.14, 0.18),
        "radius": 0.21,
        "height": 0.42,
        "shape": "mug",
    },
    "blue_crate": {
        "label": "blue_crate",
        "color_rgb": (0.14, 0.44, 0.94),
        "radius": 0.28,
        "height": 0.42,
        "shape": "crate",
    },
    "orange_cone": {
        "label": "orange_cone",
        "color_rgb": (0.98, 0.42, 0.06),
        "radius": 0.26,
        "height": 0.58,
        "shape": "cone",
    },
    "green_ball": {
        "label": "green_ball",
        "color_rgb": (0.10, 0.80, 0.36),
        "radius": 0.25,
        "height": 0.50,
        "shape": "ball",
    },
    "yellow_toolbox": {
        "label": "yellow_toolbox",
        "color_rgb": (0.97, 0.80, 0.08),
        "radius": 0.30,
        "height": 0.38,
        "shape": "toolbox",
    },
}

# ---------------------------------------------------------------------------
# Patrol layouts & ground-truth change manifests (Passes 1 -> 2 -> 3)
# Positions are placed in clear forward sightlines from the patrol loop,
# well clear of walls, doorways, props, and robot trajectory.
# ---------------------------------------------------------------------------
PATROL_LAYOUTS: Final[dict[int, dict[str, tuple[float, float] | None]]] = {
    1: {
        "red_mug": (-2.60, 2.75),  # NW - Optics Lab
        "blue_crate": (2.95, 1.45),  # NE - Storage Bay
        "orange_cone": (-2.95, -2.25),  # SW - Staging Zone
        "green_ball": (2.55, -2.75),  # SE - Workshop
        "yellow_toolbox": None,
    },
    2: {
        "red_mug": (-2.90, -1.05),  # MOVED: NW -> SW
        "blue_crate": (2.95, 1.45),  # unchanged in NE
        "orange_cone": (-2.95, -2.25),  # unchanged in SW
        "green_ball": None,  # REMOVED from SE
        "yellow_toolbox": (2.15, 3.00),  # ADDED in NE
    },
    3: {
        "red_mug": (-2.90, -1.05),  # unchanged in SW
        "blue_crate": (1.10, -2.85),  # MOVED: NE -> SE
        "orange_cone": (-2.95, -2.25),  # unchanged in SW
        "green_ball": (-1.05, 3.00),  # RE-ADDED in NW
        "yellow_toolbox": (2.15, 3.00),  # unchanged in NE
    },
}

# Smooth 32-waypoint doorway-navigating patrol loop: SW -> NW -> NE -> SE -> SW.
PATROL_WAYPOINTS: Final[list[tuple[float, float]]] = [
    # SW — Staging Zone (enter from South doorway heading West)
    (-0.65, -2.00),
    (-1.25, -2.05),
    (-1.80, -2.12),
    (-2.15, -1.95),
    (-2.18, -1.50),
    (-2.08, -1.00),
    (-2.02, -0.50),
    (-2.00, 0.00),  # West doorway
    # NW — Optics Lab (enter from West doorway heading North)
    (-2.00, 0.55),
    (-2.05, 1.15),
    (-2.12, 1.75),
    (-1.95, 2.15),
    (-1.50, 2.22),
    (-1.00, 2.12),
    (-0.50, 2.02),
    (0.00, 2.00),  # North doorway
    # NE — Storage Bay (enter from North doorway heading East)
    (0.55, 2.00),
    (1.15, 2.05),
    (1.75, 2.12),
    (2.15, 1.95),
    (2.22, 1.50),
    (2.12, 1.00),
    (2.02, 0.50),
    (2.00, 0.00),  # East doorway
    # SE — Workshop (enter from East doorway heading South)
    (2.00, -0.55),
    (2.05, -1.15),
    (2.12, -1.75),
    (1.95, -2.15),
    (1.50, -2.22),
    (1.00, -2.12),
    (0.50, -2.02),
    (0.00, -2.00),  # South doorway
]

# ---------------------------------------------------------------------------
# Static architectural geometry (walls + outer corner props) for both MJCF
# generation and collision-free occupancy queries.
# Each box is (name, cx, cy, half_x, half_y, height).
# ---------------------------------------------------------------------------
_HALF_T = WALL_THICKNESS * 0.5
_DOOR_HALF = DOORWAY_WIDTH * 0.5
_INNER_STUB_LEN = ARENA_HALF_SIZE - (2.0 + _DOOR_HALF)  # 1.35 m
_INNER_STUB_HALF = _INNER_STUB_LEN * 0.5  # 0.675 m
_INNER_STUB_CENTER = 2.0 + _DOOR_HALF + _INNER_STUB_HALF  # 3.325 m
_INNER_MID_HALF = 2.0 - _DOOR_HALF  # 1.35 m

_WALL_BOXES: Final[tuple[tuple[str, float, float, float, float, float], ...]] = (
    # Perimeter outer walls (inner faces sit cleanly at +/- ARENA_HALF_SIZE)
    (
        "wall_north",
        0.0,
        ARENA_HALF_SIZE + _HALF_T,
        ARENA_HALF_SIZE + WALL_THICKNESS,
        _HALF_T,
        WALL_HEIGHT,
    ),
    (
        "wall_south",
        0.0,
        -(ARENA_HALF_SIZE + _HALF_T),
        ARENA_HALF_SIZE + WALL_THICKNESS,
        _HALF_T,
        WALL_HEIGHT,
    ),
    ("wall_east", ARENA_HALF_SIZE + _HALF_T, 0.0, _HALF_T, ARENA_HALF_SIZE, WALL_HEIGHT),
    ("wall_west", -(ARENA_HALF_SIZE + _HALF_T), 0.0, _HALF_T, ARENA_HALF_SIZE, WALL_HEIGHT),
    # Interior vertical wall along x = 0 (leaves doorways at y = +/- 2.0)
    ("wall_in_n", 0.0, _INNER_STUB_CENTER, _HALF_T, _INNER_STUB_HALF, WALL_HEIGHT),
    ("wall_in_v_mid", 0.0, 0.0, _HALF_T, _INNER_MID_HALF, WALL_HEIGHT),
    ("wall_in_s", 0.0, -_INNER_STUB_CENTER, _HALF_T, _INNER_STUB_HALF, WALL_HEIGHT),
    # Interior horizontal wall along y = 0 (leaves doorways at x = +/- 2.0)
    ("wall_in_w", -_INNER_STUB_CENTER, 0.0, _INNER_STUB_HALF, _HALF_T, WALL_HEIGHT),
    ("wall_in_h_mid", 0.0, 0.0, _INNER_MID_HALF, _HALF_T, WALL_HEIGHT),
    ("wall_in_e", _INNER_STUB_CENTER, 0.0, _INNER_STUB_HALF, _HALF_T, WALL_HEIGHT),
)

# Corner prop bounding footprints: kept tightly in outer edges so doorways,
# sightlines, patrol waypoints, and the elevated 3/4 overview remain open.
_PROP_FOOTPRINTS: Final[tuple[tuple[str, float, float, float, float, float], ...]] = (
    # NW — Optics Lab: optical console along far NW + laser column
    ("prop_nw_console", -3.45, 3.62, 0.42, 0.24, 0.72),
    ("prop_nw_column", -3.62, 2.75, 0.18, 0.18, 0.78),
    # NE — Storage Bay: shelving rack along north wall + corner pallet stack
    ("prop_ne_shelf", 0.92, 3.64, 0.48, 0.22, 0.80),
    ("prop_ne_pallet", 3.55, 3.52, 0.30, 0.30, 0.34),
    # SW — Staging Zone: low staging rack + corner bollard/crate
    ("prop_sw_rack", -3.56, -3.48, 0.28, 0.34, 0.38),
    ("prop_sw_bench", -0.82, -3.66, 0.44, 0.20, 0.32),
    # SE — Workshop: worktable along east wall + tool chest in far SE corner
    ("prop_se_table", 3.62, -1.05, 0.24, 0.46, 0.62),
    ("prop_se_chest", 3.52, -3.50, 0.30, 0.28, 0.48),
)


def room_for_xy(x: float, y: float) -> str:
    """Return the room code ('NW', 'NE', 'SW', 'SE') containing point (x, y)."""
    if x < 0.0:
        return "NW" if y >= 0.0 else "SW"
    return "NE" if y >= 0.0 else "SE"


def _build_patrol_changes() -> dict[int, list[dict[str, object]]]:
    """Derive ground-truth change manifests directly from PATROL_LAYOUTS."""
    changes: dict[int, list[dict[str, object]]] = {}
    for pass_id in (2, 3):
        prev_layout = PATROL_LAYOUTS[pass_id - 1]
        curr_layout = PATROL_LAYOUTS[pass_id]
        entries: list[dict[str, object]] = []
        for obj_name in OBJECT_SPECS:
            prev_pos = prev_layout.get(obj_name)
            curr_pos = curr_layout.get(obj_name)
            if prev_pos == curr_pos:
                continue
            if prev_pos is None and curr_pos is not None:
                entries.append(
                    {
                        "object": obj_name,
                        "event": "added",
                        "from_room": None,
                        "to_room": room_for_xy(*curr_pos),
                        "from_pos": None,
                        "to_pos": curr_pos,
                    }
                )
            elif prev_pos is not None and curr_pos is None:
                entries.append(
                    {
                        "object": obj_name,
                        "event": "removed",
                        "from_room": room_for_xy(*prev_pos),
                        "to_room": None,
                        "from_pos": prev_pos,
                        "to_pos": None,
                    }
                )
            elif prev_pos is not None and curr_pos is not None:
                entries.append(
                    {
                        "object": obj_name,
                        "event": "moved",
                        "from_room": room_for_xy(*prev_pos),
                        "to_room": room_for_xy(*curr_pos),
                        "from_pos": prev_pos,
                        "to_pos": curr_pos,
                    }
                )
        changes[pass_id] = entries
    return changes


PATROL_CHANGES: Final[dict[int, list[dict[str, object]]]] = _build_patrol_changes()


def is_walkable(
    x: float,
    y: float,
    margin: float = 0.28,
    *,
    include_room_props: bool = True,
) -> bool:
    """Return True if a disc of radius ``margin`` centered at (x, y) is collision-free."""
    limit = ARENA_HALF_SIZE - margin
    if abs(x) > limit or abs(y) > limit:
        return False

    obstacles = _WALL_BOXES + _PROP_FOOTPRINTS if include_room_props else _WALL_BOXES
    for _, cx, cy, hx, hy, _ in obstacles:
        dx = max(abs(x - cx) - hx, 0.0)
        dy = max(abs(y - cy) - hy, 0.0)
        if dx * dx + dy * dy < margin * margin:
            return False
    return True


def _nearest_walkable_cell(
    gx: int,
    gy: int,
    walkable: list[list[bool]],
    n_cells: int,
) -> tuple[int, int]:
    """Return the nearest walkable grid cell index to (gx, gy)."""
    gx = max(0, min(n_cells - 1, gx))
    gy = max(0, min(n_cells - 1, gy))
    if walkable[gx][gy]:
        return (gx, gy)

    best: tuple[int, int] | None = None
    best_dist = float("inf")
    for ix in range(n_cells):
        row = walkable[ix]
        for iy in range(n_cells):
            if not row[iy]:
                continue
            d = (ix - gx) ** 2 + (iy - gy) ** 2
            if d < best_dist:
                best_dist = d
                best = (ix, iy)
    if best is None:
        raise ValueError("No walkable grid cells available in arena.")
    return best


def plan_grid_path(
    start: tuple[float, float],
    goal: tuple[float, float],
    resolution: float = 0.25,
    margin: float = 0.28,
) -> list[tuple[float, float]]:
    """Compute a shortest collision-free 8-connected A* path through doorways."""
    if resolution <= 0.0:
        raise ValueError("resolution must be positive")

    n_cells = int(round((2.0 * ARENA_HALF_SIZE) / resolution)) + 1

    def to_xy(ix: int, iy: int) -> tuple[float, float]:
        return (
            -ARENA_HALF_SIZE + ix * resolution,
            -ARENA_HALF_SIZE + iy * resolution,
        )

    def to_idx(x: float, y: float) -> tuple[int, int]:
        return (
            int(round((x + ARENA_HALF_SIZE) / resolution)),
            int(round((y + ARENA_HALF_SIZE) / resolution)),
        )

    walkable = [
        [is_walkable(*to_xy(ix, iy), margin=margin) for iy in range(n_cells)]
        for ix in range(n_cells)
    ]

    s_idx = _nearest_walkable_cell(*to_idx(*start), walkable, n_cells)
    g_idx = _nearest_walkable_cell(*to_idx(*goal), walkable, n_cells)

    if s_idx == g_idx:
        return [start, goal] if start != goal else [start]

    neighbors = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    )

    def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    open_heap: list[tuple[float, float, tuple[int, int]]] = [(heuristic(s_idx, g_idx), 0.0, s_idx)]
    g_score: dict[tuple[int, int], float] = {s_idx: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _, cost_so_far, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == g_idx:
            break
        closed.add(current)
        cx, cy = current
        for dx, dy, step_cost in neighbors:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < n_cells and 0 <= ny < n_cells):
                continue
            if not walkable[nx][ny]:
                continue
            # Prevent cutting diagonally across wall/prop corners.
            if dx != 0 and dy != 0 and not (walkable[cx + dx][cy] and walkable[cx][cy + dy]):
                continue
            nxt = (nx, ny)
            tentative = cost_so_far + step_cost
            if tentative < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative
                came_from[nxt] = current
                heapq.heappush(open_heap, (tentative + heuristic(nxt, g_idx), tentative, nxt))

    if g_idx not in came_from:
        return [start, goal]

    path_idx: list[tuple[int, int]] = []
    node: tuple[int, int] | None = g_idx
    while node is not None:
        path_idx.append(node)
        node = came_from.get(node)
    path_idx.reverse()

    waypoints = [to_xy(ix, iy) for ix, iy in path_idx]
    if is_walkable(*goal, margin=margin * 0.85):
        waypoints[-1] = (float(goal[0]), float(goal[1]))
    return waypoints


# ---------------------------------------------------------------------------
# Procedural MJCF XML builder
# ---------------------------------------------------------------------------
def _fmt(val: float) -> str:
    return f"{val:.4f}"


def _build_object_body_xml(name: str, spec: dict[str, object]) -> str:
    """Return composite 3D mocap MJCF XML for one semantic object."""
    r, g, b = spec["color_rgb"]  # type: ignore[misc]
    rgb = f"{r:.3f} {g:.3f} {b:.3f}"
    shape = str(spec["shape"])

    if shape == "mug":
        geoms = [
            # Coaster plinth for crisp ground contact
            (
                f'<geom name="{name}_coaster" type="cylinder" pos="0 0 0.012" '
                f'size="0.20 0.012" rgba="0.16 0.19 0.24 1" contype="0" conaffinity="0"/>'
            ),
            # Solid mug body (collidable)
            (
                f'<geom name="{name}_body" type="cylinder" pos="0 0 0.21" '
                f'size="0.165 0.195" rgba="{rgb} 1" material="mat_gloss" '
                f'condim="3" contype="1" conaffinity="1"/>'
            ),
            # Bright ceramic rim collar
            (
                f'<geom name="{name}_rim" type="cylinder" pos="0 0 0.405" '
                f'size="0.172 0.018" rgba="0.96 0.94 0.92 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            # Dark interior coffee recess
            (
                f'<geom name="{name}_inner" type="cylinder" pos="0 0 0.415" '
                f'size="0.132 0.012" rgba="0.20 0.11 0.08 1" contype="0" conaffinity="0"/>'
            ),
            # Curved C-handle (top strut, vertical grip, bottom strut)
            (
                f'<geom name="{name}_handle_top" type="capsule" fromto="0.14 0 0.32 0.24 0 0.30" '
                f'size="0.028" rgba="0.94 0.91 0.89 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_handle_mid" type="capsule" fromto="0.24 0 0.30 0.24 0 0.14" '
                f'size="0.028" rgba="0.94 0.91 0.89 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_handle_bot" type="capsule" fromto="0.24 0 0.14 0.14 0 0.12" '
                f'size="0.028" rgba="0.94 0.91 0.89 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
        ]
    elif shape == "crate":
        geoms = [
            # Main crate block (collidable)
            (
                f'<geom name="{name}_body" type="box" pos="0 0 0.21" '
                f'size="0.22 0.22 0.21" rgba="{rgb} 1" material="mat_matte" '
                f'condim="3" contype="1" conaffinity="1"/>'
            ),
            # Horizontal reinforcement straps
            (
                f'<geom name="{name}_strap_low" type="box" pos="0 0 0.10" '
                f'size="0.229 0.229 0.022" rgba="0.72 0.86 1.00 1" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_strap_high" type="box" pos="0 0 0.32" '
                f'size="0.229 0.229 0.022" rgba="0.72 0.86 1.00 1" '
                f'contype="0" conaffinity="0"/>'
            ),
            # Dark navy vertical corner bumpers
            (
                f'<geom name="{name}_c1" type="box" pos="0.205 0.205 0.21" '
                f'size="0.028 0.028 0.215" rgba="0.07 0.16 0.36 1" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_c2" type="box" pos="-0.205 0.205 0.21" '
                f'size="0.028 0.028 0.215" rgba="0.07 0.16 0.36 1" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_c3" type="box" pos="0.205 -0.205 0.21" '
                f'size="0.028 0.028 0.215" rgba="0.07 0.16 0.36 1" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_c4" type="box" pos="-0.205 -0.205 0.21" '
                f'size="0.028 0.028 0.215" rgba="0.07 0.16 0.36 1" '
                f'contype="0" conaffinity="0"/>'
            ),
            # Top recessed panel + side shipping label
            (
                f'<geom name="{name}_lid" type="box" pos="0 0 0.425" '
                f'size="0.165 0.165 0.012" rgba="0.09 0.27 0.65 1" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_label" type="box" pos="0 -0.228 0.21" '
                f'size="0.09 0.008 0.055" rgba="0.96 0.97 0.99 1" '
                f'contype="0" conaffinity="0"/>'
            ),
        ]
    elif shape == "cone":
        # Heavy square base + smooth stacked tapering tiers + reflective white bands
        geoms = [
            (
                f'<geom name="{name}_base" type="box" pos="0 0 0.028" '
                f'size="0.24 0.24 0.028" rgba="0.14 0.16 0.20 1" '
                f'condim="3" contype="1" conaffinity="1"/>'
            ),
            (
                f'<geom name="{name}_tier0" type="cylinder" pos="0 0 0.095" '
                f'size="0.185 0.048" rgba="{rgb} 1" material="mat_gloss" '
                f'condim="3" contype="1" conaffinity="1"/>'
            ),
            (
                f'<geom name="{name}_tier1" type="cylinder" pos="0 0 0.175" '
                f'size="0.156 0.045" rgba="{rgb} 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_stripe1" type="cylinder" pos="0 0 0.255" '
                f'size="0.132 0.040" rgba="0.97 0.98 0.99 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_tier2" type="cylinder" pos="0 0 0.335" '
                f'size="0.108 0.045" rgba="{rgb} 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_stripe2" type="cylinder" pos="0 0 0.415" '
                f'size="0.086 0.038" rgba="0.97 0.98 0.99 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_tier3" type="cylinder" pos="0 0 0.490" '
                f'size="0.064 0.044" rgba="{rgb} 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_tip" type="sphere" pos="0 0 0.542" '
                f'size="0.048" rgba="{rgb} 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
        ]
    elif shape == "ball":
        geoms = [
            # Subtle dark plinth ring so ball looks grounded
            (
                f'<geom name="{name}_plinth" type="cylinder" pos="0 0 0.018" '
                f'size="0.185 0.018" rgba="0.15 0.19 0.24 1" contype="0" conaffinity="0"/>'
            ),
            # Smooth emerald sphere (collidable)
            (
                f'<geom name="{name}_body" type="sphere" pos="0 0 0.255" '
                f'size="0.240" rgba="{rgb} 1" material="mat_gloss" '
                f'condim="3" contype="1" conaffinity="1"/>'
            ),
            # Equatorial and tilted white/mint sports seam bands
            (
                f'<geom name="{name}_seam_eq" type="cylinder" pos="0 0 0.255" '
                f'size="0.246 0.022" rgba="0.92 0.99 0.95 1" contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_seam_mer" type="cylinder" pos="0 0 0.255" '
                f'euler="0 90 35" size="0.245 0.018" rgba="0.05 0.38 0.18 1" '
                f'contype="0" conaffinity="0"/>'
            ),
        ]
    elif shape == "toolbox":
        geoms = [
            # Main elongated toolbox body (collidable)
            (
                f'<geom name="{name}_body" type="box" pos="0 0 0.135" '
                f'size="0.265 0.155 0.135" rgba="{rgb} 1" material="mat_gloss" '
                f'condim="3" contype="1" conaffinity="1"/>'
            ),
            # Dark graphite overhanging lid
            (
                f'<geom name="{name}_lid" type="box" pos="0 0 0.285" '
                f'size="0.275 0.165 0.028" rgba="0.16 0.18 0.22 1" material="mat_metal" '
                f'contype="0" conaffinity="0"/>'
            ),
            # Accent top plate
            (
                f'<geom name="{name}_top_trim" type="box" pos="0 0 0.315" '
                f'size="0.23 0.12 0.009" rgba="{rgb} 1" material="mat_gloss" '
                f'contype="0" conaffinity="0"/>'
            ),
            # Arched top carry handle
            (
                f'<geom name="{name}_h_left" type="capsule" fromto="-0.115 0 0.31 -0.115 0 0.38" '
                f'size="0.020" rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_h_right" type="capsule" fromto="0.115 0 0.31 0.115 0 0.38" '
                f'size="0.020" rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_h_bar" type="capsule" fromto="-0.125 0 0.38 0.125 0 0.38" '
                f'size="0.023" rgba="0.86 0.89 0.94 1" material="mat_metal" '
                f'contype="0" conaffinity="0"/>'
            ),
            # Front and back metallic clasp latches
            (
                f'<geom name="{name}_latch_f1" type="box" pos="-0.13 -0.166 0.255" '
                f'size="0.026 0.012 0.042" rgba="0.84 0.88 0.92 1" material="mat_metal" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_latch_f2" type="box" pos="0.13 -0.166 0.255" '
                f'size="0.026 0.012 0.042" rgba="0.84 0.88 0.92 1" material="mat_metal" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_latch_b1" type="box" pos="-0.13 0.166 0.255" '
                f'size="0.026 0.012 0.042" rgba="0.84 0.88 0.92 1" material="mat_metal" '
                f'contype="0" conaffinity="0"/>'
            ),
            (
                f'<geom name="{name}_latch_b2" type="box" pos="0.13 0.166 0.255" '
                f'size="0.026 0.012 0.042" rgba="0.84 0.88 0.92 1" material="mat_metal" '
                f'contype="0" conaffinity="0"/>'
            ),
        ]
    else:
        geoms = [
            f'<geom name="{name}_body" type="cylinder" pos="0 0 0.2" '
            f'size="0.2 0.2" rgba="{rgb} 1" condim="3" contype="1" conaffinity="1"/>'
        ]

    geom_block = "\n      ".join(geoms)
    return f'    <body name="{name}" mocap="true" pos="0 0 -5.0">\n      {geom_block}\n    </body>'


def _build_room_props_xml() -> str:
    """Return visually rich static corner furnishings for the four rooms."""
    parts = [
        # NW — Optics Lab: sleek console + optical emitter column
        '    <geom name="prop_nw_console_body" type="box" pos="-3.45 3.62 0.34" '
        'size="0.42 0.24 0.34" rgba="0.23 0.29 0.38 1" material="mat_metal" '
        'contype="1" conaffinity="1"/>',
        '    <geom name="prop_nw_console_top" type="box" pos="-3.45 3.62 0.70" '
        'size="0.44 0.26 0.025" rgba="0.10 0.14 0.20 1" contype="0" conaffinity="0"/>',
        '    <geom name="prop_nw_console_screen" type="box" pos="-3.45 3.55 0.76" '
        'euler="-18 0 0" size="0.28 0.015 0.10" rgba="0.16 0.62 0.88 1" '
        'contype="0" conaffinity="0"/>',
        '    <geom name="prop_nw_column_body" type="box" pos="-3.62 2.75 0.38" '
        'size="0.18 0.18 0.38" rgba="0.28 0.35 0.46 1" material="mat_metal" '
        'contype="1" conaffinity="1"/>',
        '    <geom name="prop_nw_column_ring" type="cylinder" pos="-3.62 2.75 0.77" '
        'size="0.14 0.022" rgba="0.22 0.78 0.96 1" contype="0" conaffinity="0"/>',
        # NE — Storage Bay: tall rack + stacked neutral wooden/slate pallet
        '    <geom name="prop_ne_shelf_coll" type="box" pos="0.92 3.64 0.40" '
        'size="0.48 0.22 0.40" rgba="0.30 0.28 0.26 1" contype="1" conaffinity="1"/>',
        '    <geom name="prop_ne_shelf_bar1" type="box" pos="0.92 3.64 0.26" '
        'size="0.50 0.24 0.02" rgba="0.62 0.56 0.46 1" contype="0" conaffinity="0"/>',
        '    <geom name="prop_ne_shelf_bar2" type="box" pos="0.92 3.64 0.54" '
        'size="0.50 0.24 0.02" rgba="0.62 0.56 0.46 1" contype="0" conaffinity="0"/>',
        '    <geom name="prop_ne_shelf_cap" type="box" pos="0.92 3.64 0.80" '
        'size="0.50 0.24 0.02" rgba="0.22 0.24 0.28 1" contype="0" conaffinity="0"/>',
        '    <geom name="prop_ne_shelf_box" type="box" pos="0.78 3.62 0.65" '
        'size="0.14 0.14 0.10" rgba="0.74 0.66 0.52 1" contype="0" conaffinity="0"/>',
        '    <geom name="prop_ne_pallet" type="box" pos="3.55 3.52 0.10" '
        'size="0.30 0.30 0.10" rgba="0.56 0.46 0.34 1" contype="1" conaffinity="1"/>',
        '    <geom name="prop_ne_pallet_box" type="box" pos="3.55 3.52 0.28" '
        'size="0.22 0.22 0.09" rgba="0.72 0.67 0.59 1" contype="0" conaffinity="0"/>',
        # SW — Staging Zone: low staging pallet + bench + flat charging pad decal
        '    <geom name="prop_sw_rack" type="box" pos="-3.56 -3.48 0.16" '
        'size="0.28 0.34 0.16" rgba="0.28 0.32 0.38 1" contype="1" conaffinity="1"/>',
        '    <geom name="prop_sw_rack_top" type="box" pos="-3.56 -3.48 0.34" '
        'size="0.30 0.36 0.025" rgba="0.48 0.55 0.64 1" contype="0" conaffinity="0"/>',
        '    <geom name="prop_sw_bench" type="box" pos="-0.82 -3.66 0.16" '
        'size="0.44 0.20 0.16" rgba="0.33 0.38 0.45 1" contype="1" conaffinity="1"/>',
        '    <geom name="prop_sw_bench_trim" type="box" pos="-0.82 -3.66 0.32" '
        'size="0.46 0.22 0.02" rgba="0.88 0.52 0.16 1" contype="0" conaffinity="0"/>',
        '    <geom name="prop_sw_dock_pad" type="box" pos="-2.20 -2.20 0.004" '
        'size="0.38 0.38 0.004" rgba="0.18 0.25 0.34 0.90" contype="0" conaffinity="0"/>',
        '    <geom name="prop_sw_dock_ring" type="cylinder" pos="-2.20 -2.20 0.009" '
        'size="0.30 0.002" rgba="0.13 0.83 0.93 0.55" contype="0" conaffinity="0"/>',
        # SE — Workshop: workbench + red/slate rolling tool chest
        '    <geom name="prop_se_table_base" type="box" pos="3.62 -1.05 0.29" '
        'size="0.24 0.46 0.29" rgba="0.21 0.26 0.25 1" material="mat_metal" '
        'contype="1" conaffinity="1"/>',
        '    <geom name="prop_se_table_top" type="box" pos="3.62 -1.05 0.60" '
        'size="0.26 0.49 0.028" rgba="0.58 0.44 0.30 1" contype="0" conaffinity="0"/>',
        '    <geom name="prop_se_chest" type="box" pos="3.52 -3.50 0.24" '
        'size="0.30 0.28 0.24" rgba="0.24 0.31 0.30 1" material="mat_metal" '
        'contype="1" conaffinity="1"/>',
        '    <geom name="prop_se_chest_stripe" type="box" pos="3.52 -3.50 0.42" '
        'size="0.31 0.29 0.024" rgba="0.22 0.78 0.52 1" contype="0" conaffinity="0"/>',
    ]
    return "\n".join(parts)


def build_mjcf_xml(
    *,
    robot_accent_rgba: str = "0.13 0.83 0.93 1.0",
    target_marker: tuple[float, float] | None = None,
    offscreen_width: int = 640,
    offscreen_height: int = 540,
    include_room_props: bool = True,
) -> str:
    """Build complete procedural MJCF XML for the 8x8m 4-room robot arena."""
    off_w = max(int(offscreen_width), 640)
    off_h = max(int(offscreen_height), 540)

    # Walls with crisp dark-anodized architectural top caps and baseboards.
    wall_geoms: list[str] = []
    for name, cx, cy, hx, hy, height in _WALL_BOXES:
        wall_geoms.append(
            f'    <geom name="{name}" type="box" '
            f'pos="{_fmt(cx)} {_fmt(cy)} {_fmt(height * 0.5)}" '
            f'size="{_fmt(hx)} {_fmt(hy)} {_fmt(height * 0.5)}" '
            f'material="mat_wall" condim="3" contype="1" conaffinity="1"/>'
        )
        wall_geoms.append(
            f'    <geom name="{name}_cap" type="box" '
            f'pos="{_fmt(cx)} {_fmt(cy)} {_fmt(height + 0.022)}" '
            f'size="{_fmt(hx + 0.012)} {_fmt(hy + 0.012)} 0.022" '
            f'rgba="0.18 0.24 0.34 1" contype="0" conaffinity="0"/>'
        )
        wall_geoms.append(
            f'    <geom name="{name}_base" type="box" '
            f'pos="{_fmt(cx)} {_fmt(cy)} 0.045" '
            f'size="{_fmt(hx + 0.008)} {_fmt(hy + 0.008)} 0.045" '
            f'rgba="0.22 0.28 0.37 1" contype="0" conaffinity="0"/>'
        )
    wall_xml = "\n".join(wall_geoms)

    # Subtle doorway threshold plates linking adjacent quadrants.
    threshold_xml = "\n".join(
        [
            '    <geom name="thresh_n" type="box" pos="0.0 2.0 0.005" '
            'size="0.14 0.65 0.005" rgba="0.32 0.41 0.54 1" contype="0" conaffinity="0"/>',
            '    <geom name="thresh_n_accent" type="box" pos="0.0 2.0 0.011" '
            'size="0.035 0.62 0.002" rgba="0.22 0.83 0.93 0.85" contype="0" conaffinity="0"/>',
            '    <geom name="thresh_s" type="box" pos="0.0 -2.0 0.005" '
            'size="0.14 0.65 0.005" rgba="0.32 0.41 0.54 1" contype="0" conaffinity="0"/>',
            '    <geom name="thresh_s_accent" type="box" pos="0.0 -2.0 0.011" '
            'size="0.035 0.62 0.002" rgba="0.98 0.55 0.18 0.85" contype="0" conaffinity="0"/>',
            '    <geom name="thresh_w" type="box" pos="-2.0 0.0 0.005" '
            'size="0.65 0.14 0.005" rgba="0.32 0.41 0.54 1" contype="0" conaffinity="0"/>',
            '    <geom name="thresh_w_accent" type="box" pos="-2.0 0.0 0.011" '
            'size="0.62 0.035 0.002" rgba="0.38 0.66 0.98 0.85" contype="0" conaffinity="0"/>',
            '    <geom name="thresh_e" type="box" pos="2.0 0.0 0.005" '
            'size="0.65 0.14 0.005" rgba="0.32 0.41 0.54 1" contype="0" conaffinity="0"/>',
            '    <geom name="thresh_e_accent" type="box" pos="2.0 0.0 0.011" '
            'size="0.62 0.035 0.002" rgba="0.22 0.82 0.54 0.85" contype="0" conaffinity="0"/>',
        ]
    )

    # Optional glowing target pad for RL goal-navigation mode.
    target_xml = ""
    if target_marker is not None:
        tx, ty = float(target_marker[0]), float(target_marker[1])
        target_xml = (
            f'\n    <geom name="target_outer" type="cylinder" pos="{_fmt(tx)} {_fmt(ty)} 0.008" '
            f'size="0.72 0.004" rgba="0.98 0.80 0.12 0.28" contype="0" conaffinity="0"/>'
            f'\n    <geom name="target_ring" type="cylinder" pos="{_fmt(tx)} {_fmt(ty)} 0.011" '
            f'size="0.46 0.004" rgba="0.98 0.82 0.16 0.62" contype="0" conaffinity="0"/>'
            f'\n    <geom name="target_core" type="cylinder" pos="{_fmt(tx)} {_fmt(ty)} 0.015" '
            f'size="0.18 0.004" rgba="1.00 0.94 0.55 0.92" contype="0" conaffinity="0"/>'
        )

    props_xml = _build_room_props_xml() if include_room_props else ""
    objects_xml = "\n".join(_build_object_body_xml(n, s) for n, s in OBJECT_SPECS.items())

    # Elevated angled-3/4 overview camera oriented toward the arena center.
    # Position (-0.85, -6.95, 9.15) looking toward (0.0, 0.05, 0.25) shows all 4 rooms cleanly.
    return f"""<mujoco model="loci_multi_room_arena">
  <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.02" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <statistic center="0 0 0.4" extent="6.0"/>

  <visual>
    <global offwidth="{off_w}" offheight="{off_h}"/>
    <headlight ambient="0.30 0.33 0.38" diffuse="0.34 0.36 0.40" specular="0.18 0.20 0.24"/>
    <rgba fog="0.068 0.098 0.158 1" haze="0.068 0.098 0.158 1"/>
    <map fogstart="2.0" fogend="4.5" znear="0.008" zfar="12.0"/>
    <quality shadowsize="4096" offsamples="4"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient"
             rgb1="0.068 0.098 0.158" rgb2="0.125 0.168 0.245" width="256" height="256"/>

    <texture name="tex_nw" type="2d" builtin="checker"
             rgb1="0.26 0.34 0.45" rgb2="0.20 0.27 0.37" width="512" height="512"
             mark="edge" markrgb="0.16 0.22 0.30"/>
    <texture name="tex_ne" type="2d" builtin="checker"
             rgb1="0.37 0.33 0.27" rgb2="0.30 0.26 0.21" width="512" height="512"
             mark="edge" markrgb="0.23 0.20 0.16"/>
    <texture name="tex_sw" type="2d" builtin="checker"
             rgb1="0.29 0.28 0.39" rgb2="0.23 0.22 0.32" width="512" height="512"
             mark="edge" markrgb="0.18 0.17 0.26"/>
    <texture name="tex_se" type="2d" builtin="checker"
             rgb1="0.22 0.34 0.33" rgb2="0.17 0.27 0.26" width="512" height="512"
             mark="edge" markrgb="0.13 0.21 0.20"/>

    <material name="mat_floor_nw" texture="tex_nw" texrepeat="4 4"
              reflectance="0.05" shininess="0.28" specular="0.20"/>
    <material name="mat_floor_ne" texture="tex_ne" texrepeat="4 4"
              reflectance="0.04" shininess="0.24" specular="0.16"/>
    <material name="mat_floor_sw" texture="tex_sw" texrepeat="4 4"
              reflectance="0.05" shininess="0.26" specular="0.18"/>
    <material name="mat_floor_se" texture="tex_se" texrepeat="4 4"
              reflectance="0.04" shininess="0.26" specular="0.18"/>
    <material name="mat_wall" rgba="0.82 0.85 0.90 1" shininess="0.14" specular="0.12"/>
    <material name="mat_gloss" shininess="0.68" specular="0.48"/>
    <material name="mat_matte" shininess="0.18" specular="0.12"/>
    <material name="mat_metal" shininess="0.58" specular="0.60"/>
    <material name="mat_chassis" rgba="0.13 0.16 0.22 1" shininess="0.45" specular="0.38"/>
  </asset>

  <worldbody>
    <!-- Studio 3-point lighting: overhead key, warm fill, cool rim -->
    <light name="key_light" pos="2.8 -3.4 9.5" dir="-0.22 0.28 -0.93"
           diffuse="0.88 0.88 0.86" specular="0.38 0.39 0.40" castshadow="true"
           directional="true"/>
    <light name="fill_warm" pos="-5.5 -2.5 5.8" dir="0.62 0.25 -0.74"
           diffuse="0.36 0.34 0.32" specular="0.12 0.10 0.09" castshadow="false"/>
    <light name="rim_cool" pos="0.0 6.8 6.0" dir="0.0 -0.72 -0.69"
           diffuse="0.30 0.38 0.50" specular="0.18 0.22 0.30" castshadow="false"/>

    <!-- Elevated angled-3/4 overview camera showing full 8x8m 4-room arena -->
    <camera name="overview" pos="0.00 -7.25 8.50"
            xyaxes="1.0000 0.0000 0.0000 0.0000 0.7616 0.6481" fovy="46"/>

    <!-- Deep slate exterior plinth below arena diorama (strictly below floor z=0) -->
    <geom name="exterior_deck" type="plane" pos="0 0 -0.040" size="48 48 0.1"
          rgba="0.058 0.084 0.136 1" contype="0" conaffinity="0"/>
    <geom name="arena_plinth" type="box" pos="0 0 -0.022" size="4.38 4.38 0.012"
          rgba="0.12 0.16 0.24 1" contype="0" conaffinity="0"/>

    <!-- Quadrant floors (distinct textures per room, top strictly at z=0.000) -->
    <geom name="floor_nw" type="box" pos="-2.0 2.0 -0.004" size="2.0 2.0 0.004"
          material="mat_floor_nw" contype="0" conaffinity="0"/>
    <geom name="floor_ne" type="box" pos="2.0 2.0 -0.004" size="2.0 2.0 0.004"
          material="mat_floor_ne" contype="0" conaffinity="0"/>
    <geom name="floor_sw" type="box" pos="-2.0 -2.0 -0.004" size="2.0 2.0 0.004"
          material="mat_floor_sw" contype="0" conaffinity="0"/>
    <geom name="floor_se" type="box" pos="2.0 -2.0 -0.004" size="2.0 2.0 0.004"
          material="mat_floor_se" contype="0" conaffinity="0"/>

{threshold_xml}
{wall_xml}
{props_xml}{target_xml}

    <!-- Semantic objects (mocap bodies moved via data.mocap_pos; hidden at z=-5.0) -->
{objects_xml}

    <!-- Planar differential-drive mobile robot (world origin so qpos == world x, y, yaw) -->
    <body name="robot" pos="0 0 0">
      <joint name="robot_x" type="slide" axis="1 0 0" damping="14.0"/>
      <joint name="robot_y" type="slide" axis="0 1 0" damping="14.0"/>
      <joint name="robot_yaw" type="hinge" axis="0 0 1" damping="2.8"/>

      <!-- Solid cylindrical bumper (clears floor so ncon strictly counts walls/props/objects) -->
      <geom name="robot_bumper" type="cylinder" pos="0 0 0.125" size="{_fmt(ROBOT_RADIUS)} 0.092"
            material="mat_chassis" density="280" condim="3" contype="1" conaffinity="1"/>

      <!-- Glowing accent ring & forward direction chevron -->
      <geom name="robot_accent_ring" type="cylinder" pos="0 0 0.145"
            size="{_fmt(ROBOT_RADIUS + 0.008)} 0.018" rgba="{robot_accent_rgba}"
            material="mat_gloss" contype="0" conaffinity="0"/>
      <geom name="robot_top_deck" type="cylinder" pos="0 0 0.215" size="0.185 0.016"
            rgba="0.19 0.23 0.30 1" material="mat_metal" contype="0" conaffinity="0"/>
      <geom name="robot_front_bar" type="box" pos="0.145 0 0.228" size="0.042 0.088 0.010"
            rgba="{robot_accent_rgba}" material="mat_gloss" contype="0" conaffinity="0"/>
      <geom name="robot_front_nose" type="box" pos="0.198 0 0.130" size="0.022 0.048 0.032"
            rgba="{robot_accent_rgba}" contype="0" conaffinity="0"/>

      <!-- Lidar puck & status beacon -->
      <geom name="robot_lidar_base" type="cylinder" pos="-0.03 0 0.246" size="0.068 0.018"
            rgba="0.10 0.12 0.16 1" material="mat_metal" contype="0" conaffinity="0"/>
      <geom name="robot_lidar_ring" type="cylinder" pos="-0.03 0 0.266" size="0.056 0.010"
            rgba="{robot_accent_rgba}" material="mat_gloss" contype="0" conaffinity="0"/>
      <geom name="robot_beacon" type="sphere" pos="-0.125 0 0.252" size="0.026"
            rgba="{robot_accent_rgba}" material="mat_gloss" contype="0" conaffinity="0"/>

      <!-- Camera mast & lens housing -->
      <geom name="robot_cam_mast" type="box" pos="0.075 0 0.295" size="0.024 0.028 0.072"
            rgba="0.16 0.20 0.26 1" material="mat_metal" contype="0" conaffinity="0"/>
      <geom name="robot_cam_head" type="box" pos="0.092 0 0.365" size="0.034 0.062 0.028"
            rgba="0.11 0.14 0.19 1" material="mat_metal" contype="0" conaffinity="0"/>
      <geom name="robot_cam_lens" type="cylinder" pos="0.126 0 0.365" euler="0 90 0"
            size="0.018 0.010" rgba="0.06 0.10 0.16 1" material="mat_gloss"
            contype="0" conaffinity="0"/>

      <!-- Passive front/rear casters -->
      <geom name="robot_caster_f" type="sphere" pos="0.14 0 0.030" size="0.026"
            rgba="0.34 0.38 0.44 1" contype="0" conaffinity="0"/>
      <geom name="robot_caster_r" type="sphere" pos="-0.14 0 0.030" size="0.026"
            rgba="0.34 0.38 0.44 1" contype="0" conaffinity="0"/>

      <!-- Spinning left and right differential drive wheels -->
      <body name="wheel_left" pos="0 0.205 0.068">
        <joint name="wheel_left_joint" type="hinge" axis="0 1 0" damping="0.1"/>
        <geom name="wheel_left_tire" type="cylinder" euler="90 0 0" size="0.068 0.024"
              rgba="0.09 0.10 0.13 1" contype="0" conaffinity="0"/>
        <geom name="wheel_left_hub" type="cylinder" euler="90 0 0" pos="0 0.025 0"
              size="0.036 0.005" rgba="{robot_accent_rgba}" contype="0" conaffinity="0"/>
      </body>
      <body name="wheel_right" pos="0 -0.205 0.068">
        <joint name="wheel_right_joint" type="hinge" axis="0 1 0" damping="0.1"/>
        <geom name="wheel_right_tire" type="cylinder" euler="90 0 0" size="0.068 0.024"
              rgba="0.09 0.10 0.13 1" contype="0" conaffinity="0"/>
        <geom name="wheel_right_hub" type="cylinder" euler="90 0 0" pos="0 -0.025 0"
              size="0.036 0.005" rgba="{robot_accent_rgba}" contype="0" conaffinity="0"/>
      </body>

      <!-- First-person robot camera pitched 8 deg downward for crisp floor+object framing -->
      <camera name="robot_pov" pos="0.145 0 0.365"
              xyaxes="0 -1 0 0.1392 0 0.9903" fovy="68"/>
    </body>
  </worldbody>

  <actuator>
    <velocity name="act_vx" joint="robot_x" kv="95" forcerange="-180 180"/>
    <velocity name="act_vy" joint="robot_y" kv="95" forcerange="-180 180"/>
    <velocity name="act_wz" joint="robot_yaw" kv="22" forcerange="-60 60"/>
  </actuator>
</mujoco>
"""
