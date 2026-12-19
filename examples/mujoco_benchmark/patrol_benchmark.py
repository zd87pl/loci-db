"""Benchmark B: 4D spatial memory and novelty-gated change detection patrol.

Compares:
1. Stateless / Always-Call-VLM Baseline: invokes the simulated VLM/oracle
   (real MuJoCo camera frustum + ``mj_ray`` occlusion check) on every
   observation sample and performs a blind doorway-patrol search for
   "where was object X last seen?" queries.
2. LOCI-Augmented Robot: backed by a real ``LociSpatialMemory`` using
   ``LocalLociClient`` + ``PredictThenRetrieve``. Each pass queries strictly
   prior passes via ``time_window_ms`` and tight ``spatial_search_radius``,
   skips the VLM whenever ``prediction_novelty < novelty_threshold``, and
   answers object-recall queries via 4D memory + ``plan_grid_path``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from examples.mujoco_benchmark.embeddings import LociSpatialMemory
from examples.mujoco_benchmark.env import EnvConfig, MultiRoomRobotEnv
from examples.mujoco_benchmark.scene import (
    OBJECT_SPECS,
    PATROL_CHANGES,
    PATROL_LAYOUTS,
    PATROL_WAYPOINTS,
    plan_grid_path,
    room_for_xy,
)

BASELINE_ACCENT_RGBA = "0.98 0.45 0.09 1.0"  # Coral / amber
LOCI_ACCENT_RGBA = "0.13 0.83 0.93 1.0"  # Cyan / teal

_EPOCH_SIZE_MS = 10_000
_PASS_GAP_MS = 20_000
_STEP_DT_MS = 240
_VLM_MAX_DIST = 2.8
# 4:3 camera with fovy=68 deg spans 2*atan(tan(34 deg) * 4/3) = 83.9 deg horizontally.
_VLM_FOV_DEG = 82.0
_ROBOT_CAMERA_Z = 0.34


@dataclass(slots=True)
class PatrolConfig:
    """Configuration for the multi-pass patrol and 4D recall benchmark."""

    novelty_threshold: float = 0.040
    spatial_radius: float = 0.08
    pov_width: int = 160
    pov_height: int = 120
    overview_width: int = 640
    overview_height: int = 540
    sample_interval: int = 1
    passes: tuple[int, ...] = (1, 2, 3)
    record_video_data: bool = True
    recall_targets: tuple[str, ...] = (
        "red_mug",
        "blue_crate",
        "orange_cone",
        "green_ball",
        "yellow_toolbox",
    )


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _heading_toward(src: tuple[float, float], dst: tuple[float, float]) -> float:
    return math.atan2(dst[1] - src[1], dst[0] - src[0])


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _prf1(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _compute_drive_command(
    pose_xy: tuple[float, float],
    yaw: float,
    target_xy: tuple[float, float],
    *,
    max_v: float,
    max_w: float,
) -> tuple[float, float]:
    """Smooth proportional differential-drive controller toward a waypoint."""
    dx = target_xy[0] - pose_xy[0]
    dy = target_xy[1] - pose_xy[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return 0.0, 0.0
    yaw_err = _wrap_angle(math.atan2(dy, dx) - yaw)
    w = float(np.clip(2.8 * yaw_err, -max_w, max_w))
    if abs(yaw_err) > 0.72:
        return 0.0, w
    align = max(0.22, math.cos(yaw_err))
    dist_scale = min(1.0, max(0.45, dist / 0.55))
    v = float(max_v * align * dist_scale)
    return v, w


def _is_point_in_camera_frustum(
    env: MultiRoomRobotEnv,
    point_xy: tuple[float, float],
    *,
    target_z: float = 0.22,
    max_dist: float = _VLM_MAX_DIST,
    fov_deg: float = _VLM_FOV_DEG,
) -> bool:
    """Check whether a world point (e.g. vacated object slot) is in camera LOS.

    Used strictly post-hoc for ground-truth step-level evaluation metrics —
    never fed into LOCI novelty gating or VLM calls.
    """
    rx, ry, rz, yaw = env.get_pose()
    cam_z = max(rz, _ROBOT_CAMERA_Z)
    model = getattr(env, "model", None)
    data = getattr(env, "data", None)
    if model is None or data is None:
        return True

    # Align with MultiRoomRobotEnv.visible_objects() camera frame & robot body.
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "robot_pov")
    if cam_id >= 0:
        cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
        cam_mat = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        cam_fwd = -cam_mat[:, 2]
        cam_fwd_xy = np.array([cam_fwd[0], cam_fwd[1]], dtype=np.float64)
        fwd_norm = float(np.linalg.norm(cam_fwd_xy))
        if fwd_norm < 1e-9:
            return False
        cam_fwd_xy /= fwd_norm
    else:
        cam_pos = np.array([rx, ry, cam_z], dtype=np.float64)
        cam_fwd_xy = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)

    dx_c = point_xy[0] - float(cam_pos[0])
    dy_c = point_xy[1] - float(cam_pos[1])
    dist_xy_c = math.hypot(dx_c, dy_c)
    if dist_xy_c < 0.12 or dist_xy_c > max_dist:
        return False
    cos_ang = (dx_c * float(cam_fwd_xy[0]) + dy_c * float(cam_fwd_xy[1])) / dist_xy_c
    if cos_ang < math.cos(math.radians(fov_deg * 0.5)):
        return False

    dz_c = target_z - float(cam_pos[2])
    dist_3d_c = math.sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c)
    if dist_3d_c < 1e-6:
        return False
    vec = np.array([dx_c / dist_3d_c, dy_c / dist_3d_c, dz_c / dist_3d_c], dtype=np.float64)
    geomid = np.array([-1], dtype=np.int32)
    robot_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot")
    bodyexclude = int(robot_body_id) if robot_body_id >= 0 else -1
    hit_dist = float(
        mujoco.mj_ray(
            model,
            data,
            cam_pos,
            vec,
            None,
            1,
            bodyexclude,
            geomid,
        )
    )
    if hit_dist < 0.0:
        return True
    if hit_dist >= dist_3d_c - 0.30:
        return True
    hit_gid = int(geomid[0])
    if hit_gid >= 0:
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, hit_gid) or ""
        if "floor" in geom_name or "threshold" in geom_name:
            return True
    return False


def _gt_change_visible(
    env: MultiRoomRobotEnv,
    changes: Sequence[dict[str, Any]],
    visible_now: Sequence[str],
) -> bool:
    """Return True if any changed object or vacated slot is inside camera LOS."""
    visible_set = set(visible_now)
    for ch in changes:
        obj = str(ch["object"])
        event = str(ch["event"])
        if event in {"added", "moved"} and obj in visible_set:
            return True
        if event in {"removed", "moved"} and ch.get("from_pos") is not None:
            from_pos = tuple(float(v) for v in ch["from_pos"])
            spec = OBJECT_SPECS.get(obj, {})
            height = float(spec.get("height", 0.36))
            if _is_point_in_camera_frustum(
                env,
                (from_pos[0], from_pos[1]),
                target_z=max(0.16, height * 0.5),
            ):
                return True
    return False


def _best_prior_match(
    pose: tuple[float, float, float, float],
    matches: Sequence[Any],
    *,
    max_xy_dist: float = 0.75,
    max_yaw_deg: float = 28.0,
) -> Any | None:
    """Pick the closest prior observation in (x, y, yaw) for local diffing."""
    rx, ry, _rz, ryaw = pose
    best = None
    best_score = float("inf")
    max_yaw_rad = math.radians(max_yaw_deg)
    for state in matches:
        meta = state.metadata or {}
        if not meta.get("vlm_called", False):
            continue
        mpose = meta.get("pose")
        if mpose is None or len(mpose) < 4:
            continue
        d_xy = math.hypot(float(mpose[0]) - rx, float(mpose[1]) - ry)
        d_yaw = abs(_wrap_angle(float(mpose[3]) - ryaw))
        if d_xy > max_xy_dist or d_yaw > max_yaw_rad:
            continue
        score = d_xy + 0.8 * d_yaw
        if score < best_score:
            best_score = score
            best = state
    return best


def _estimate_object_marker_pos(
    pose: tuple[float, float, float, float],
    room: str,
    *,
    distance: float = 1.0,
) -> list[float]:
    """Project a marker ahead of the robot without reading ground-truth coords."""
    rx, ry, _rz, yaw = pose
    px = float(np.clip(rx + distance * math.cos(yaw), -3.6, 3.6))
    py = float(np.clip(ry + distance * math.sin(yaw), -3.6, 3.6))
    if room_for_xy(px, py) != room:
        px, py = rx, ry
    return [round(px, 3), round(py, 3)]


def _normalize_gt_event(ch: dict[str, Any]) -> dict[str, Any]:
    return {
        "object": str(ch["object"]),
        "event": str(ch["event"]),
        "from_room": ch.get("from_room"),
        "to_room": ch.get("to_room"),
        "from_pos": list(ch["from_pos"]) if ch.get("from_pos") is not None else None,
        "to_pos": list(ch["to_pos"]) if ch.get("to_pos") is not None else None,
    }


def _reconcile_pass_events(
    prior_object_state: dict[str, dict[str, Any]],
    seen_in_pass: dict[str, dict[str, Any]],
    missing_evidence: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Infer object-level {added, removed, moved} events strictly from VLM + memory."""
    events: list[dict[str, Any]] = []
    all_objs = sorted(set(prior_object_state) | set(seen_in_pass) | set(missing_evidence))
    for obj in all_objs:
        prior = prior_object_state.get(obj)
        seen = seen_in_pass.get(obj)
        missing = missing_evidence.get(obj)

        if seen is not None:
            new_room = str(seen["room"])
            new_pos = list(seen["pos"])
            if prior is None:
                events.append(
                    {
                        "object": obj,
                        "event": "added",
                        "from_room": None,
                        "to_room": new_room,
                        "from_pos": None,
                        "to_pos": new_pos,
                    }
                )
            elif new_room != str(prior["room"]):
                events.append(
                    {
                        "object": obj,
                        "event": "moved",
                        "from_room": str(prior["room"]),
                        "to_room": new_room,
                        "from_pos": list(prior["pos"]),
                        "to_pos": new_pos,
                    }
                )
        elif prior is not None and missing is not None and int(missing["count"]) >= 1:
            events.append(
                {
                    "object": obj,
                    "event": "removed",
                    "from_room": str(prior["room"]),
                    "to_room": None,
                    "from_pos": list(prior["pos"]),
                    "to_pos": None,
                }
            )
    return events


def _score_event_level(
    detected_by_pass: dict[int, list[dict[str, Any]]],
    gt_by_pass: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compare detected object-level events against PATROL_CHANGES."""
    tp = fp = fn = 0
    for pass_id in sorted(gt_by_pass):
        gt_keys = {
            (str(e["object"]), str(e["event"]), e.get("from_room"), e.get("to_room"))
            for e in gt_by_pass[pass_id]
        }
        pred_keys = {
            (str(e["object"]), str(e["event"]), e.get("from_room"), e.get("to_room"))
            for e in detected_by_pass.get(pass_id, [])
        }
        tp += len(gt_keys & pred_keys)
        fp += len(pred_keys - gt_keys)
        fn += len(gt_keys - pred_keys)
    return _prf1(tp, fp, fn)


def _advance_blind_patrol(
    env: MultiRoomRobotEnv,
    waypoints: Sequence[tuple[float, float]],
    wp_idx: int,
    *,
    max_v: float,
    max_w: float,
    arrival_tol: float = 0.36,
) -> tuple[dict[str, Any], int]:
    """Take one step following the blind doorway-patrol waypoint loop."""
    rx, ry, _rz, yaw = env.get_pose()
    target = waypoints[wp_idx % len(waypoints)]
    if math.hypot(target[0] - rx, target[1] - ry) < arrival_tol:
        wp_idx = (wp_idx + 1) % len(waypoints)
        target = waypoints[wp_idx]
    v, w = _compute_drive_command((rx, ry), yaw, target, max_v=max_v, max_w=max_w)
    info = env.drive_velocity(v, w)
    return info, wp_idx


def _advance_guided_path(
    env: MultiRoomRobotEnv,
    path: Sequence[tuple[float, float]],
    path_idx: int,
    final_yaw: float | None,
    *,
    max_v: float,
    max_w: float,
    arrival_tol: float = 0.34,
) -> tuple[dict[str, Any], int, bool]:
    """Take one step along a planned shortest path (plus optional final yaw turn)."""
    rx, ry, _rz, yaw = env.get_pose()
    while path_idx < len(path) - 1:
        px, py = path[path_idx]
        if math.hypot(px - rx, py - ry) < arrival_tol:
            path_idx += 1
        else:
            break

    goal = path[path_idx]
    if path_idx >= len(path) - 1 and math.hypot(goal[0] - rx, goal[1] - ry) < arrival_tol:
        if final_yaw is None:
            return env.drive_velocity(0.0, 0.0), path_idx, True
        yaw_err = _wrap_angle(final_yaw - yaw)
        if abs(yaw_err) < 0.14:
            return env.drive_velocity(0.0, 0.0), path_idx, True
        w = float(np.clip(2.8 * yaw_err, -max_w, max_w))
        return env.drive_velocity(0.0, w), path_idx, False

    v, w = _compute_drive_command((rx, ry), yaw, goal, max_v=max_v, max_w=max_w)
    info = env.drive_velocity(v, w)
    return info, path_idx, False


def _run_recall_episode(
    env_base: MultiRoomRobotEnv,
    env_loci: MultiRoomRobotEnv,
    *,
    target_obj: str,
    layout: dict[str, tuple[float, float] | None],
    recalled_pos: tuple[float, float] | None,
    recalled_yaw: float | None,
    start_pos: tuple[float, float],
    start_yaw: float,
    max_v: float,
    max_w: float,
    max_steps: int,
    record_frames: bool,
    overview_w: int,
    overview_h: int,
    pov_w: int,
    pov_h: int,
    target_pos: tuple[float, float],
) -> tuple[int, int, list[dict[str, Any]], list[list[float]]]:
    """Run Baseline blind search vs LOCI planned-path navigation for one query."""
    loop_wps = list(PATROL_WAYPOINTS[1:]) + [PATROL_WAYPOINTS[0]]
    env_base.reset(
        options={
            "spawn_pos": start_pos,
            "spawn_yaw": start_yaw,
            "layout": layout,
            "jitter": False,
        }
    )
    env_loci.reset(
        options={
            "spawn_pos": start_pos,
            "spawn_yaw": start_yaw,
            "layout": layout,
            "jitter": False,
        }
    )

    if recalled_pos is not None:
        path = plan_grid_path(start_pos, recalled_pos, resolution=0.25, margin=0.28)
        if not path:
            path = [start_pos, recalled_pos]
    else:
        path = list(loop_wps)
    path_json = [[round(float(x), 3), round(float(y), 3)] for x, y in path]

    baseline_found = target_obj in env_base.visible_objects(
        max_dist=_VLM_MAX_DIST, fov_deg=_VLM_FOV_DEG
    )
    loci_arrived = target_obj in env_loci.visible_objects(
        max_dist=_VLM_MAX_DIST, fov_deg=_VLM_FOV_DEG
    )
    baseline_steps = 0
    loci_steps = 0
    base_wp_idx = 0
    loci_wp_idx = 0
    loci_path_idx = 0
    loci_goal_done = False

    frames: list[dict[str, Any]] = []

    def _capture(phase_label: str) -> None:
        frames.append(
            {
                "overview_baseline": env_base.render_overview(overview_w, overview_h),
                "overview_loci": env_loci.render_overview(overview_w, overview_h),
                "pov_baseline": env_base.render_pov(pov_w, pov_h),
                "pov_loci": env_loci.render_pov(pov_w, pov_h),
                "target_object": target_obj,
                "recalled_pos": list(recalled_pos) if recalled_pos is not None else None,
                "target_pos": [round(float(target_pos[0]), 3), round(float(target_pos[1]), 3)],
                "path_loci": path_json,
                "baseline_steps": int(baseline_steps),
                "loci_steps": int(loci_steps),
                "loci_arrived": bool(loci_arrived),
                "baseline_found": bool(baseline_found),
                "phase_label": phase_label,
            }
        )

    if record_frames:
        _capture("QUERY 4D MEMORY → PLAN PATH")

    for _step in range(1, max_steps + 1):
        if baseline_found and loci_arrived:
            break

        if not baseline_found:
            _, base_wp_idx = _advance_blind_patrol(
                env_base, loop_wps, base_wp_idx, max_v=max_v, max_w=max_w
            )
            baseline_steps += 1
            if target_obj in env_base.visible_objects(max_dist=_VLM_MAX_DIST, fov_deg=_VLM_FOV_DEG):
                baseline_found = True

        if not loci_arrived:
            if recalled_pos is not None and not loci_goal_done:
                _, loci_path_idx, loci_goal_done = _advance_guided_path(
                    env_loci,
                    path,
                    loci_path_idx,
                    recalled_yaw,
                    max_v=max_v,
                    max_w=max_w,
                )
            elif recalled_pos is not None:
                # If the recalled viewpoint didn't spot the object yet, scan gently.
                env_loci.drive_velocity(0.0, max_w * 0.85)
            else:
                _, loci_wp_idx = _advance_blind_patrol(
                    env_loci, loop_wps, loci_wp_idx, max_v=max_v, max_w=max_w
                )
            loci_steps += 1
            if target_obj in env_loci.visible_objects(max_dist=_VLM_MAX_DIST, fov_deg=_VLM_FOV_DEG):
                loci_arrived = True

        if record_frames:
            if loci_arrived and not baseline_found:
                label = f"LOCI ARRIVED ({loci_steps} steps) · BASELINE SEARCHING"
            elif loci_arrived and baseline_found:
                label = f"BOTH FOUND · {baseline_steps - loci_steps} STEPS SAVED"
            else:
                label = f"DIRECT RECALL RACE → {target_obj.upper()}"
            _capture(label)

    # Brief hold on arrival frame when recording video.
    if record_frames and frames:
        final_label = f"RECALL COMPLETE · LOCI {loci_steps} vs BASELINE {baseline_steps} STEPS"
        for _ in range(4):
            dup = dict(frames[-1])
            dup["phase_label"] = final_label
            frames.append(dup)

    return baseline_steps, loci_steps, frames, path_json


def _measure_nav_steps(
    env: MultiRoomRobotEnv,
    *,
    target_obj: str,
    layout: dict[str, tuple[float, float] | None],
    recalled_pos: tuple[float, float] | None,
    recalled_yaw: float | None,
    start_pos: tuple[float, float],
    start_yaw: float,
    max_v: float,
    max_w: float,
    max_steps: int,
    use_loci_path: bool,
) -> int:
    """Measure steps until ``target_obj`` enters real camera LOS."""
    loop_wps = list(PATROL_WAYPOINTS[1:]) + [PATROL_WAYPOINTS[0]]
    env.reset(
        options={
            "spawn_pos": start_pos,
            "spawn_yaw": start_yaw,
            "layout": layout,
            "jitter": False,
        }
    )
    if target_obj in env.visible_objects(max_dist=_VLM_MAX_DIST, fov_deg=_VLM_FOV_DEG):
        return 0

    path = (
        plan_grid_path(start_pos, recalled_pos, resolution=0.25, margin=0.28)
        if (use_loci_path and recalled_pos is not None)
        else []
    )
    if use_loci_path and recalled_pos is not None and not path:
        path = [start_pos, recalled_pos]

    wp_idx = 0
    path_idx = 0
    goal_done = False
    for step in range(1, max_steps + 1):
        if use_loci_path and recalled_pos is not None:
            if not goal_done:
                _, path_idx, goal_done = _advance_guided_path(
                    env,
                    path,
                    path_idx,
                    recalled_yaw,
                    max_v=max_v,
                    max_w=max_w,
                )
            else:
                env.drive_velocity(0.0, max_w * 0.85)
        else:
            _, wp_idx = _advance_blind_patrol(env, loop_wps, wp_idx, max_v=max_v, max_w=max_w)
        if target_obj in env.visible_objects(max_dist=_VLM_MAX_DIST, fov_deg=_VLM_FOV_DEG):
            return step
    return max_steps


def _build_prior_object_state(
    memory: LociSpatialMemory,
    *,
    before_ms: int,
    candidate_objects: Sequence[str],
    removed_objects: set[str],
) -> dict[str, dict[str, Any]]:
    """Reconstruct latest known room/pose for each object strictly from LOCI memory."""
    prior_state: dict[str, dict[str, Any]] = {}
    for obj in candidate_objects:
        if obj in removed_objects:
            continue
        res = memory.recall_object(obj, before_ms=before_ms, limit=64)
        if res is None:
            continue
        px, py, _pz = res.pose_xyz
        prior_state[obj] = {
            "room": res.room,
            "pos": [round(float(px), 3), round(float(py), 3)],
            "timestamp_ms": int(res.timestamp_ms),
            "state_id": res.state_id,
        }
    return prior_state


def _select_keyframe_index(patrol_frames: Sequence[dict[str, Any]]) -> int:
    """Select the most dramatic novelty spike frame with a visible change event."""
    if not patrol_frames:
        return 0
    best_vis_event = -1
    best_vis_score = -1.0
    best_with_event = -1
    best_event_score = -1.0
    best_spike = -1
    best_spike_score = -1.0
    for idx, frame in enumerate(patrol_frames):
        nov = float(frame.get("novelty", 0.0))
        if frame.get("novelty_spike") and frame.get("active_event"):
            if nov > best_event_score:
                best_event_score = nov
                best_with_event = idx
            if frame.get("_has_visible_change") and nov > best_vis_score:
                best_vis_score = nov
                best_vis_event = idx
        if frame.get("novelty_spike") and nov > best_spike_score:
            best_spike_score = nov
            best_spike = idx
    if best_vis_event >= 0:
        return best_vis_event
    if best_with_event >= 0:
        return best_with_event
    if best_spike >= 0:
        return best_spike
    return int(np.argmax([float(f.get("novelty", 0.0)) for f in patrol_frames]))


def run_patrol_benchmark(
    config: PatrolConfig | None = None,
    *,
    quick: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run Benchmark B: multi-pass novelty-gated patrol + 4D object recall.

    Returns ``(results_dict, video_bundle_or_none)``.
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else PatrolConfig()
    if quick:
        sample_interval = max(cfg.sample_interval, 2)
        overview_w = min(cfg.overview_width, 480)
        overview_h = min(cfg.overview_height, 405)
        max_patrol_steps = 260
        max_recall_steps = 170
        patrol_max_v = 1.65
        patrol_max_w = 2.6
    else:
        sample_interval = cfg.sample_interval
        overview_w = cfg.overview_width
        overview_h = cfg.overview_height
        max_patrol_steps = 360
        max_recall_steps = 220
        patrol_max_v = 1.65
        patrol_max_w = 2.6

    env_loci = MultiRoomRobotEnv(
        EnvConfig(
            pov_width=cfg.pov_width,
            pov_height=cfg.pov_height,
            overview_width=overview_w,
            overview_height=overview_h,
            robot_accent_rgba=LOCI_ACCENT_RGBA,
            forward_speed=patrol_max_v,
            turn_rate=patrol_max_w,
        )
    )
    env_base = MultiRoomRobotEnv(
        EnvConfig(
            pov_width=cfg.pov_width,
            pov_height=cfg.pov_height,
            overview_width=overview_w,
            overview_height=overview_h,
            robot_accent_rgba=BASELINE_ACCENT_RGBA,
            forward_speed=patrol_max_v,
            turn_rate=patrol_max_w,
        )
    )

    memory = LociSpatialMemory(
        epoch_size_ms=_EPOCH_SIZE_MS,
        spatial_resolution=4,
        use_calibrator=False,
        decay_lambda=0.0,
    )

    start_pos = tuple(PATROL_WAYPOINTS[0])
    start_yaw = _heading_toward(PATROL_WAYPOINTS[0], PATROL_WAYPOINTS[1])
    loop_wps = list(PATROL_WAYPOINTS[1:]) + [PATROL_WAYPOINTS[0]]
    all_object_names = tuple(OBJECT_SPECS.keys())

    passes_out: list[dict[str, Any]] = []
    pass_end_ms: dict[int, int] = {}
    detected_by_pass: dict[int, list[dict[str, Any]]] = {}
    gt_by_pass: dict[int, list[dict[str, Any]]] = {}
    step_tp = step_fp = step_fn = 0

    patrol_frames: list[dict[str, Any]] = []
    removed_objects: set[str] = set()
    prev_pass_end_ms = 0
    cursor_ms = 1_000

    try:
        for pass_id in cfg.passes:
            layout = PATROL_LAYOUTS[pass_id]
            gt_changes_raw = list(PATROL_CHANGES.get(pass_id, []))
            gt_changes = [_normalize_gt_event(ch) for ch in gt_changes_raw]
            if pass_id >= 2:
                gt_by_pass[pass_id] = gt_changes

            pass_start_ms = cursor_ms
            # Strict temporal window: ONLY prior passes (empty for Pass 1).
            prior_window: tuple[int, int] = (0, max(0, prev_pass_end_ms))

            prior_object_state: dict[str, dict[str, Any]] = {}
            if pass_id >= 2 and prev_pass_end_ms > 0:
                prior_object_state = _build_prior_object_state(
                    memory,
                    before_ms=prev_pass_end_ms,
                    candidate_objects=all_object_names,
                    removed_objects=removed_objects,
                )

            env_loci.reset(
                options={
                    "spawn_pos": start_pos,
                    "spawn_yaw": start_yaw,
                    "layout": layout,
                    "jitter": False,
                }
            )
            record_this_pass = cfg.record_video_data and (pass_id == 2)
            if record_this_pass:
                env_base.reset(
                    options={
                        "spawn_pos": start_pos,
                        "spawn_yaw": start_yaw,
                        "layout": layout,
                        "jitter": False,
                    }
                )

            wp_idx = 0
            observations: list[dict[str, Any]] = []
            novelties: list[float] = []
            vlm_calls_base = 0
            vlm_calls_loci = 0
            novelty_spikes = 0

            seen_in_pass: dict[str, dict[str, Any]] = {}
            missing_evidence: dict[str, dict[str, Any]] = {}
            live_events_emitted: set[str] = set()
            live_markers: list[dict[str, Any]] = []
            last_novelty = 0.0
            last_spike = False
            last_vlm_loci = False
            last_active_event: str | None = None
            last_visible_loci: list[str] = []
            last_coverage = 0.0

            total_steps = 0
            for step_idx in range(max_patrol_steps):
                total_steps = step_idx + 1
                timestamp_ms = pass_start_ms + step_idx * _STEP_DT_MS
                pose = env_loci.get_pose()
                rx, ry, _rz, yaw = pose
                room = room_for_xy(rx, ry)

                is_sample = (step_idx % sample_interval) == 0
                if is_sample:
                    pov_loci = env_loci.render_pov(cfg.pov_width, cfg.pov_height)
                    lidar = env_loci.get_lidar()

                    # First query LOCI strictly against prior passes WITHOUT storing,
                    # so Pass 2/3 only persist observations where the VLM actually runs.
                    query_rec = memory.observe_and_store(
                        pose=pose,
                        rgb=pov_loci,
                        ray_ranges=lidar,
                        timestamp_ms=timestamp_ms,
                        scene_id=f"patrol_pass_{pass_id}",
                        scale_level="frame",
                        metadata={"room": room, "pass_id": pass_id, "pose": list(pose)},
                        query_novelty=True,
                        search_time_window_ms=prior_window,
                        spatial_radius=cfg.spatial_radius,
                        limit=16,
                        store=False,
                    )
                    novelty = float(query_rec.novelty)
                    novelties.append(novelty)
                    vlm_calls_base += 1

                    is_spike = (pass_id == 1) or (novelty >= cfg.novelty_threshold)
                    vlm_called_loci = is_spike
                    visible_loci: list[str] = []
                    obs_changes: list[str] = []

                    if vlm_called_loci:
                        vlm_calls_loci += 1
                        if pass_id >= 2:
                            novelty_spikes += 1
                        # Simulated VLM/oracle: real MuJoCo frustum + mj_ray occlusion.
                        visible_loci = env_loci.visible_objects(
                            max_dist=_VLM_MAX_DIST, fov_deg=_VLM_FOV_DEG
                        )
                        memory.observe_and_store(
                            pose=pose,
                            rgb=pov_loci,
                            ray_ranges=lidar,
                            timestamp_ms=timestamp_ms,
                            scene_id=f"patrol_pass_{pass_id}",
                            scale_level="frame",
                            metadata={
                                "room": room,
                                "pass_id": pass_id,
                                "pose": [round(float(v), 4) for v in pose],
                                "visible_objects": list(visible_loci),
                                "vlm_called": True,
                                "novelty": round(novelty, 4),
                            },
                            query_novelty=False,
                            store=True,
                        )

                        if pass_id >= 2:
                            vis_set = set(visible_loci)
                            for obj in visible_loci:
                                prior = prior_object_state.get(obj)
                                prev_seen = seen_in_pass.get(obj)
                                if prev_seen is None:
                                    seen_in_pass[obj] = {
                                        "room": room,
                                        "pos": [round(float(rx), 3), round(float(ry), 3)],
                                        "timestamp_ms": timestamp_ms,
                                    }
                                if prior is None:
                                    ev_label = f"ADDED: {obj}"
                                    if ev_label not in live_events_emitted:
                                        live_events_emitted.add(ev_label)
                                        obs_changes.append(ev_label)
                                        live_markers.append(
                                            {
                                                "pos": _estimate_object_marker_pos(pose, room),
                                                "label": obj,
                                                "event": "added",
                                            }
                                        )
                                elif str(prior["room"]) != room:
                                    ev_label = f"MOVED: {obj} ({prior['room']}->{room})"
                                    if ev_label not in live_events_emitted:
                                        live_events_emitted.add(ev_label)
                                        obs_changes.append(ev_label)
                                        live_markers.append(
                                            {
                                                "pos": _estimate_object_marker_pos(pose, room),
                                                "label": obj,
                                                "event": "moved",
                                            }
                                        )

                            # Local viewpoint diffing for disappeared objects.
                            best_match = _best_prior_match(pose, query_rec.matches)
                            if best_match is not None:
                                bm_meta = best_match.metadata or {}
                                bm_room = str(bm_meta.get("room", room))
                                prior_vis = set(bm_meta.get("visible_objects", []))
                                for obj in sorted(prior_vis - vis_set):
                                    if obj in removed_objects:
                                        continue
                                    prior = prior_object_state.get(obj)
                                    # Skip stale sightings from a room the object already left.
                                    if prior is not None and bm_room != str(prior["room"]):
                                        continue
                                    rec = missing_evidence.setdefault(
                                        obj,
                                        {
                                            "count": 0,
                                            "room": bm_room,
                                        },
                                    )
                                    rec["count"] = int(rec["count"]) + 1
                                    if (
                                        prior is not None
                                        and obj not in seen_in_pass
                                        and f"REMOVED: {obj}" not in live_events_emitted
                                        and int(rec["count"]) >= 1
                                    ):
                                        ev_label = f"REMOVED: {obj}"
                                        live_events_emitted.add(ev_label)
                                        obs_changes.append(ev_label)
                                        live_markers.append(
                                            {
                                                "pos": _estimate_object_marker_pos(pose, room),
                                                "label": obj,
                                                "event": "removed",
                                            }
                                        )

                    # Post-hoc ground-truth step check ONLY for step-level P/R/F1 metrics.
                    gt_visible = False
                    if pass_id >= 2:
                        vis_gt = (
                            visible_loci
                            if vlm_called_loci
                            else env_loci.visible_objects(
                                max_dist=_VLM_MAX_DIST, fov_deg=_VLM_FOV_DEG
                            )
                        )
                        gt_visible = _gt_change_visible(env_loci, gt_changes_raw, vis_gt)
                        if is_spike and gt_visible:
                            step_tp += 1
                        elif is_spike and not gt_visible:
                            step_fp += 1
                        elif not is_spike and gt_visible:
                            step_fn += 1

                    observations.append(
                        {
                            "step_idx": step_idx,
                            "timestamp_ms": timestamp_ms,
                            "pose": [round(float(v), 4) for v in pose],
                            "room": room,
                            "novelty": round(novelty, 4),
                            "raw_cosine_novelty": round(float(query_rec.raw_cosine_novelty), 4),
                            "novelty_spike": bool(is_spike if pass_id >= 2 else False),
                            "vlm_called": bool(vlm_called_loci),
                            "visible_objects": visible_loci,
                            "changes": obs_changes,
                            "gt_change_visible": bool(gt_visible),
                            "hilbert_ids_in_filter": int(query_rec.hilbert_ids_in_filter),
                            "total_candidates": int(query_rec.total_candidates),
                            "retrieval_latency_ms": round(float(query_rec.retrieval_latency_ms), 3),
                        }
                    )

                    last_novelty = novelty
                    last_spike = bool(is_spike if pass_id >= 2 else False)
                    last_vlm_loci = vlm_called_loci
                    last_visible_loci = list(visible_loci)
                    if obs_changes:
                        last_active_event = obs_changes[-1]
                    elif not last_spike:
                        last_active_event = None
                else:
                    pov_loci = (
                        env_loci.render_pov(cfg.pov_width, cfg.pov_height)
                        if record_this_pass
                        else np.empty((0, 0, 3), dtype=np.uint8)
                    )

                if record_this_pass:
                    pose_base = env_base.get_pose()
                    saved_pct = (
                        100.0 * (vlm_calls_base - vlm_calls_loci) / vlm_calls_base
                        if vlm_calls_base > 0
                        else 0.0
                    )
                    patrol_frames.append(
                        {
                            "overview_baseline": env_base.render_overview(overview_w, overview_h),
                            "overview_loci": env_loci.render_overview(overview_w, overview_h),
                            "pov_baseline": env_base.render_pov(cfg.pov_width, cfg.pov_height),
                            "pov_loci": pov_loci,
                            "step_idx": int(step_idx),
                            "pose_baseline": tuple(round(float(v), 4) for v in pose_base),
                            "pose_loci": tuple(round(float(v), 4) for v in pose),
                            "room": room,
                            "novelty": round(float(last_novelty), 4),
                            "threshold": float(cfg.novelty_threshold),
                            "novelty_spike": bool(last_spike),
                            "vlm_called_baseline": bool(is_sample),
                            "vlm_called_loci": bool(last_vlm_loci if is_sample else False),
                            "vlm_calls_baseline_cum": int(vlm_calls_base),
                            "vlm_calls_loci_cum": int(vlm_calls_loci),
                            "vlm_saved_pct": round(saved_pct, 2),
                            "coverage_pct": round(float(last_coverage), 2),
                            "novelty_spikes_cum": int(novelty_spikes),
                            "changes_detected_cum": int(len(live_events_emitted)),
                            "active_event": last_active_event,
                            "change_markers": list(live_markers),
                            "_has_visible_change": bool(last_visible_loci),
                        }
                    )

                # Step robot(s) along PATROL_WAYPOINTS loop.
                target_wp = loop_wps[wp_idx]
                dist_wp = math.hypot(target_wp[0] - rx, target_wp[1] - ry)
                if dist_wp < 0.36:
                    wp_idx += 1
                    if wp_idx >= len(loop_wps):
                        break
                    target_wp = loop_wps[wp_idx]
                v, w = _compute_drive_command(
                    (rx, ry), yaw, target_wp, max_v=patrol_max_v, max_w=patrol_max_w
                )
                info_loci = env_loci.drive_velocity(v, w)
                last_coverage = float(info_loci.get("coverage_pct", last_coverage))
                if record_this_pass:
                    env_base.drive_velocity(v, w)

            # Finalize pass timestamps and end-of-pass change events.
            end_ms = pass_start_ms + max(total_steps, 1) * _STEP_DT_MS
            pass_end_ms[pass_id] = end_ms
            prev_pass_end_ms = end_ms
            # Align next pass cleanly into a later temporal epoch.
            cursor_ms = ((end_ms // _EPOCH_SIZE_MS) + 2) * _EPOCH_SIZE_MS + _PASS_GAP_MS

            detected_events: list[dict[str, Any]] = []
            if pass_id >= 2:
                detected_events = _reconcile_pass_events(
                    prior_object_state, seen_in_pass, missing_evidence
                )
                detected_by_pass[pass_id] = detected_events
                for ev in detected_events:
                    if ev["event"] == "removed":
                        removed_objects.add(str(ev["object"]))
                    elif ev["event"] in {"added", "moved"}:
                        removed_objects.discard(str(ev["object"]))

            saved_pct = (
                100.0 * (vlm_calls_base - vlm_calls_loci) / vlm_calls_base
                if vlm_calls_base > 0
                else 0.0
            )
            passes_out.append(
                {
                    "pass_id": int(pass_id),
                    "total_samples": int(vlm_calls_base),
                    "total_steps": int(total_steps),
                    "vlm_calls_baseline": int(vlm_calls_base),
                    "vlm_calls_loci": int(vlm_calls_loci),
                    "vlm_calls_saved_pct": round(saved_pct, 2),
                    "novelty_spikes": int(novelty_spikes),
                    "mean_novelty": round(float(np.mean(novelties)) if novelties else 0.0, 4),
                    "max_novelty": round(float(np.max(novelties)) if novelties else 0.0, 4),
                    "detected_changes": detected_events,
                    "ground_truth_changes": gt_changes,
                    "observations": observations,
                }
            )

        # Totals across all passes and across repeat passes (Pass 2 + Pass 3).
        tot_base = sum(int(p["vlm_calls_baseline"]) for p in passes_out)
        tot_loci = sum(int(p["vlm_calls_loci"]) for p in passes_out)
        p23_base = sum(int(p["vlm_calls_baseline"]) for p in passes_out if p["pass_id"] >= 2)
        p23_loci = sum(int(p["vlm_calls_loci"]) for p in passes_out if p["pass_id"] >= 2)
        tot_spikes = sum(int(p["novelty_spikes"]) for p in passes_out if p["pass_id"] >= 2)

        totals = {
            "vlm_calls_baseline": int(tot_base),
            "vlm_calls_loci": int(tot_loci),
            "vlm_calls_saved_pct": round(
                100.0 * (tot_base - tot_loci) / tot_base if tot_base > 0 else 0.0, 2
            ),
            "pass23_vlm_calls_baseline": int(p23_base),
            "pass23_vlm_calls_loci": int(p23_loci),
            "pass23_vlm_calls_saved_pct": round(
                100.0 * (p23_base - p23_loci) / p23_base if p23_base > 0 else 0.0, 2
            ),
            "novelty_spikes": int(tot_spikes),
        }

        change_detection = {
            "event_level": _score_event_level(detected_by_pass, gt_by_pass),
            "step_level": _prf1(step_tp, step_fp, step_fn),
        }

        # 4D spatial recall queries: "where was object X last seen?"
        recall_queries: list[dict[str, Any]] = []
        recall_frames: list[dict[str, Any]] = []
        query_passes = [p for p in (1, 2) if p in pass_end_ms]

        best_race_spec: dict[str, Any] | None = None
        best_race_saved = -1

        for after_pass in query_passes:
            cutoff_ms = pass_end_ms[after_pass]
            layout = PATROL_LAYOUTS[after_pass]
            for obj in cfg.recall_targets:
                gt_pos_raw = layout.get(obj)
                if gt_pos_raw is None:
                    continue
                gt_pos = (float(gt_pos_raw[0]), float(gt_pos_raw[1]))
                gt_room = room_for_xy(*gt_pos)

                res = memory.recall_object(obj, before_ms=cutoff_ms, limit=64)
                if res is not None:
                    recalled_pos: tuple[float, float] | None = (
                        float(res.pose_xyz[0]),
                        float(res.pose_xyz[1]),
                    )
                    recalled_pose_meta = (res.metadata or {}).get("pose")
                    recalled_yaw: float | None = (
                        float(recalled_pose_meta[3])
                        if recalled_pose_meta is not None and len(recalled_pose_meta) >= 4
                        else None
                    )
                    recalled_room: str | None = res.room
                    loc_err: float | None = math.hypot(
                        recalled_pos[0] - gt_pos[0], recalled_pos[1] - gt_pos[1]
                    )
                    elapsed_ms = float(res.elapsed_ms)
                    hilbert_ids = int(res.hilbert_ids_in_filter)
                    candidates = int(res.total_candidates)
                else:
                    recalled_pos = None
                    recalled_yaw = None
                    recalled_room = None
                    loc_err = None
                    elapsed_ms = 0.0
                    hilbert_ids = 0
                    candidates = 0

                steps_base = _measure_nav_steps(
                    env_base,
                    target_obj=obj,
                    layout=layout,
                    recalled_pos=None,
                    recalled_yaw=None,
                    start_pos=start_pos,
                    start_yaw=start_yaw,
                    max_v=patrol_max_v,
                    max_w=patrol_max_w,
                    max_steps=max_recall_steps,
                    use_loci_path=False,
                )
                steps_loci = _measure_nav_steps(
                    env_loci,
                    target_obj=obj,
                    layout=layout,
                    recalled_pos=recalled_pos,
                    recalled_yaw=recalled_yaw,
                    start_pos=start_pos,
                    start_yaw=start_yaw,
                    max_v=patrol_max_v,
                    max_w=patrol_max_w,
                    max_steps=max_recall_steps,
                    use_loci_path=True,
                )
                saved = steps_base - steps_loci
                saved_pct = 100.0 * saved / steps_base if steps_base > 0 else 0.0

                recall_queries.append(
                    {
                        "object": obj,
                        "query_after_pass": int(after_pass),
                        "ground_truth_pos": [round(gt_pos[0], 3), round(gt_pos[1], 3)],
                        "ground_truth_room": gt_room,
                        "recalled_pos": (
                            [round(recalled_pos[0], 3), round(recalled_pos[1], 3)]
                            if recalled_pos is not None
                            else None
                        ),
                        "recalled_room": recalled_room,
                        "localization_error_m": (
                            round(float(loc_err), 3) if loc_err is not None else None
                        ),
                        "nav_steps_baseline": int(steps_base),
                        "nav_steps_loci": int(steps_loci),
                        "nav_steps_saved": int(saved),
                        "nav_steps_saved_pct": round(saved_pct, 2),
                        "loci_elapsed_ms": round(elapsed_ms, 3),
                        "hilbert_ids_in_filter": int(hilbert_ids),
                        "total_candidates": int(candidates),
                    }
                )

                if recalled_pos is not None and saved > best_race_saved:
                    best_race_saved = saved
                    best_race_spec = {
                        "target_obj": obj,
                        "layout": layout,
                        "recalled_pos": recalled_pos,
                        "recalled_yaw": recalled_yaw,
                        "target_pos": gt_pos,
                    }

        tot_nav_base = sum(int(q["nav_steps_baseline"]) for q in recall_queries)
        tot_nav_loci = sum(int(q["nav_steps_loci"]) for q in recall_queries)
        loc_errors = [
            float(q["localization_error_m"])
            for q in recall_queries
            if q["localization_error_m"] is not None
        ]
        recall_hits = sum(1 for q in recall_queries if q["recalled_pos"] is not None)
        recall_summary = {
            "total_nav_steps_baseline": int(tot_nav_base),
            "total_nav_steps_loci": int(tot_nav_loci),
            "nav_steps_saved_pct": round(
                100.0 * (tot_nav_base - tot_nav_loci) / tot_nav_base if tot_nav_base > 0 else 0.0,
                2,
            ),
            "mean_localization_error_m": round(
                float(np.mean(loc_errors)) if loc_errors else 0.0, 3
            ),
            "recall_hit_rate": round(
                _safe_div(recall_hits, len(recall_queries)),
                4,
            ),
        }

        if cfg.record_video_data and best_race_spec is not None:
            _, _, recall_frames, _ = _run_recall_episode(
                env_base,
                env_loci,
                target_obj=best_race_spec["target_obj"],
                layout=best_race_spec["layout"],
                recalled_pos=best_race_spec["recalled_pos"],
                recalled_yaw=best_race_spec["recalled_yaw"],
                start_pos=start_pos,
                start_yaw=start_yaw,
                max_v=patrol_max_v,
                max_w=patrol_max_w,
                max_steps=max_recall_steps,
                record_frames=True,
                overview_w=overview_w,
                overview_h=overview_h,
                pov_w=cfg.pov_width,
                pov_h=cfg.pov_height,
                target_pos=best_race_spec["target_pos"],
            )

        loci_stats = memory.summary_stats()
    finally:
        env_loci.close()
        env_base.close()

    results: dict[str, Any] = {
        "config": asdict(cfg),
        "runtime_s": round(time.perf_counter() - t0, 3),
        "passes": passes_out,
        "totals": totals,
        "change_detection": change_detection,
        "recall_queries": recall_queries,
        "recall_summary": recall_summary,
        "loci_query_stats": loci_stats,
    }

    video_bundle: dict[str, Any] | None = None
    if cfg.record_video_data:
        keyframe_idx = _select_keyframe_index(patrol_frames)
        for frame in patrol_frames:
            frame.pop("_has_visible_change", None)
        video_bundle = {
            "patrol_frames": patrol_frames,
            "recall_frames": recall_frames,
            "keyframe_index": keyframe_idx,
            "threshold": float(cfg.novelty_threshold),
        }

    return results, video_bundle
