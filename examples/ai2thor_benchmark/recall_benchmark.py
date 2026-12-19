"""Zero-cheat 4D visual spatial recall benchmark for AI2-THOR × LOCI.

Given cropped RGB object queries (with no object IDs, labels, or bbox metadata
stored in LOCI), queries the real ``LocalLociClient`` over ``scale_level="patch"``
memories via cosine similarity and compares the resulting shortest reachable-grid
path against a blind canonical patrol sweep.
"""

from __future__ import annotations

import time

import numpy as np

from examples.ai2thor_benchmark.contracts import (
    VECTOR_DIM,
    CapturedFrame,
    RecallBenchmarkResult,
    RecallQueryCase,
    RecallTrialResult,
    SceneCapture,
    Waypoint,
)
from examples.ai2thor_benchmark.embeddings import encode_patch
from examples.ai2thor_benchmark.scene import (
    GridGraph,
    blind_sweep_path,
    build_grid_graph,
    path_length_m,
    shortest_grid_path,
)
from loci.local_client import LocalLociClient
from loci.schema import WorldState


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _clip_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    cx1 = max(0, min(width, int(x1)))
    cy1 = max(0, min(height, int(y1)))
    cx2 = max(0, min(width, int(x2)))
    cy2 = max(0, min(height, int(y2)))
    return cx1, cy1, cx2, cy2


def _bbox_area(bbox: tuple[int, int, int, int], width: int, height: int) -> int:
    x1, y1, x2, y2 = _clip_bbox(bbox, width, height)
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


def _crop_with_margin(
    rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    margin_ratio: float,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = _clip_bbox(bbox, w, h)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = int(round(bw * margin_ratio))
    pad_y = int(round(bh * margin_ratio))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    return np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2])


def _choose_distant_start_waypoint(
    graph: GridGraph,
    waypoints: tuple[Waypoint, ...],
    true_waypoint_indices: tuple[int, ...],
) -> int:
    """Deterministically pick a non-target waypoint farthest via reachable-grid BFS."""
    target_set = set(true_waypoint_indices)
    candidates = [wp for wp in waypoints if wp.index not in target_set]
    if not candidates:
        return waypoints[0].index

    target_wps = [wp for wp in waypoints if wp.index in target_set]
    best_idx = candidates[0].index
    best_dist = -1.0

    for wp in candidates:
        min_dist = min(
            len(shortest_grid_path(graph, (wp.x, wp.z), (twp.x, twp.z))) - 1 for twp in target_wps
        )
        # Prefer maximum BFS step distance; tie-break deterministically by waypoint index.
        if min_dist > best_dist or (min_dist == best_dist and wp.index < best_idx):
            best_dist = float(min_dist)
            best_idx = wp.index

    return best_idx


def _nearest_waypoint_index(waypoints: tuple[Waypoint, ...], state: WorldState) -> int:
    """Return waypoint index nearest to a retrieved WorldState's normalized 3D position."""
    best = min(
        waypoints,
        key=lambda wp: (
            (wp.norm_x - state.x) ** 2 + (wp.norm_y - state.y) ** 2 + (wp.norm_z - state.z) ** 2
        ),
    )
    return best.index


def build_recall_queries(
    capture: SceneCapture,
    min_bbox_area: int = 150,
    margin_ratio: float = 0.15,
) -> list[RecallQueryCase]:
    """Construct zero-cheat visual recall queries from the latest visible frame per target."""
    if not capture.waypoints or not capture.recall_targets:
        return []

    graph = build_grid_graph(capture.reachable_positions, grid_step=capture.grid_step)
    pass_order = sorted(capture.frames_by_pass, reverse=True)
    queries: list[RecallQueryCase] = []

    for object_id in capture.recall_targets:
        chosen_frames: list[tuple[CapturedFrame, int]] = []
        for pass_idx in pass_order:
            matching: list[tuple[CapturedFrame, int]] = []
            for frame in capture.frames_by_pass[pass_idx]:
                bbox = frame.object_bboxes.get(object_id)
                if bbox is None:
                    continue
                h, w = frame.rgb.shape[:2]
                area = _bbox_area(bbox, w, h)
                if area >= min_bbox_area:
                    matching.append((frame, area))
            if matching:
                chosen_frames = matching
                break

        if not chosen_frames:
            continue

        true_wps = tuple(sorted({frame.waypoint.index for frame, _ in chosen_frames}))
        # Pick the clearest (largest visible bbox) frame from the latest visible pass.
        best_frame, _ = max(chosen_frames, key=lambda pair: (pair[1], -pair[0].step_index))
        bbox = best_frame.object_bboxes[object_id]
        query_rgb = _crop_with_margin(best_frame.rgb, bbox, margin_ratio=margin_ratio)
        start_wp_idx = _choose_distant_start_waypoint(graph, capture.waypoints, true_wps)
        label = capture.object_labels.get(object_id, object_id.split("|", 1)[0])

        queries.append(
            RecallQueryCase(
                object_id=object_id,
                label=label,
                query_rgb=query_rgb,
                true_waypoint_indices=true_wps,
                last_seen_pass_index=best_frame.pass_index,
                last_seen_step_index=best_frame.step_index,
                last_seen_ts_ms=best_frame.timestamp_ms,
                start_waypoint_index=start_wp_idx,
            )
        )

    return queries


def run_recall_benchmark(
    capture: SceneCapture,
    client: LocalLociClient,
    queries: list[RecallQueryCase] | None = None,
    patch_limit: int = 5,
) -> RecallBenchmarkResult:
    """Evaluate zero-cheat 4D visual recall against blind canonical patrol sweep."""
    if patch_limit <= 0:
        raise ValueError(f"patch_limit must be positive, got {patch_limit}")

    cases = build_recall_queries(capture) if queries is None else queries
    if not cases or not capture.waypoints:
        return RecallBenchmarkResult(
            num_trials=0,
            loci_hit_rate_pct=0.0,
            blind_hit_rate_pct=0.0,
            mean_loci_steps=0.0,
            mean_blind_steps=0.0,
            steps_saved_pct=0.0,
            mean_loci_distance_m=0.0,
            mean_blind_distance_m=0.0,
            distance_saved_pct=0.0,
            mean_latency_ms=0.0,
            p95_latency_ms=0.0,
            trials=[],
        )

    graph = build_grid_graph(capture.reachable_positions, grid_step=capture.grid_step)
    wp_by_idx = {wp.index: wp for wp in capture.waypoints}

    trials: list[RecallTrialResult] = []
    latencies_ms: list[float] = []

    for case in cases:
        qvec = encode_patch(case.query_rgb, dim=VECTOR_DIM)
        t0 = time.perf_counter()
        scored = client.query_scored(
            vector=qvec,
            limit=patch_limit,
            _extra_payload_filter={"scale_level": "patch"},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        if scored:
            top_state = scored[0].state
            raw_wp = top_state.metadata.get("waypoint_index")
            if isinstance(raw_wp, int) and raw_wp in wp_by_idx:
                pred_wp_idx = raw_wp
            else:
                pred_wp_idx = _nearest_waypoint_index(capture.waypoints, top_state)
        else:
            pred_wp_idx = case.start_waypoint_index

        start_wp = wp_by_idx[case.start_waypoint_index]
        pred_wp = wp_by_idx[pred_wp_idx]

        loci_path = shortest_grid_path(graph, (start_wp.x, start_wp.z), (pred_wp.x, pred_wp.z))
        loci_steps = max(0, len(loci_path) - 1)
        loci_dist = path_length_m(loci_path)
        loci_hit = pred_wp_idx in case.true_waypoint_indices

        blind_path, blind_hit = blind_sweep_path(
            graph,
            capture.waypoints,
            case.start_waypoint_index,
            case.true_waypoint_indices,
        )
        blind_steps = max(0, len(blind_path) - 1)
        blind_dist = path_length_m(blind_path)

        steps_saved = _safe_div(blind_steps - loci_steps, blind_steps) * 100.0
        dist_saved = _safe_div(blind_dist - loci_dist, blind_dist) * 100.0

        trials.append(
            RecallTrialResult(
                label=case.label,
                object_id=case.object_id,
                start_waypoint_index=case.start_waypoint_index,
                predicted_waypoint_index=pred_wp_idx,
                true_waypoint_indices=case.true_waypoint_indices,
                loci_hit=loci_hit,
                loci_steps=loci_steps,
                loci_distance_m=loci_dist,
                loci_path_xz=loci_path,
                loci_latency_ms=latency_ms,
                blind_hit=blind_hit,
                blind_steps=blind_steps,
                blind_distance_m=blind_dist,
                blind_path_xz=blind_path,
                steps_saved_pct=steps_saved,
                distance_saved_pct=dist_saved,
            )
        )

    num_trials = len(trials)
    mean_loci_steps = float(np.mean([t.loci_steps for t in trials]))
    mean_blind_steps = float(np.mean([t.blind_steps for t in trials]))
    mean_loci_dist = float(np.mean([t.loci_distance_m for t in trials]))
    mean_blind_dist = float(np.mean([t.blind_distance_m for t in trials]))

    return RecallBenchmarkResult(
        num_trials=num_trials,
        loci_hit_rate_pct=_safe_div(sum(1 for t in trials if t.loci_hit), num_trials) * 100.0,
        blind_hit_rate_pct=_safe_div(sum(1 for t in trials if t.blind_hit), num_trials) * 100.0,
        mean_loci_steps=mean_loci_steps,
        mean_blind_steps=mean_blind_steps,
        steps_saved_pct=_safe_div(mean_blind_steps - mean_loci_steps, mean_blind_steps) * 100.0,
        mean_loci_distance_m=mean_loci_dist,
        mean_blind_distance_m=mean_blind_dist,
        distance_saved_pct=_safe_div(mean_blind_dist - mean_loci_dist, mean_blind_dist) * 100.0,
        mean_latency_ms=float(np.mean(latencies_ms)),
        p95_latency_ms=float(np.percentile(latencies_ms, 95)),
        trials=trials,
    )
