"""Real-LOCI multi-pass patrol novelty-gating benchmark for AI2-THOR.

Uses ONLY real LOCI primitives (``LocalLociClient``, ``WorldState``,
``PredictThenRetrieve``, ``QueryStats``) — zero mocks.

A single ``LocalLociClient`` holds both granularity levels:
- ``scale_level="frame"``: whole-view descriptors for fast 4D novelty gating.
- ``scale_level="patch"``: overlapping label-free patch descriptors for 4D visual recall.

A thin ``_ScaleFilteredClient`` proxy passes ``_extra_payload_filter={"scale_level": "frame"}``
into ``PredictThenRetrieve`` and excludes superseded frame IDs at waypoints that were
subsequently updated, so every observation remains preserved in LOCI history while
change detection always compares against the robot's current belief for that viewpoint.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from examples.ai2thor_benchmark.contracts import (
    EPOCH_SIZE_MS,
    STEP_INTERVAL_MS,
    VECTOR_DIM,
    CapturedFrame,
    PatrolBenchmarkResult,
    PatrolStepResult,
    SceneCapture,
)
from examples.ai2thor_benchmark.embeddings import encode_frame, encode_patch, extract_view_patches
from loci.local_client import LocalLociClient
from loci.retrieval.predict import PredictThenRetrieve
from loci.schema import ScoredWorldState, WorldState

# Principled default for the float32 64x48 opponent-color DoG frame encoder:
# +/-2 pixel jitter on textured indoor frames (~0.00007) and smooth gray gradients
# (~0.00086 at 640x480) stay below 0.001, while localized countertop objects
# (even distant edge-clipped pots/kettles) exceed 0.001. Override via CLI
# --novelty-threshold or function argument.
DEFAULT_NOVELTY_THRESHOLD: float = 0.001

_COARSE_PATCH_OVERLAP: float = 0.25
_EXTRA_PATCH_GRIDS: tuple[tuple[tuple[int, int], float], ...] = (
    ((6, 8), 0.45),
    ((9, 12), 0.50),
)


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return precision, recall, f1


def _build_frame_and_patch_states(
    capture: SceneCapture,
    frame: CapturedFrame,
    patch_grid: tuple[int, int],
    *,
    is_baseline: bool,
) -> tuple[WorldState, list[WorldState]]:
    """Build one frame WorldState and label-free overlapping patch WorldStates."""
    wp = frame.waypoint
    frame_state = WorldState(
        x=wp.norm_x,
        y=wp.norm_y,
        z=wp.norm_z,
        timestamp_ms=frame.timestamp_ms,
        vector=encode_frame(frame.rgb, dim=VECTOR_DIM),
        scene_id=capture.scene_name,
        scale_level="frame",
        confidence=1.0,
        metadata={
            "pass_index": frame.pass_index,
            "step_index": frame.step_index,
            "waypoint_index": wp.index,
            "waypoint_name": wp.name,
            "is_baseline": is_baseline,
            "event_labels": list(frame.event_labels),
        },
    )

    grids: list[tuple[tuple[int, int], float]] = [(patch_grid, _COARSE_PATCH_OVERLAP)]
    for extra_grid, extra_overlap in _EXTRA_PATCH_GRIDS:
        if extra_grid != patch_grid:
            grids.append((extra_grid, extra_overlap))

    patch_states: list[WorldState] = []
    patch_idx = 0
    for grid, overlap in grids:
        rows, cols = grid
        for bbox, patch_rgb in extract_view_patches(frame.rgb, grid=grid, overlap=overlap):
            patch_states.append(
                WorldState(
                    x=wp.norm_x,
                    y=wp.norm_y,
                    z=wp.norm_z,
                    timestamp_ms=frame.timestamp_ms,
                    vector=encode_patch(patch_rgb, dim=VECTOR_DIM),
                    scene_id=capture.scene_name,
                    scale_level="patch",
                    confidence=1.0,
                    # Zero-cheat: no object labels or instance IDs stored in patch metadata.
                    metadata={
                        "pass_index": frame.pass_index,
                        "step_index": frame.step_index,
                        "waypoint_index": wp.index,
                        "bbox": list(bbox),
                        "patch_idx": patch_idx,
                        "grid": [rows, cols],
                    },
                )
            )
            patch_idx += 1

    return frame_state, patch_states


class _ScaleFilteredClient:
    """Thin proxy directing PredictThenRetrieve to current-belief frame states only."""

    def __init__(
        self,
        client: LocalLociClient,
        scale_level: str,
        superseded_ids: set[str],
    ) -> None:
        self._client = client
        self._scale_level = scale_level
        self._superseded_ids = superseded_ids

    def query_scored(
        self,
        vector: list[float],
        spatial_bounds: dict[str, float] | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
    ) -> list[ScoredWorldState]:
        fetch_limit = max(limit * 4, 32)
        candidates = self._client.query_scored(
            vector=vector,
            spatial_bounds=spatial_bounds,
            time_window_ms=time_window_ms,
            limit=fetch_limit,
            _extra_payload_filter={"scale_level": self._scale_level},
        )
        if not self._superseded_ids:
            return candidates[:limit]
        active = [c for c in candidates if c.state.id not in self._superseded_ids]
        return (active if active else candidates)[:limit]


def _compute_event_metrics(
    capture: SceneCapture,
    steps: list[PatrolStepResult],
) -> tuple[int, int, int, float, float, float, list[dict[str, Any]]]:
    """Evaluate event-level mutation detection across post-baseline passes."""
    seen_keys: set[tuple[int, str, str]] = set()
    event_details: list[dict[str, Any]] = []
    event_tp = 0

    for mut in capture.mutations:
        if mut.pass_index < 2:
            continue
        key = (mut.pass_index, mut.object_id, mut.action)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        wp_set = set(mut.waypoint_indices)
        matching = [
            s for s in steps if s.pass_index == mut.pass_index and s.waypoint.index in wp_set
        ]
        detected_wps = [s.waypoint.index for s in matching if s.predicted_change]
        detected = bool(detected_wps)
        if detected:
            event_tp += 1

        event_details.append(
            {
                "pass_index": mut.pass_index,
                "object_id": mut.object_id,
                "label": mut.label,
                "action": mut.action,
                "description": mut.description,
                "waypoint_indices": list(mut.waypoint_indices),
                "detected_waypoints": detected_wps,
                "detected": detected,
                "max_novelty": max((s.novelty for s in matching), default=0.0),
            }
        )

    event_fn = len(event_details) - event_tp
    event_fp = sum(1 for s in steps if s.predicted_change and not s.ground_truth_change)
    precision, recall, f1 = _prf1(event_tp, event_fp, event_fn)
    return event_tp, event_fp, event_fn, precision, recall, f1, event_details


def run_patrol_benchmark(
    capture: SceneCapture,
    novelty_threshold: float | None = None,
    spatial_search_radius: float = 0.08,
    patch_grid: tuple[int, int] = (3, 3),
) -> tuple[PatrolBenchmarkResult, LocalLociClient]:
    """Run the real LOCI multi-pass patrol novelty-gating benchmark.

    Pass 1 populates LOCI with baseline ``scale_level="frame"`` and label-free
    ``scale_level="patch"`` memories. Passes 2+ run ``PredictThenRetrieve``
    against the current-belief frame memory; only frames with
    ``prediction_novelty >= threshold`` trigger the oracle VLM and insert an
    updated frame + patch observation into LOCI (preserving full history).
    """
    threshold = DEFAULT_NOVELTY_THRESHOLD if novelty_threshold is None else float(novelty_threshold)
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"novelty_threshold must be in [0.0, 1.0], got {threshold}")

    client = LocalLociClient(
        epoch_size_ms=EPOCH_SIZE_MS,
        spatial_resolution=4,
        vector_size=VECTOR_DIM,
        decay_lambda=0.0,
        distance="cosine",
    )

    frame_count = 0
    patch_count = 0
    latest_frame_id_by_wp: dict[int, str] = {}
    superseded_frame_ids: set[str] = set()

    # Pass 1: baseline mapping (no VLM gating evaluated here).
    pass1_frames = capture.frames_by_pass.get(1, ())
    pass1_states: list[WorldState] = []
    pass1_frame_meta: list[tuple[int, int]] = []  # (state_list_index, waypoint_index)
    for frame in pass1_frames:
        f_state, p_states = _build_frame_and_patch_states(
            capture, frame, patch_grid, is_baseline=True
        )
        pass1_frame_meta.append((len(pass1_states), frame.waypoint.index))
        pass1_states.append(f_state)
        pass1_states.extend(p_states)
        frame_count += 1
        patch_count += len(p_states)

    if pass1_states:
        pass1_ids = client.insert_batch(pass1_states)
        for list_idx, wp_idx in pass1_frame_meta:
            prev_id = latest_frame_id_by_wp.get(wp_idx)
            if prev_id is not None:
                superseded_frame_ids.add(prev_id)
            latest_frame_id_by_wp[wp_idx] = pass1_ids[list_idx]

    proxy = _ScaleFilteredClient(client, "frame", superseded_frame_ids)
    retriever = PredictThenRetrieve(proxy)

    steps: list[PatrolStepResult] = []
    latencies_ms: list[float] = []
    candidate_counts: list[int] = []
    hilbert_counts: list[int] = []
    unchanged_novelties: list[float] = []
    mutated_novelties: list[float] = []

    eval_passes = sorted(p for p in capture.frames_by_pass if p >= 2)
    for pass_idx in eval_passes:
        for frame in capture.frames_by_pass[pass_idx]:
            wp = frame.waypoint
            vec = encode_frame(frame.rgb, dim=VECTOR_DIM)
            ptr_result = retriever.retrieve(
                context_vector=vec,
                predictor_fn=lambda v: v,
                future_horizon_ms=STEP_INTERVAL_MS,
                current_position=(wp.norm_x, wp.norm_y, wp.norm_z),
                current_timestamp_ms=frame.timestamp_ms,
                spatial_search_radius=spatial_search_radius,
                limit=5,
            )

            stats_obj = client.last_query_stats
            query_stats = asdict(stats_obj) if stats_obj is not None else {}
            lat_ms = float(ptr_result.retrieval_latency_ms)
            latencies_ms.append(lat_ms)
            candidate_counts.append(int(query_stats.get("total_candidates", 0)))
            hilbert_counts.append(int(query_stats.get("hilbert_ids_in_filter", 0)))

            matched_state = ptr_result.results[0] if ptr_result.results else None
            matched_id = matched_state.id if matched_state is not None else None
            matched_pass = (
                int(matched_state.metadata["pass_index"])
                if matched_state is not None and "pass_index" in matched_state.metadata
                else None
            )
            matched_step = (
                int(matched_state.metadata["step_index"])
                if matched_state is not None and "step_index" in matched_state.metadata
                else None
            )

            novelty = float(ptr_result.prediction_novelty)
            predicted_change = novelty >= threshold
            # event_labels marks views newly changed in this pass relative to the
            # previous pass, matching belief-updating memory semantics across passes.
            ground_truth_change = bool(frame.event_labels)
            vlm_called = predicted_change

            if ground_truth_change:
                mutated_novelties.append(novelty)
            else:
                unchanged_novelties.append(novelty)

            if vlm_called:
                f_state, p_states = _build_frame_and_patch_states(
                    capture, frame, patch_grid, is_baseline=False
                )
                # Reuse precomputed frame vector to avoid redundant encoding.
                f_state.vector = vec
                inserted_ids = client.insert_batch([f_state, *p_states])
                prev_id = latest_frame_id_by_wp.get(wp.index)
                if prev_id is not None:
                    superseded_frame_ids.add(prev_id)
                latest_frame_id_by_wp[wp.index] = inserted_ids[0]
                frame_count += 1
                patch_count += len(p_states)

            steps.append(
                PatrolStepResult(
                    pass_index=frame.pass_index,
                    step_index=frame.step_index,
                    waypoint=wp,
                    timestamp_ms=frame.timestamp_ms,
                    novelty=novelty,
                    threshold=threshold,
                    predicted_change=predicted_change,
                    ground_truth_change=ground_truth_change,
                    vlm_called=vlm_called,
                    retrieval_latency_ms=lat_ms,
                    query_stats=query_stats,
                    matched_state_id=matched_id,
                    matched_pass_index=matched_pass,
                    matched_step_index=matched_step,
                    event_labels=frame.event_labels,
                )
            )

    step_tp = sum(1 for s in steps if s.predicted_change and s.ground_truth_change)
    step_fp = sum(1 for s in steps if s.predicted_change and not s.ground_truth_change)
    step_tn = sum(1 for s in steps if not s.predicted_change and not s.ground_truth_change)
    step_fn = sum(1 for s in steps if not s.predicted_change and s.ground_truth_change)
    step_precision, step_recall, step_f1 = _prf1(step_tp, step_fp, step_fn)

    (
        event_tp,
        event_fp,
        event_fn,
        event_precision,
        event_recall,
        event_f1,
        event_details,
    ) = _compute_event_metrics(capture, steps)

    baseline_calls = len(steps)
    loci_calls = sum(1 for s in steps if s.vlm_called)
    saved_pct = _safe_div(baseline_calls - loci_calls, baseline_calls) * 100.0

    max_unchanged = max(unchanged_novelties) if unchanged_novelties else 0.0
    min_mutated = min(mutated_novelties) if mutated_novelties else 0.0
    novelty_margin = (
        (min_mutated - max_unchanged) if (unchanged_novelties and mutated_novelties) else 0.0
    )

    per_pass: dict[str, dict[str, Any]] = {}
    for pass_idx in eval_passes:
        p_steps = [s for s in steps if s.pass_index == pass_idx]
        p_tp = sum(1 for s in p_steps if s.predicted_change and s.ground_truth_change)
        p_fp = sum(1 for s in p_steps if s.predicted_change and not s.ground_truth_change)
        p_tn = sum(1 for s in p_steps if not s.predicted_change and not s.ground_truth_change)
        p_fn = sum(1 for s in p_steps if not s.predicted_change and s.ground_truth_change)
        p_prec, p_rec, p_f1 = _prf1(p_tp, p_fp, p_fn)
        p_base = len(p_steps)
        p_loci = sum(1 for s in p_steps if s.vlm_called)
        p_lats = [s.retrieval_latency_ms for s in p_steps]
        p_novs = [s.novelty for s in p_steps]
        per_pass[str(pass_idx)] = {
            "baseline_vlm_calls": p_base,
            "loci_vlm_calls": p_loci,
            "vlm_calls_saved_pct": _safe_div(p_base - p_loci, p_base) * 100.0,
            "step_tp": p_tp,
            "step_fp": p_fp,
            "step_tn": p_tn,
            "step_fn": p_fn,
            "step_precision": p_prec,
            "step_recall": p_rec,
            "step_f1": p_f1,
            "mean_latency_ms": float(np.mean(p_lats)) if p_lats else 0.0,
            "mean_novelty": float(np.mean(p_novs)) if p_novs else 0.0,
            "max_novelty": max(p_novs) if p_novs else 0.0,
        }

    result = PatrolBenchmarkResult(
        threshold=threshold,
        baseline_vlm_calls=baseline_calls,
        loci_vlm_calls=loci_calls,
        vlm_calls_saved_pct=saved_pct,
        total_mutated_pass_steps=step_tp + step_fn,
        step_tp=step_tp,
        step_fp=step_fp,
        step_tn=step_tn,
        step_fn=step_fn,
        step_precision=step_precision,
        step_recall=step_recall,
        step_f1=step_f1,
        event_tp=event_tp,
        event_fp=event_fp,
        event_fn=event_fn,
        event_precision=event_precision,
        event_recall=event_recall,
        event_f1=event_f1,
        event_details=event_details,
        mean_latency_ms=float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        p95_latency_ms=float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        stored_world_states=frame_count + patch_count,
        frame_states=frame_count,
        patch_states=patch_count,
        mean_candidates=float(np.mean(candidate_counts)) if candidate_counts else 0.0,
        mean_hilbert_ids=float(np.mean(hilbert_counts)) if hilbert_counts else 0.0,
        max_unchanged_novelty=max_unchanged,
        min_mutated_novelty=min_mutated,
        novelty_margin=novelty_margin,
        per_pass=per_pass,
        steps=steps,
    )
    return result, client
