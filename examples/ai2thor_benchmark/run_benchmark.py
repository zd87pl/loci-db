"""CLI entrypoint for the photorealistic AI2-THOR × LOCI 4D spatial memory benchmark.

Usage:
    python -m examples.ai2thor_benchmark.run_benchmark
    python -m examples.ai2thor_benchmark.run_benchmark --quick --skip-video
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from examples.ai2thor_benchmark.contracts import (
    PatrolBenchmarkResult,
    RecallBenchmarkResult,
    SceneCapture,
)
from examples.ai2thor_benchmark.patrol_benchmark import run_patrol_benchmark
from examples.ai2thor_benchmark.recall_benchmark import run_recall_benchmark
from examples.ai2thor_benchmark.scene import capture_scene
from examples.ai2thor_benchmark.visualize import (
    save_benchmark_chart,
    save_demo_video,
    save_keyframe_png,
)

DEFAULT_OUTPUT_DIR = Path("examples/ai2thor_benchmark/output")


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _round_value(val: float, digits: int = 4) -> float:
    return round(float(val), digits)


def _serialize_patrol(patrol: PatrolBenchmarkResult) -> dict[str, Any]:
    return {
        "threshold": _round_value(patrol.threshold, 6),
        "baseline_vlm_calls": int(patrol.baseline_vlm_calls),
        "loci_vlm_calls": int(patrol.loci_vlm_calls),
        "vlm_calls_saved_pct": _round_value(patrol.vlm_calls_saved_pct, 2),
        "total_mutated_pass_steps": int(patrol.total_mutated_pass_steps),
        "step_tp": int(patrol.step_tp),
        "step_fp": int(patrol.step_fp),
        "step_tn": int(patrol.step_tn),
        "step_fn": int(patrol.step_fn),
        "step_precision": _round_value(patrol.step_precision, 4),
        "step_recall": _round_value(patrol.step_recall, 4),
        "step_f1": _round_value(patrol.step_f1, 4),
        "event_tp": int(patrol.event_tp),
        "event_fp": int(patrol.event_fp),
        "event_fn": int(patrol.event_fn),
        "event_precision": _round_value(patrol.event_precision, 4),
        "event_recall": _round_value(patrol.event_recall, 4),
        "event_f1": _round_value(patrol.event_f1, 4),
        "event_details": list(patrol.event_details),
        "mean_latency_ms": _round_value(patrol.mean_latency_ms, 4),
        "p95_latency_ms": _round_value(patrol.p95_latency_ms, 4),
        "stored_world_states": int(patrol.stored_world_states),
        "frame_states": int(patrol.frame_states),
        "patch_states": int(patrol.patch_states),
        "mean_candidates": _round_value(patrol.mean_candidates, 2),
        "mean_hilbert_ids": _round_value(patrol.mean_hilbert_ids, 2),
        "max_unchanged_novelty": _round_value(patrol.max_unchanged_novelty, 6),
        "min_mutated_novelty": _round_value(patrol.min_mutated_novelty, 6),
        "novelty_margin": _round_value(patrol.novelty_margin, 6),
        "per_pass": {str(k): v for k, v in patrol.per_pass.items()},
        "steps": [
            {
                "pass_index": int(s.pass_index),
                "step_index": int(s.step_index),
                "waypoint_index": int(s.waypoint.index),
                "waypoint_name": s.waypoint.name,
                "position_xyz": [
                    _round_value(s.waypoint.x, 3),
                    _round_value(s.waypoint.y, 3),
                    _round_value(s.waypoint.z, 3),
                ],
                "norm_xyz": [
                    _round_value(s.waypoint.norm_x, 4),
                    _round_value(s.waypoint.norm_y, 4),
                    _round_value(s.waypoint.norm_z, 4),
                ],
                "timestamp_ms": int(s.timestamp_ms),
                "novelty": _round_value(s.novelty, 6),
                "threshold": _round_value(s.threshold, 6),
                "predicted_change": bool(s.predicted_change),
                "ground_truth_change": bool(s.ground_truth_change),
                "vlm_called": bool(s.vlm_called),
                "retrieval_latency_ms": _round_value(s.retrieval_latency_ms, 4),
                "query_stats": dict(s.query_stats),
                "matched_state_id": s.matched_state_id,
                "matched_pass_index": s.matched_pass_index,
                "matched_step_index": s.matched_step_index,
                "event_labels": list(s.event_labels),
            }
            for s in patrol.steps
        ],
    }


def _serialize_recall(recall: RecallBenchmarkResult) -> dict[str, Any]:
    return {
        "num_trials": int(recall.num_trials),
        "loci_hit_rate_pct": _round_value(recall.loci_hit_rate_pct, 2),
        "blind_hit_rate_pct": _round_value(recall.blind_hit_rate_pct, 2),
        "mean_loci_steps": _round_value(recall.mean_loci_steps, 2),
        "mean_blind_steps": _round_value(recall.mean_blind_steps, 2),
        "steps_saved_pct": _round_value(recall.steps_saved_pct, 2),
        "mean_loci_distance_m": _round_value(recall.mean_loci_distance_m, 3),
        "mean_blind_distance_m": _round_value(recall.mean_blind_distance_m, 3),
        "distance_saved_pct": _round_value(recall.distance_saved_pct, 2),
        "mean_latency_ms": _round_value(recall.mean_latency_ms, 4),
        "p95_latency_ms": _round_value(recall.p95_latency_ms, 4),
        "trials": [
            {
                "label": t.label,
                "object_id": t.object_id,
                "start_waypoint_index": int(t.start_waypoint_index),
                "predicted_waypoint_index": int(t.predicted_waypoint_index),
                "true_waypoint_indices": [int(i) for i in t.true_waypoint_indices],
                "loci_hit": bool(t.loci_hit),
                "loci_steps": int(t.loci_steps),
                "loci_distance_m": _round_value(t.loci_distance_m, 3),
                "loci_path_xz": [
                    [round(float(x), 3), round(float(z), 3)] for x, z in t.loci_path_xz
                ],
                "loci_latency_ms": _round_value(t.loci_latency_ms, 4),
                "blind_hit": bool(t.blind_hit),
                "blind_steps": int(t.blind_steps),
                "blind_distance_m": _round_value(t.blind_distance_m, 3),
                "blind_path_xz": [
                    [round(float(x), 3), round(float(z), 3)] for x, z in t.blind_path_xz
                ],
                "steps_saved_pct": _round_value(t.steps_saved_pct, 2),
                "distance_saved_pct": _round_value(t.distance_saved_pct, 2),
            }
            for t in recall.trials
        ],
    }


def _build_summary(
    capture: SceneCapture,
    patrol: PatrolBenchmarkResult,
    recall: RecallBenchmarkResult,
    mode: str,
) -> dict[str, Any]:
    return {
        "scene": capture.scene_name,
        "mode": mode,
        "vlm_calls_saved_pct": _round_value(patrol.vlm_calls_saved_pct, 2),
        "baseline_vlm_calls": int(patrol.baseline_vlm_calls),
        "loci_vlm_calls": int(patrol.loci_vlm_calls),
        "step_precision": _round_value(patrol.step_precision, 4),
        "step_recall": _round_value(patrol.step_recall, 4),
        "step_f1": _round_value(patrol.step_f1, 4),
        "event_precision": _round_value(patrol.event_precision, 4),
        "event_recall": _round_value(patrol.event_recall, 4),
        "event_f1": _round_value(patrol.event_f1, 4),
        "recall_steps_saved_pct": _round_value(recall.steps_saved_pct, 2),
        "recall_distance_saved_pct": _round_value(recall.distance_saved_pct, 2),
        "recall_hit_rate_pct": _round_value(recall.loci_hit_rate_pct, 2),
        "blind_hit_rate_pct": _round_value(recall.blind_hit_rate_pct, 2),
        "mean_latency_ms": _round_value(patrol.mean_latency_ms, 4),
        "p95_latency_ms": _round_value(patrol.p95_latency_ms, 4),
        "recall_mean_latency_ms": _round_value(recall.mean_latency_ms, 4),
        "recall_p95_latency_ms": _round_value(recall.p95_latency_ms, 4),
        "stored_world_states": int(patrol.stored_world_states),
        "frame_states": int(patrol.frame_states),
        "patch_states": int(patrol.patch_states),
        "threshold": _round_value(patrol.threshold, 6),
        "novelty_margin": _round_value(patrol.novelty_margin, 6),
    }


def _print_summary_table(
    summary: dict[str, Any],
    patrol: PatrolBenchmarkResult,
    recall: RecallBenchmarkResult,
    artifacts: dict[str, str | None],
) -> None:
    line = "=" * 72
    sep = "-" * 72
    print(f"\n{line}")
    print(f"  LOCI × AI2-THOR BENCHMARK SUMMARY  ({summary['scene']} • {summary['mode']})")
    print(line)
    print(f"  {'Metric':<38} {'Value':>30}")
    print(sep)
    rows = [
        (
            "VLM calls (LOCI / Baseline)",
            f"{patrol.loci_vlm_calls} / {patrol.baseline_vlm_calls}",
        ),
        ("VLM calls saved", f"{patrol.vlm_calls_saved_pct:.1f}%"),
        ("Novelty threshold (τ)", f"{patrol.threshold:.4f}"),
        (
            "Max unchanged / Min mutated",
            f"{patrol.max_unchanged_novelty:.4f} / {patrol.min_mutated_novelty:.4f}",
        ),
        ("Novelty margin", f"{patrol.novelty_margin:+.4f}"),
        (
            "Step P / R / F1",
            f"{patrol.step_precision:.3f} / {patrol.step_recall:.3f} / {patrol.step_f1:.3f}",
        ),
        (
            "Step TP / FP / TN / FN",
            f"{patrol.step_tp} / {patrol.step_fp} / {patrol.step_tn} / {patrol.step_fn}",
        ),
        (
            "Event P / R / F1",
            f"{patrol.event_precision:.3f} / {patrol.event_recall:.3f} / {patrol.event_f1:.3f}",
        ),
        (
            "Event TP / FP / FN",
            f"{patrol.event_tp} / {patrol.event_fp} / {patrol.event_fn}",
        ),
        (
            "WorldStates (frame / patch)",
            f"{patrol.stored_world_states} ({patrol.frame_states} / {patrol.patch_states})",
        ),
        (
            "Patrol latency (mean / p95)",
            f"{patrol.mean_latency_ms:.2f} / {patrol.p95_latency_ms:.2f} ms",
        ),
        (
            "Recall hit rate (LOCI / Blind)",
            f"{recall.loci_hit_rate_pct:.1f}% / {recall.blind_hit_rate_pct:.1f}%",
        ),
        (
            "Recall steps (LOCI / Blind)",
            f"{recall.mean_loci_steps:.1f} / {recall.mean_blind_steps:.1f}"
            f" ({recall.steps_saved_pct:.1f}% saved)",
        ),
        (
            "Recall dist m (LOCI / Blind)",
            f"{recall.mean_loci_distance_m:.2f} / {recall.mean_blind_distance_m:.2f}"
            f" ({recall.distance_saved_pct:.1f}% saved)",
        ),
        (
            "Recall latency (mean / p95)",
            f"{recall.mean_latency_ms:.2f} / {recall.p95_latency_ms:.2f} ms",
        ),
    ]
    for label, value in rows:
        print(f"  {label:<38} {value:>30}")
    print(sep)
    print("  Artifacts:")
    for key, path in artifacts.items():
        print(f"    {key:<16} {path if path is not None else '(skipped)'}")
    print(f"{line}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the photorealistic AI2-THOR × LOCI 4D spatial memory benchmark."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use the smaller, faster FloorPlan1 patrol route.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for JSON, PNG chart, keyframe PNG, and MP4 outputs.",
    )
    parser.add_argument(
        "--novelty-threshold",
        type=float,
        default=None,
        help="Optional novelty threshold override (default: patrol_benchmark default).",
    )
    parser.add_argument(
        "--spatial-search-radius",
        type=float,
        default=0.08,
        help="Normalized spatial search radius for PredictThenRetrieve.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Output demo video frame rate.",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip MP4 demo video rendering.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    mode = "quick" if args.quick else "full"
    print(f"[1/5] Capturing AI2-THOR FloorPlan1 ({mode} mode)...")
    capture = capture_scene(quick=args.quick)

    print("[2/5] Running LOCI 4D patrol & novelty-gating benchmark...")
    patrol, client = run_patrol_benchmark(
        capture,
        novelty_threshold=args.novelty_threshold,
        spatial_search_radius=args.spatial_search_radius,
    )

    print("[3/5] Running zero-cheat 4D spatial recall benchmark...")
    recall = run_recall_benchmark(capture, client)

    summary = _build_summary(capture, patrol, recall, mode=mode)

    print("[4/5] Rendering benchmark chart and keyframe PNG...")
    chart_path = save_benchmark_chart(
        patrol,
        recall,
        output_dir / "ai2thor_loci_benchmark.png",
    )
    keyframe_path = save_keyframe_png(
        capture,
        patrol,
        recall,
        output_dir / "ai2thor_loci_keyframe.png",
    )

    video_path: Path | None = None
    if not args.skip_video:
        print(f"[5/5] Encoding demo video ({args.fps} fps)...")
        video_path = save_demo_video(
            capture,
            patrol,
            recall,
            summary,
            output_dir / "ai2thor_loci_demo.mp4",
            fps=args.fps,
        )
    else:
        print("[5/5] Skipping demo video (--skip-video).")

    results_path = output_dir / "benchmark_results.json"
    artifacts: dict[str, str | None] = {
        "results_json": str(results_path),
        "chart_png": str(chart_path),
        "keyframe_png": str(keyframe_path),
        "demo_mp4": str(video_path) if video_path is not None else None,
    }

    payload = {
        "metadata": {
            "scene": capture.scene_name,
            "mode": mode,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "python_version": sys.version.split()[0],
            "ai2thor_version": _pkg_version("ai2thor"),
            "loci_version": _pkg_version("loci-stdb"),
            "config": {
                "quick": bool(args.quick),
                "novelty_threshold": args.novelty_threshold,
                "spatial_search_radius": float(args.spatial_search_radius),
                "fps": int(args.fps),
                "skip_video": bool(args.skip_video),
            },
            "num_waypoints": len(capture.waypoints),
            "num_passes": len(capture.frames_by_pass),
            "total_frames": sum(len(fs) for fs in capture.frames_by_pass.values()),
            "num_mutations": len(capture.mutations),
            "recall_targets": list(capture.recall_targets),
        },
        "summary": summary,
        "patrol": _serialize_patrol(patrol),
        "recall": _serialize_recall(recall),
        "artifacts": artifacts,
    }
    results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _print_summary_table(summary, patrol, recall, artifacts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
