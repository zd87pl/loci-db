"""CLI entrypoint for the 4-room quadruped walking-fitness LOCI RL demo.

Usage from any working directory:
    .venv/bin/python examples/walking_fitness_demo/run_demo.py
    .venv/bin/python examples/walking_fitness_demo/run_demo.py --reuse-results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _ensure_repo_root() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return repo_root


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_out = Path(__file__).resolve().parent / "output"
    parser = argparse.ArgumentParser(
        description="Train 8-seed PPO Baseline vs LOCI-Fitness quadrupeds and render demo visuals.",
    )
    parser.add_argument("--seeds", type=int, default=8, help="Number of random seeds (default: 8).")
    parser.add_argument(
        "--episodes",
        type=int,
        default=320,
        help="Training episodes per seed (default: 320).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Parallel worker processes (default: 16).",
    )
    parser.add_argument(
        "--loci-beta",
        type=float,
        default=0.25,
        help="LOCI intrinsic novelty bonus weight beta (default: 0.25).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help="Directory for JSON results, checkpoints, plots, and MP4.",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip MP4 + keyframe rendering (run training/plots only).",
    )
    parser.add_argument(
        "--reuse-results",
        action="store_true",
        help="Reuse existing benchmark_results.json and checkpoints to re-render visuals quickly.",
    )
    return parser.parse_args(argv)


def _cond_metric(cond: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in cond:
            return float(cond[key])
    return default


def _print_summary(
    results: dict[str, Any],
    output_dir: Path,
    video_info: dict[str, Any] | None,
) -> None:
    base = results.get("baseline", results.get("conditions", {}).get("baseline", {}))
    loci = results.get("loci_fitness", results.get("conditions", {}).get("loci_fitness", {}))
    tel = results.get("loci_telemetry", loci.get("loci_telemetry", {}))

    b_solve = _cond_metric(
        base,
        "final_solve_rate_mean",
        "final_solve_rate",
        "final_20_solve_rate",
        "solve_rate_final",
    )
    l_solve = _cond_metric(
        loci,
        "final_solve_rate_mean",
        "final_solve_rate",
        "final_20_solve_rate",
        "solve_rate_final",
    )
    if b_solve <= 1.05 and l_solve <= 1.05:
        b_solve *= 100.0
        l_solve *= 100.0
    b_cov = _cond_metric(
        base,
        "final_room_coverage_mean",
        "final_room_coverage",
        "final_20_room_coverage",
    )
    l_cov = _cond_metric(
        loci,
        "final_room_coverage_mean",
        "final_room_coverage",
        "final_20_room_coverage",
    )
    if b_cov <= 1.05 and l_cov <= 1.05:
        b_cov *= 100.0
        l_cov *= 100.0
    b_ret = _cond_metric(
        base,
        "final_task_return_mean",
        "final_task_return",
        "final_20_task_return",
    )
    l_ret = _cond_metric(
        loci,
        "final_task_return_mean",
        "final_task_return",
        "final_20_task_return",
    )

    mean_lat = _cond_metric(tel, "mean_latency_ms", "latency_mean_ms")
    p50_lat = _cond_metric(tel, "p50_latency_ms", "latency_p50_ms")
    p95_lat = _cond_metric(tel, "p95_latency_ms", "latency_p95_ms")
    queries = int(tel.get("total_queries", 0))
    states = int(tel.get("total_stored_states", 0))

    bar = "=" * 72
    print(f"\n{bar}")
    print("  LOCI-FITNESS RL  ·  4-ROOM QUADRUPED NAVIGATION SUMMARY")
    print(bar)
    print(f"  {'Metric':<30} {'Baseline (Sparse)':>18} {'LOCI-Fitness':>18}")
    print(f"  {'-' * 68}")
    print(f"  {'Final Goal Solve Rate':<30} {b_solve:>17.1f}% {l_solve:>17.1f}%")
    print(f"  {'Final Room Coverage':<30} {b_cov:>17.1f}% {l_cov:>17.1f}%")
    print(f"  {'Final Sparse Task Return':<30} {b_ret:>18.2f} {l_ret:>18.2f}")
    print(f"  {'-' * 68}")
    print(f"  LOCI Mean / p50 / p95 Latency : {mean_lat:.3f} / {p50_lat:.3f} / {p95_lat:.3f} ms")
    print(f"  LOCI WorldStates / Queries    : {states:,} / {queries:,}")
    wall_time = results.get("wall_time_s", results.get("meta", {}).get("total_wall_time_s"))
    if wall_time is not None:
        print(f"  Total Training Wall Time      : {float(wall_time):.1f} s")
    print(f"  Output Directory              : {output_dir}")
    if video_info is not None:
        print(
            f"  Demo Video                    : {video_info['video_path']} "
            f"({video_info['duration_s']:.1f}s @ {video_info['fps']}fps, "
            f"{video_info['playback_speed']:.1f}x playback)"
        )
        print(
            f"  Rollout Outcome               : "
            f"Baseline {video_info['baseline_rooms']}/4 (solved={video_info['baseline_solved']})  "
            f"| LOCI {video_info['loci_rooms']}/4 (solved={video_info['loci_solved']})"
        )
        if video_info.get("keyframe_path"):
            print(f"  Hero Keyframe                 : {video_info['keyframe_path']}")
    print(f"{bar}\n")


def main(argv: list[str] | None = None) -> int:
    _ensure_repo_root()
    from examples.walking_fitness_demo.rl_trainer import PPOConfig, run_training
    from examples.walking_fitness_demo.visualize import (
        plot_convergence_figure,
        record_side_by_side_video,
    )

    args = _parse_args(argv)
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results_json = output_dir / "benchmark_results.json"
    baseline_ckpt = output_dir / "baseline_policy.npz"
    loci_ckpt = output_dir / "loci_fitness_policy.npz"
    conv_png = output_dir / "walking_fitness_convergence.png"
    demo_mp4 = output_dir / "walking_fitness_loci_demo.mp4"
    keyframe_png = output_dir / "walking_fitness_keyframe.png"

    if args.reuse_results:
        if not results_json.exists():
            raise FileNotFoundError(f"Missing {results_json}; run without --reuse-results first.")
        results: dict[str, Any] = json.loads(results_json.read_text(encoding="utf-8"))
        print(f"[demo] Loaded existing benchmark results from {results_json}")
    else:
        cfg = PPOConfig(
            seeds=tuple(range(args.seeds)),
            episodes=args.episodes,
            num_workers=args.workers,
            loci_beta=args.loci_beta,
        )
        print(
            f"[demo] Running {len(cfg.seeds)}-seed x {cfg.episodes}-episode PPO benchmark "
            f"(workers={cfg.num_workers}, loci_beta={cfg.loci_beta:.2f})..."
        )
        results = run_training(cfg, output_dir=output_dir)
        results_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[demo] Saved benchmark results -> {results_json}")

    # Resolve checkpoint paths from benchmark dict if stored elsewhere.
    ckpts = results.get("checkpoints", {}) if isinstance(results.get("checkpoints"), dict) else {}
    base_res = results.get("baseline", {}) if isinstance(results.get("baseline"), dict) else {}
    loci_res = (
        results.get("loci_fitness", {}) if isinstance(results.get("loci_fitness"), dict) else {}
    )
    if not baseline_ckpt.exists():
        cand = ckpts.get("baseline") or base_res.get("checkpoint_path")
        if cand:
            baseline_ckpt = Path(cand)
    if not loci_ckpt.exists():
        cand = ckpts.get("loci_fitness") or loci_res.get("checkpoint_path")
        if cand:
            loci_ckpt = Path(cand)

    print(f"[demo] Rendering 2x2 dark editorial convergence figure -> {conv_png}")
    plot_convergence_figure(results, conv_png)

    video_info: dict[str, Any] | None = None
    if not args.skip_video:
        if not baseline_ckpt.exists() or not loci_ckpt.exists():
            raise FileNotFoundError(
                f"Missing policy checkpoints: baseline={baseline_ckpt}, loci={loci_ckpt}"
            )
        print(f"[demo] Recording side-by-side MuJoCo demo video -> {demo_mp4}")
        video_info = record_side_by_side_video(
            benchmark_results=results,
            baseline_ckpt=baseline_ckpt,
            loci_ckpt=loci_ckpt,
            output_mp4=demo_mp4,
            keyframe_png=keyframe_png,
            loci_beta=args.loci_beta if not args.reuse_results else None,
        )

    _print_summary(results, output_dir, video_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
