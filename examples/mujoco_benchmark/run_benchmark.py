"""CLI entry point for the LOCI × MuJoCo multi-room robotics benchmark suite.

Runs:
1. Benchmark A — Intrinsic Novelty Fitness for RL policy training (Baseline sparse
   reward vs. LOCI intrinsic novelty reward across multiple seeds).
2. Benchmark B — 4D Spatial Memory & novelty-gated change detection patrol (Stateless
   always-VLM baseline vs. LOCI-augmented robot across 3 patrol passes with object
   moves, additions, and removals, plus 4D spatial recall navigation comparison).

Produces:
- ``<output_dir>/benchmark_results.json``
- ``<output_dir>/mujoco_loci_benchmark.png``
- ``<output_dir>/mujoco_loci_demo.mp4`` (unless ``--skip-video``)
- ``<output_dir>/mujoco_loci_keyframe.png`` (unless ``--skip-video``)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed directly as a script:
#   .venv/bin/python examples/mujoco_benchmark/run_benchmark.py
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import gymnasium  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import loci  # noqa: E402
from examples.mujoco_benchmark.patrol_benchmark import (  # noqa: E402
    PatrolConfig,
    run_patrol_benchmark,
)
from examples.mujoco_benchmark.rl_benchmark import (  # noqa: E402
    RLConfig,
    run_rl_benchmark,
)
from examples.mujoco_benchmark.visualize import (  # noqa: E402
    render_benchmark_chart,
    render_demo_video,
)

DEFAULT_OUTPUT_DIR = Path("examples/mujoco_benchmark/output")


def _get_git_branch() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _resolve_seeds(default_seeds: tuple[int, ...], requested_count: int | None) -> tuple[int, ...]:
    if requested_count is None:
        return default_seeds
    if requested_count < 1:
        raise ValueError(f"--seeds must be >= 1, got {requested_count}")
    if requested_count <= len(default_seeds):
        return default_seeds[:requested_count]
    extra = [
        default_seeds[-1] + 11 * (idx + 1) for idx in range(requested_count - len(default_seeds))
    ]
    return (*default_seeds, *extra)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {val}")
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _sanitize_json_tree(value: Any) -> Any:
    """Recursively convert numpy types and reject NaN/Inf floats."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_tree(v) for v in value]
    if isinstance(value, np.ndarray):
        return _sanitize_json_tree(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float encountered in benchmark results: {fval}")
        return fval
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _sanitize_json_tree(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value)
    return value


def _build_rl_config(*, quick: bool, seeds_override: int | None) -> RLConfig:
    base = RLConfig()
    if quick:
        default_seeds = base.seeds[:2] if len(base.seeds) >= 2 else base.seeds
        seeds = _resolve_seeds(default_seeds, seeds_override)
        return dataclasses.replace(
            base,
            seeds=seeds,
            episodes=min(base.episodes, 12),
            max_steps=min(base.max_steps, 40),
            final_window=min(base.final_window, 4),
        )
    if seeds_override is not None:
        return dataclasses.replace(base, seeds=_resolve_seeds(base.seeds, seeds_override))
    return base


def _build_patrol_config(*, quick: bool, skip_video: bool) -> PatrolConfig:
    base = PatrolConfig()
    if quick:
        return dataclasses.replace(
            base,
            sample_interval=max(base.sample_interval, 3),
            overview_width=min(base.overview_width, 480),
            overview_height=min(base.overview_height, 405),
            record_video_data=not skip_video,
        )
    return dataclasses.replace(base, record_video_data=not skip_video)


def _fmt_float(value: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):{fmt}}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _print_summary(results: dict[str, Any], artifacts: dict[str, Path]) -> None:
    meta = results["metadata"]
    rl = results["rl"]
    patrol = results["patrol"]

    rl_base = rl["arms"]["baseline"]["aggregate"]
    rl_loci = rl["arms"]["loci"]["aggregate"]
    rl_imp = rl.get("improvement", {})
    rl_mem = rl.get("loci_memory_stats", {})

    totals = patrol["totals"]
    ev = patrol["change_detection"]["event_level"]
    st = patrol["change_detection"]["step_level"]
    recall = patrol["recall_summary"]
    p_stats = patrol.get("loci_query_stats", {})

    lines = [
        "",
        "=" * 76,
        f"LOCI x MuJoCo Benchmark Summary  |  mode={meta['mode']}  |  branch={meta['git_branch']}",
        "=" * 76,
        f"LOCI {meta['loci_version']} | MuJoCo {meta['mujoco_version']} | "
        f"Gymnasium {meta['gymnasium_version']} | NumPy {meta['numpy_version']} | "
        f"Python {meta['python_version']}",
        f"RL seeds={meta['rl_seeds']} | Total runtime={meta['total_runtime_s']:.2f}s",
        "-" * 76,
        "Benchmark A — Intrinsic Novelty Fitness for RL Policy Training",
        f"  Final Coverage %        Baseline: "
        f"{_fmt_float(rl_base.get('final_coverage_mean'), '.1f', '%')} +/- "
        f"{_fmt_float(rl_base.get('final_coverage_std'), '.1f')}  |  "
        f"LOCI: {_fmt_float(rl_loci.get('final_coverage_mean'), '.1f', '%')} +/- "
        f"{_fmt_float(rl_loci.get('final_coverage_std'), '.1f')}  |  "
        f"Delta: {_fmt_float(rl_imp.get('final_coverage_delta_pct'), '+.1f', ' pp')}",
        f"  Final Success Rate      Baseline: "
        f"{_fmt_float(rl_base.get('final_success_mean'), '.2%')} +/- "
        f"{_fmt_float(rl_base.get('final_success_std'), '.2%')}  |  "
        f"LOCI: {_fmt_float(rl_loci.get('final_success_mean'), '.2%')} +/- "
        f"{_fmt_float(rl_loci.get('final_success_std'), '.2%')}  |  "
        f"Delta: {_fmt_float(rl_imp.get('final_success_delta'), '+.3f')}",
        f"  Final Steps-to-Target   Baseline: "
        f"{_fmt_float(rl_base.get('final_steps_mean'), '.1f')} +/- "
        f"{_fmt_float(rl_base.get('final_steps_std'), '.1f')}  |  "
        f"LOCI: {_fmt_float(rl_loci.get('final_steps_mean'), '.1f')} +/- "
        f"{_fmt_float(rl_loci.get('final_steps_std'), '.1f')}  |  "
        f"Saved: {_fmt_float(rl_imp.get('final_steps_saved'), '+.1f')}",
        f"  Overall Coverage %      Baseline: "
        f"{_fmt_float(rl_base.get('overall_coverage_mean'), '.1f', '%')}  |  "
        f"LOCI: {_fmt_float(rl_loci.get('overall_coverage_mean'), '.1f', '%')}  |  "
        f"Delta: {_fmt_float(rl_imp.get('overall_coverage_delta_pct'), '+.1f', ' pp')}",
        f"  LOCI Memory Stats       queries={rl_mem.get('total_queries', 'n/a')} | "
        f"mean_retrieval={_fmt_float(rl_mem.get('mean_retrieval_ms'), '.3f', ' ms')} | "
        f"stored_states={rl_mem.get('total_stored_states', rl_mem.get('stored_states', 'n/a'))}",
        "-" * 76,
        "Benchmark B — 4D Spatial Memory & Novelty-Gated Change Detection Patrol",
        f"  All-Pass VLM Calls      Baseline: {totals.get('vlm_calls_baseline')}  |  "
        f"LOCI: {totals.get('vlm_calls_loci')}  |  "
        f"Saved: {_fmt_float(totals.get('vlm_calls_saved_pct'), '.1f', '%')}",
        f"  Pass 2+3 VLM Calls      Baseline: {totals.get('pass23_vlm_calls_baseline')}  |  "
        f"LOCI: {totals.get('pass23_vlm_calls_loci')}  |  "
        f"Saved: {_fmt_float(totals.get('pass23_vlm_calls_saved_pct'), '.1f', '%')}",
        f"  Novelty Spikes          {totals.get('novelty_spikes')}",
        f"  Event Change Detection  P={_fmt_float(ev.get('precision'), '.3f')}  "
        f"R={_fmt_float(ev.get('recall'), '.3f')}  F1={_fmt_float(ev.get('f1'), '.3f')}  "
        f"(TP={ev.get('tp')} FP={ev.get('fp')} FN={ev.get('fn')})",
        f"  Step Change Detection   P={_fmt_float(st.get('precision'), '.3f')}  "
        f"R={_fmt_float(st.get('recall'), '.3f')}  F1={_fmt_float(st.get('f1'), '.3f')}  "
        f"(TP={st.get('tp')} FP={st.get('fp')} FN={st.get('fn')})",
        f"  4D Spatial Recall       hit_rate={_fmt_float(recall.get('recall_hit_rate'), '.1%')}  "
        f"mean_err={_fmt_float(recall.get('mean_localization_error_m'), '.3f', ' m')}  "
        f"nav_steps: {recall.get('total_nav_steps_baseline')} -> "
        f"{recall.get('total_nav_steps_loci')} "
        f"({_fmt_float(recall.get('nav_steps_saved_pct'), '.1f', '% saved')})",
        f"  LOCI Query Stats        queries={p_stats.get('total_queries', 'n/a')} | "
        f"mean_retrieval={_fmt_float(p_stats.get('mean_retrieval_ms'), '.3f', ' ms')} | "
        f"mean_hilbert_ids={_fmt_float(p_stats.get('mean_hilbert_ids'), '.2f')} | "
        f"mean_candidates={_fmt_float(p_stats.get('mean_candidates'), '.1f')}",
        "-" * 76,
        "Artifacts",
    ]
    for label, path in artifacts.items():
        size_kb = path.stat().st_size / 1024.0 if path.exists() else 0.0
        lines.append(f"  {label:<14} {path} ({size_kb:,.1f} KiB)")
    lines.append("=" * 76)
    print("\n".join(lines))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the LOCI x MuJoCo multi-room robotics benchmark suite."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast smoke benchmark with fewer RL seeds/episodes and lighter patrol sampling.",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run the full multi-seed benchmark (default).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Optional override for the number of RL seeds.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where JSON, PNG, and MP4 artifacts are written.",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip rendering mujoco_loci_demo.mp4 and mujoco_loci_keyframe.png.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed recorded in benchmark metadata (default: 42).",
    )
    args = parser.parse_args(argv)
    if args.seeds is not None and args.seeds < 1:
        parser.error("--seeds must be a positive integer")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    quick = bool(args.quick)
    mode = "quick" if quick else "full"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    rl_config = _build_rl_config(quick=quick, seeds_override=args.seeds)
    patrol_config = _build_patrol_config(quick=quick, skip_video=bool(args.skip_video))

    print(
        f"[1/4] Running Benchmark A (RL intrinsic novelty, mode={mode}, seeds={rl_config.seeds})..."
    )
    rl_results = run_rl_benchmark(rl_config, quick=quick)
    print(f"      Done in {rl_results['runtime_s']:.2f}s")

    print(
        f"[2/4] Running Benchmark B (4D patrol & recall, mode={mode}, "
        f"video={not args.skip_video})..."
    )
    patrol_results, video_bundle = run_patrol_benchmark(patrol_config, quick=quick)
    print(f"      Done in {patrol_results['runtime_s']:.2f}s")

    total_runtime_s = time.perf_counter() - t0
    metadata = {
        "git_branch": _get_git_branch(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version.split()[0],
        "loci_version": getattr(loci, "__version__", "unknown"),
        "mujoco_version": mujoco.__version__,
        "gymnasium_version": gymnasium.__version__,
        "numpy_version": np.__version__,
        "mode": mode,
        "base_seed": int(args.seed),
        "rl_seeds": list(rl_config.seeds),
        "total_runtime_s": round(total_runtime_s, 3),
    }

    results: dict[str, Any] = _sanitize_json_tree(
        {
            "metadata": metadata,
            "rl": rl_results,
            "patrol": patrol_results,
        }
    )

    artifacts: dict[str, Path] = {}

    json_path = output_dir / "benchmark_results.json"
    json_path.write_text(
        json.dumps(results, indent=2, default=_json_default, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    artifacts["results_json"] = json_path

    print("[3/4] Rendering benchmark chart...")
    chart_path = output_dir / "mujoco_loci_benchmark.png"
    render_benchmark_chart(results, chart_path)
    artifacts["chart_png"] = chart_path

    if not args.skip_video and video_bundle is not None:
        print("[4/4] Rendering demo MP4 and keyframe PNG...")
        video_path = output_dir / "mujoco_loci_demo.mp4"
        keyframe_path = output_dir / "mujoco_loci_keyframe.png"
        render_demo_video(video_bundle, results, video_path, keyframe_path)
        artifacts["demo_mp4"] = video_path
        artifacts["keyframe_png"] = keyframe_path
    else:
        print("[4/4] Skipping video & keyframe rendering (--skip-video).")

    _print_summary(results, artifacts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
