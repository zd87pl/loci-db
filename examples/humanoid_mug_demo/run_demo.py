"""End-to-end orchestrator for the Unitree G1 "Where is the mug?" LOCI demo.

Runs up to four phases using the project's ``.venv/bin/python`` and Blender 5.3.1:
  1. Benchmark & trajectory export (``loci_benchmark.py``)
  2. Studio Cycles Metal hero still (``blender_render.py --hero``)
  3. Split-screen animation frames (``blender_render.py --panel both``)
  4. Video & 2x2 editorial benchmark chart composition (``compose_video.py``)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parents[1]
OUTPUT_DIR = DEMO_DIR / "output"

BENCHMARK_SCRIPT = DEMO_DIR / "loci_benchmark.py"
BLENDER_SCRIPT = DEMO_DIR / "blender_render.py"
COMPOSE_SCRIPT = DEMO_DIR / "compose_video.py"

VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
BLENDER_BIN = Path("/Applications/Blender.app/Contents/MacOS/Blender")

TRAJECTORY_JSON = OUTPUT_DIR / "trajectory.json"
BENCHMARK_JSON = OUTPUT_DIR / "benchmark_results.json"
PREVIEW_PNG = OUTPUT_DIR / "preview_frame.png"
HERO_PNG = OUTPUT_DIR / "humanoid_mug_hero.png"
CHART_PNG = OUTPUT_DIR / "humanoid_mug_benchmark.png"
VIDEO_MP4 = OUTPUT_DIR / "humanoid_mug_loci_demo.mp4"


def _python_bin() -> str:
    return str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable


def _run_phase(label: str, cmd: list[str], timings: list[tuple[str, float]]) -> None:
    print(f"\n=== [{label}] ===")
    print("$", " ".join(cmd))
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    dt = time.perf_counter() - t0
    timings.append((label, dt))
    print(f"--- [{label}] completed in {dt:.2f}s ---")


def _fmt_size(path: Path) -> str:
    size = path.stat().st_size
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MiB"
    return f"{size / 1024:.1f} KiB"


def _print_headline_metrics(benchmark_path: Path) -> None:
    if not benchmark_path.exists():
        return
    data: dict[str, Any] = json.loads(benchmark_path.read_text(encoding="utf-8"))
    agg = data.get("aggregate", {})
    feat = data.get("featured", {})
    static = data.get("static_control", {})
    meta = data.get("metadata", {})
    if not isinstance(agg, dict):
        return
    print("\n=== Headline Benchmark Metrics ===")
    ver = meta.get("loci_version", "?")
    rust_on = meta.get("rust_hilbert_active", "?")
    print(f"  LOCI version:          {ver} (rust={rust_on})")
    if isinstance(feat, dict):
        src = feat.get("source_room", "?")
        dst = feat.get("dest_room", "?")
        vlm_c = feat.get("vlm_only_calls", "?")
        loci_c = feat.get("loci_vlm_calls", "?")
        print(f"  Featured route:        {src} -> {dst} (VLM-Only={vlm_c} vs LOCI+VLM={loci_c})")
    print(f"  12-trial calls saved:  {agg.get('vlm_calls_saved_pct', 0.0):.1f}%")
    print(f"  4D recall accuracy:    {agg.get('recall_accuracy', 0.0) * 100:.1f}%")
    print(
        "  LOCI latency (ms):     "
        f"mean={agg.get('loci_latency_mean_ms', 0.0):.3f}, "
        f"p50={agg.get('loci_latency_p50_ms', 0.0):.3f}, "
        f"p95={agg.get('loci_latency_p95_ms', 0.0):.3f}"
    )
    print(f"  Modeled latency saved: {agg.get('cumulative_latency_saved_s', 0.0):.1f}s*")
    print(f"  Modeled cost saved:    ${agg.get('est_cost_saved_usd', 0.0):.2f}*")
    if isinstance(static, dict):
        print(
            f"  Static control:        spikes={static.get('novelty_spikes', '?')}, "
            f"vlm_calls={static.get('vlm_calls', '?')}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Unitree G1 LOCI vs. VLM-Only mug relocation demo pipeline.",
    )
    parser.add_argument(
        "--skip-benchmark", action="store_true", help="Reuse existing JSON outputs."
    )
    parser.add_argument(
        "--skip-render", action="store_true", help="Skip animation sequence render."
    )
    parser.add_argument(
        "--skip-hero", action="store_true", help="Skip 1920x1080 hero still render."
    )
    parser.add_argument(
        "--skip-compose", action="store_true", help="Skip video & chart composition."
    )
    parser.add_argument(
        "--preview-frame",
        type=int,
        default=None,
        help="Smoke-test mode: render a single diagnostic frame to output/preview_frame.png.",
    )
    parser.add_argument(
        "--engine",
        choices=("eevee", "cycles"),
        default=None,
        help="Override Blender engine (defaults: eevee for sequence/preview, cycles for hero).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional Blender sample count override.",
    )
    return parser.parse_args(argv)


def _blender_cmd(extra_args: list[str]) -> list[str]:
    if not BLENDER_BIN.exists():
        msg = f"Blender binary not found at {BLENDER_BIN}"
        raise FileNotFoundError(msg)
    return [
        str(BLENDER_BIN),
        "--background",
        "--factory-startup",
        "--python",
        str(BLENDER_SCRIPT),
        "--",
        *extra_args,
    ]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    py = _python_bin()
    timings: list[tuple[str, float]] = []
    t_all = time.perf_counter()

    if not args.skip_benchmark:
        _run_phase("benchmark", [py, str(BENCHMARK_SCRIPT)], timings)

    if args.preview_frame is not None:
        render_args = [
            "--trajectory",
            str(TRAJECTORY_JSON),
            "--preview-frame",
            str(args.preview_frame),
            "--engine",
            args.engine or "eevee",
        ]
        if args.samples is not None:
            render_args.extend(["--samples", str(args.samples)])
        _run_phase(f"preview-frame-{args.preview_frame}", _blender_cmd(render_args), timings)
    else:
        if not args.skip_hero:
            hero_args = [
                "--trajectory",
                str(TRAJECTORY_JSON),
                "--hero",
                "--engine",
                args.engine or "cycles",
            ]
            if args.samples is not None:
                hero_args.extend(["--samples", str(args.samples)])
            _run_phase("hero-render", _blender_cmd(hero_args), timings)

        if not args.skip_render:
            seq_args = [
                "--trajectory",
                str(TRAJECTORY_JSON),
                "--panel",
                "both",
                "--engine",
                args.engine or "eevee",
            ]
            if args.samples is not None:
                seq_args.extend(["--samples", str(args.samples)])
            _run_phase("sequence-render", _blender_cmd(seq_args), timings)

        if not args.skip_compose:
            _run_phase(
                "compose",
                [
                    py,
                    str(COMPOSE_SCRIPT),
                    "--trajectory",
                    str(TRAJECTORY_JSON),
                    "--benchmark",
                    str(BENCHMARK_JSON),
                    "--output-video",
                    str(VIDEO_MP4),
                    "--output-chart",
                    str(CHART_PNG),
                ],
                timings,
            )

    total_s = time.perf_counter() - t_all
    print("\n=== Phase Timings ===")
    for label, dt in timings:
        print(f"  {label:<20s} {dt:7.2f}s")
    print(f"  {'total':<20s} {total_s:7.2f}s")

    print("\n=== Artifacts ===")
    for path in (BENCHMARK_JSON, TRAJECTORY_JSON, PREVIEW_PNG, HERO_PNG, CHART_PNG, VIDEO_MP4):
        if path.exists():
            print(f"  {path.relative_to(REPO_ROOT)}  ({_fmt_size(path)})")

    _print_headline_metrics(BENCHMARK_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
