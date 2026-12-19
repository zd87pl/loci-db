# AI2-THOR × LOCI 4D Spatial Memory Benchmark

A photorealistic embodied-AI benchmark demonstrating **real** [LOCI](../../README.md) 4D spatial memory (`LocalLociClient`, `WorldState`, `PredictThenRetrieve`, `QueryStats`) inside [AI2-THOR](https://ai2thor.allenai.org/) `FloorPlan1` — with zero mocks, zero downloaded vision weights, and zero label leakage in visual recall.

## Overview

The robot executes three deterministic patrol passes around the central island and perimeter countertops of `FloorPlan1`:

1. **Pass 1 — Baseline Mapping:** Teleports through reachable waypoints capturing synchronized first-person RGB (`640×480`) and orthographic top-down RGB (`512×512`) views. Stores both:
   - `scale_level="frame"` whole-view descriptors for fast 4D novelty gating, and
   - `scale_level="patch"` label-free overlapping patch descriptors (`(3, 3)` @ `0.25` + `(6, 8)` @ `0.45` + `(9, 12)` @ `0.50`, 165 patches per inserted frame) for zero-cheat visual object recall.
2. **Pass 2 — Mutation Patrol:** Five real AI2-THOR object mutations are applied before the pass (`PlaceObjectAtPoint` / `DisableObject`): **Mug** moved, **Apple** removed, **Bowl** moved, **Bread** removed, and **Pot** moved onto a stove burner. Each stop queries `PredictThenRetrieve` over current-belief `scale_level="frame"` states only. Familiar views skip the oracle VLM; novel views trigger the VLM and append an updated frame + patch observation (preserving full history).
3. **Pass 3 — Mutation & Restore Patrol:** Four new mutations relative to Pass 2 are applied (`EnableObject` / `PlaceObjectAtPoint` / `DisableObject`): **Apple** restored, **Bread** restored, **Book** moved, and **Kettle** removed. Because belief-updated frame states replace superseded IDs during gating (without deleting history), restored objects trigger cleanly while unchanged Pass 2 moves remain quiet.
4. **Zero-Cheat 4D Spatial Recall:** Tight RGB crops of six recall targets (**Mug**, **Apple**, **Book**, **Bowl**, **Kettle**, **Pot**) — with **no** object IDs, labels, or bounding boxes stored in LOCI — are matched by cosine similarity against `scale_level="patch"` memories. Shortest reachable-grid BFS path length and step count from a distant start waypoint are compared against a blind canonical patrol sweep.

## Architecture

```mermaid
flowchart LR
    S["scene.py<br/>FloorPlan1Scene & BFS Grid"] --> C["contracts.py<br/>Frozen Dataclasses"]
    C --> E["embeddings.py<br/>encode_frame / encode_patch"]
    E --> P["patrol_benchmark.py<br/>LocalLociClient + PredictThenRetrieve"]
    P --> R["recall_benchmark.py<br/>Zero-Cheat Patch Recall"]
    P --> V["visualize.py<br/>1280×720 HUD, Chart & MP4"]
    R --> V
    S --> CLI["run_benchmark.py<br/>CLI & JSON Export"]
    P --> CLI
    R --> CLI
    V --> CLI
```

| File | Responsibility |
| --- | --- |
| [`__init__.py`](__init__.py) | Clean package exports for contracts, scene constants, and grid navigation helpers. |
| [`contracts.py`](contracts.py) | Shared frozen dataclasses (`Waypoint`, `ObjectMutation`, `CapturedFrame`, `TopDownTransform`, `SceneCapture`, `PatrolStepResult`, `PatrolBenchmarkResult`, `RecallQueryCase`, `RecallTrialResult`, `RecallBenchmarkResult`) and constants (`BASE_TS_MS`, `EPOCH_SIZE_MS`, `STEP_INTERVAL_MS`, `DEFAULT_SCENE="FloorPlan1"`, `VECTOR_DIM=512`). |
| [`scene.py`](scene.py) | `FloorPlan1Scene` / `capture_scene` harness (30 waypoints full / 14 quick, 162 reachable positions at `0.25 m` grid step, orthographic top-down camera, verified mutations & visibility bboxes) plus `build_grid_graph`, `shortest_grid_path`, `path_length_m`, and `blind_sweep_path`. |
| [`embeddings.py`](embeddings.py) | Zero-download deterministic NumPy + OpenCV descriptors (`VECTOR_DIM=512`, float32 L2-normalized): `encode_frame` (float32 `64×48` opponent-color + signed DoG high-pass residuals via CountSketch), `encode_patch` (center-weighted `12×12` float32 opponent-color/DoG layout + mean-centered Hellinger HSV/LAB histograms via CountSketch), `extract_view_patches`, and `cosine_similarity`. |
| [`patrol_benchmark.py`](patrol_benchmark.py) | Real `LocalLociClient` + `WorldState` + `PredictThenRetrieve` + `QueryStats` multi-pass patrol gating using a single store for both `scale_level="frame"` and label-free `scale_level="patch"` memories, with a `_ScaleFilteredClient` proxy enforcing scale isolation and current-belief comparison. |
| [`recall_benchmark.py`](recall_benchmark.py) | `build_recall_queries` (latest visible pass crop with 15% margin, farthest BFS start waypoint) and `run_recall_benchmark` (patch-only cosine retrieval vs blind canonical patrol sweep). |
| [`visualize.py`](visualize.py) | Dark editorial `1280×720` renderers (`render_hud_frame` with BEFORE/NOW Memory Diff PiP, `render_title_frame`, `render_recall_frame`, `render_closing_frame`), `save_keyframe_png`, `save_benchmark_chart` (2×2 `dpi=180` matplotlib figure), and `save_demo_video` (H.264 `yuv420p` `+faststart` MP4 via ffmpeg). |
| [`run_benchmark.py`](run_benchmark.py) | Argparse CLI wiring capture, patrol gating, 4D recall, JSON serialization, PNG/MP4 rendering, and terminal summary table. |

## Installation

Install the repo with the optional `ai2thor` extra from the repository root:

```bash
pip install -e ".[ai2thor]"
```

Rendering the MP4 demo video requires `ffmpeg` (either on `PATH`, at `/opt/homebrew/bin/ffmpeg`, or bundled via `imageio-ffmpeg`, which is included in the `ai2thor` extra).

## Reproduction Commands

### Quick mode (14 waypoints per pass)

```bash
python -m examples.ai2thor_benchmark.run_benchmark --quick
```

### Full mode (30 waypoints per pass)

```bash
python -m examples.ai2thor_benchmark.run_benchmark
```

### Useful CLI options

| Flag | Default | Description |
| --- | --- | --- |
| `--quick` | off | Run the faster 14-waypoint `FloorPlan1` patrol route. |
| `--output-dir PATH` | `examples/ai2thor_benchmark/output` | Output directory for JSON, PNG, and MP4 artifacts. |
| `--novelty-threshold FLOAT` | `0.001` (`DEFAULT_NOVELTY_THRESHOLD`) | Override novelty threshold $\tau$ for VLM gating. |
| `--spatial-search-radius FLOAT` | `0.08` | Normalized spatial radius passed to `PredictThenRetrieve`. |
| `--fps INT` | `30` | Output MP4 frame rate. |
| `--skip-video` | off | Generate JSON and PNG artifacts without encoding the MP4. |

Example skipping video encoding:

```bash
python -m examples.ai2thor_benchmark.run_benchmark --quick --skip-video
```

## Output Artifacts

All artifacts are written to `--output-dir` (default: `examples/ai2thor_benchmark/output/`):

- `benchmark_results.json` — Run metadata, summary KPIs, threshold/margin diagnostics, per-pass metrics, step-level records (including `QueryStats`), and per-object recall trials.
- `ai2thor_loci_benchmark.png` — 2×2 dark editorial summary chart (novelty trace, Baseline vs LOCI VLM calls, Step/Event P/R/F1, and per-object Recall steps).
- `ai2thor_loci_keyframe.png` — `1280×720` HUD keyframe of the strongest true-positive detection with the BEFORE/NOW Memory Diff PiP.
- `ai2thor_loci_demo.mp4` — ~22s `1280×720` H.264 (`yuv420p`, `+faststart`) demo video (**gitignored** via `examples/ai2thor_benchmark/output/*.mp4`).

## Results

Measured directly from [`output/benchmark_results.json`](output/benchmark_results.json) (`FloorPlan1`, `full` mode, `30` waypoints × `3` passes = `90` frames, `9` mutations, `loci-stdb` `0.4.0`, `ai2thor` `5.0.0`, Python `3.11.15`, `2026-12-19T07:54:49.803912+00:00`).

### Summary

| Metric | Value (Full `FloorPlan1`) | JSON Field |
| --- | --- | --- |
| Mode / Waypoints | `full` / `30` (`90` frames, `9` mutations) | `metadata.mode` / `metadata.num_waypoints` |
| VLM calls (LOCI / Baseline) | `21` / `60` | `patrol.loci_vlm_calls` / `patrol.baseline_vlm_calls` |
| VLM calls saved | `65.0%` | `summary.vlm_calls_saved_pct` |
| Novelty threshold ($\tau$) | `0.001` | `patrol.threshold` |
| Max unchanged / Min mutated novelty | `0.0` / `0.001185` | `patrol.max_unchanged_novelty` / `patrol.min_mutated_novelty` |
| Novelty margin | `+0.001185` | `patrol.novelty_margin` |
| Step TP / FP / TN / FN | `21` / `0` / `39` / `0` | `patrol.step_tp` / `step_fp` / `step_tn` / `step_fn` |
| Step Precision / Recall / F1 | `1.0` / `1.0` / `1.0` | `patrol.step_precision` / `step_recall` / `step_f1` |
| Event TP / FP / FN | `9` / `0` / `0` | `patrol.event_tp` / `event_fp` / `event_fn` |
| Event Precision / Recall / F1 | `1.0` / `1.0` / `1.0` | `patrol.event_precision` / `event_recall` / `event_f1` |
| Stored WorldStates (frame / patch) | `8466` (`51` / `8415`) | `patrol.stored_world_states` (`frame_states` / `patch_states`) |
| Mean candidates / Hilbert IDs | `1.82` / `0.0` | `patrol.mean_candidates` / `patrol.mean_hilbert_ids` |
| Patrol retrieval latency (mean / p95) | `0.3204 ms` / `0.5537 ms` | `patrol.mean_latency_ms` / `patrol.p95_latency_ms` |
| 4D Recall hit rate (LOCI / Blind) | `100.0%` (`6/6`) / `100.0%` (`6/6`) | `recall.loci_hit_rate_pct` / `recall.blind_hit_rate_pct` |
| 4D Recall mean steps (LOCI / Blind) | `16.83` / `24.0` (`29.86%` saved) | `recall.mean_loci_steps` / `mean_blind_steps` / `steps_saved_pct` |
| 4D Recall mean distance (LOCI / Blind) | `4.208 m` / `6.0 m` (`29.86%` saved) | `recall.mean_loci_distance_m` / `mean_blind_distance_m` / `distance_saved_pct` |
| 4D Recall latency (mean / p95) | `0.4982 ms` / `1.2567 ms` | `recall.mean_latency_ms` / `recall.p95_latency_ms` |

### Per-Pass Breakdown

| Pass | LOCI / Baseline Calls | VLM Saved | Step TP / FP / TN / FN | Step F1 | Mean / Max Novelty | Mean Latency |
| --- | --- | --- | --- | --- | --- | --- |
| Pass 2 | `13` / `30` | `56.67%` | `13` / `0` / `17` / `0` | `1.0` | `0.010787` / `0.095071` | `0.3338 ms` |
| Pass 3 | `8` / `30` | `73.33%` | `8` / `0` / `22` / `0` | `1.0` | `0.015415` / `0.134624` | `0.3070 ms` |

### Per-Object Zero-Cheat 4D Recall

| Object | Hit | Start WP | Pred WP | True WPs | LOCI / Blind Steps | LOCI / Blind Dist | Saved | Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mug | Yes | `10` | `21` | `[21]` | `22` / `36` | `5.5 m` / `9.0 m` | `38.89%` | `1.5707 ms` |
| Apple | Yes | `2` | `22` | `[6, 9, 11, 22, 23]` | `12` / `14` | `3.0 m` / `3.5 m` | `14.29%` | `0.2723 ms` |
| Book | Yes | `2` | `22` | `[6, 9, 11, 22, 23]` | `12` / `14` | `3.0 m` / `3.5 m` | `14.29%` | `0.2843 ms` |
| Bowl | Yes | `2` | `11` | `[6, 9, 11, 22, 23]` | `16` / `14` | `4.0 m` / `3.5 m` | `-14.29%` | `0.3146 ms` |
| Kettle | Yes | `5` | `15` | `[14, 15, 22, 23]` | `18` / `33` | `4.5 m` / `8.25 m` | `45.45%` | `0.2731 ms` |
| Pot | Yes | `28` | `11` | `[6, 9, 11, 14, 15, 16, 17]` | `21` / `33` | `5.25 m` / `8.25 m` | `36.36%` | `0.274 ms` |

*(Per-pass `vlm_calls_saved_pct`, `mean_novelty`, `max_novelty`, and `mean_latency_ms` are displayed rounded from the full-precision floats in `patrol.per_pass`.)*

## Testing

Run the fast unit test suite (no AI2-THOR Unity launch required):

```bash
pytest tests/test_ai2thor_benchmark.py -k "not live_smoke"
```

Run the end-to-end live `FloorPlan1` smoke test (launches Unity briefly in `--quick` mode):

```bash
pytest tests/test_ai2thor_benchmark.py -k "live_smoke"
```
