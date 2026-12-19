# LOCI × MuJoCo Multi-Room Robotics Benchmark

End-to-end 3D physics benchmark demonstrating **real `loci-stdb` 4D spatiotemporal memory** (`LocalLociClient`, `WorldState`, `PredictThenRetrieve`, `QueryStats`) inside a procedural four-room MuJoCo mobile-robot environment.

## Architecture

- [`scene.py`](scene.py) — Procedural MJCF XML builder for an 8 m × 8 m four-room arena (**Optics Lab / NW**, **Storage Bay / NE**, **Staging Zone / SW**, **Workshop / SE**) with doorway thresholds, static props, composite movable semantic objects (`red_mug`, `blue_crate`, `orange_cone`, `green_ball`, `yellow_toolbox`), ground-truth patrol layouts/change manifests (`PATROL_LAYOUTS`, `PATROL_CHANGES`), and A*/BFS doorway path planning (`plan_grid_path`).
- [`env.py`](env.py) — Gymnasium environment (`MultiRoomRobotEnv`) wrapping a planar differential-drive robot with real MuJoCo contacts, lidar ray casting, frustum + `mj_ray` line-of-sight occluded object visibility, live object layout updates (`set_object_layout`), and headless offscreen `robot_pov` + elevated 3/4 `overview` RGB rendering.
- [`embeddings.py`](embeddings.py) — Pure-NumPy 96-D visual + lidar embedding (`extract_visual_embedding`: HSV histogram + 2×2 RGB mean/std + Sobel gradient orientation + normalized lidar) and `LociSpatialMemory` backed directly by `LocalLociClient`, `WorldState`, `predict_and_retrieve`, optional `NoveltyCalibrator`, and `QueryStats`. Uses `decay_lambda=0.0` by default for deterministic, clock-independent reproducibility.
- [`rl_benchmark.py`](rl_benchmark.py) — **Benchmark A (Intrinsic Novelty Fitness for RL Policy Training):** Compares a pure-NumPy actor-critic trained with sparse task reward vs. `r_task + beta * loci_novelty` across multiple seeds on a two-doorway exploration + target-search task (SW spawn → NE target). Observations contain strictly `[lidar, x, y, cos(yaw), sin(yaw)]` (no target coordinates).
- [`patrol_benchmark.py`](patrol_benchmark.py) — **Benchmark B (4D Spatial Memory & Novelty-Gated Change Detection Patrol):** Runs 3 patrol passes across live object moves, additions, and removals. Compares a stateless always-VLM baseline against a LOCI-augmented robot that queries strictly prior passes via `time_window_ms`, invokes the simulated VLM (real MuJoCo `visible_objects()` LOS check) only on novelty spikes, detects object-level changes, and answers 4D spatial recall queries using shortest doorway paths.
- [`visualize.py`](visualize.py) — Dark-theme 2×2 benchmark chart (`mujoco_loci_benchmark.png`) and 1280×720 24 fps telemetry MP4 + keyframe generator (`mujoco_loci_demo.mp4`, `mujoco_loci_keyframe.png`).
- [`run_benchmark.py`](run_benchmark.py) — CLI orchestrator writing JSON, PNG, and MP4 artifacts plus a console summary.

## Installation

Install the optional simulation extra (keeps base `loci-stdb` lightweight):

```bash
pip install -e ".[sim]"
```

## Usage

### Quick smoke run

```bash
.venv/bin/python examples/mujoco_benchmark/run_benchmark.py --quick
```

### Full benchmark (generates JSON, chart, keyframe, and MP4)

```bash
.venv/bin/python examples/mujoco_benchmark/run_benchmark.py
```

Additional CLI flags:

- `--full` — Run full multi-seed benchmark (default)
- `--seeds N` — Override the RL seed count
- `--output-dir PATH` — Custom artifact directory (default: `examples/mujoco_benchmark/output`)
- `--skip-video` — Skip MP4 and keyframe rendering
- `--seed N` — Base seed recorded in benchmark metadata (default: `42`)

### Tests & lint

```bash
.venv/bin/pytest tests/test_mujoco_benchmark.py
.venv/bin/ruff check examples/mujoco_benchmark tests/test_mujoco_benchmark.py
.venv/bin/ruff format --check examples/mujoco_benchmark tests/test_mujoco_benchmark.py
```

## Artifacts

Written to `examples/mujoco_benchmark/output/` (or `--output-dir`):

| Artifact | Spec / Size | Description |
| --- | --- | --- |
| `benchmark_results.json` | `446,182 B` (`435.7 KiB`) | Full metadata, per-seed RL curves, aggregate mean/std metrics, patrol observations, change-detection metrics, recall queries, and real LOCI `QueryStats`. |
| `mujoco_loci_benchmark.png` | `2800×1840` RGBA PNG (`520,762 B` / `508.6 KiB`) | 2×2 dark-theme summary chart (RL coverage, target-search success/steps, VLM calls per pass, change-detection P/R/F1 & recall savings). |
| `mujoco_loci_demo.mp4` | `1280×720` (16:9), `24 fps`, `485` frames (`20.21 s`), `h264` High@L4.0, `yuv420p`, `+faststart` (`moov` @ byte `32`), `905,788 B` (`884.6 KiB`) | X-ready side-by-side comparison video: Act 1 Pass 2 novelty-gated change detection, Act 2 4D spatial recall race, and summary slate. |
| `mujoco_loci_keyframe.png` | `1280×720` RGB PNG (`169,011 B` / `165.0 KiB`) | Mid-action composited frame captured at the peak novelty spike. |

## Verified Results

Exact verified numbers from `examples/mujoco_benchmark/output/benchmark_results.json` (zero mocks/stubs; `LocalLociClient` + `predict_and_retrieve` with `decay_lambda=0.0`):

### Metadata

| Field | Value |
| --- | --- |
| Branch / Timestamp | `feat/mujoco-loci-benchmark` / `2026-12-19T07:19:35.598440+00:00` |
| Mode / Base seed / RL seeds | `full` / `42` / `[11, 22, 33, 44, 55]` |
| Versions | `LOCI 0.4.0` · `MuJoCo 4.2.0` · `Gymnasium 1.4.0` · `NumPy 2.4.4` · `Python 3.11.15` |
| Total runtime | `74.401 s` (RL `71.70 s`, Patrol + video data `2.70 s`) |

### Benchmark A — Intrinsic Novelty Fitness for RL

Config: `36` episodes × `100` max steps, `hidden_dim=32`, `lr_actor=0.02`, `lr_critic=0.03`, `gamma=0.96`, `gae_lambda=0.95`, `entropy_coef=0.01`, `beta_novelty=0.5`, `spatial_radius=0.025`, `spatial_resolution=5`, `final_window=10`.

| Metric | Baseline (Sparse) | LOCI (Intrinsic Novelty) | Delta |
| --- | --- | --- | --- |
| Final-window coverage % | `9.62% ± 4.21%` | `18.40% ± 2.41%` | `+8.78 pp` (`1.91×`) |
| Final-window success rate | `12.0% ± 14.7%` | `30.0% ± 20.0%` | `+18.0 pp` (`2.50×`) |
| Final-window steps-to-target | `96.1 ± 4.9` | `89.9 ± 6.8` | `6.24` steps saved |
| Final-window rooms visited | `1.80 ± 0.57` | `2.70 ± 0.65` | `+0.90` |
| Final-window task return (excl. bonus) | `0.24 ± 1.52` | `2.10 ± 2.06` | `+1.86` |
| Overall coverage % (all 36 eps) | `10.78% ± 2.56%` | `16.24% ± 0.91%` | `+5.45 pp` |
| Overall success rate (all 36 eps) | `10.56% ± 10.00%` | `19.44% ± 4.65%` | `+8.89 pp` |
| Overall steps-to-target (all 36 eps) | `97.1 ± 2.9` | `94.3 ± 3.4` | `2.85` steps saved |

Per-seed final-window coverage % (Baseline → LOCI): `s11`: `8.85% → 19.56%`, `s22`: `12.36% → 13.57%`, `s33`: `15.60% → 19.73%`, `s44`: `8.19% → 19.62%`, `s55`: `3.08% → 19.51%`.

RL LOCI memory stats: `180` episodes, `16,967` queries, `17,147` stored states (`95.26`/episode), `0.078 ms` mean retrieval latency, `2.89` mean candidates (`mean_hilbert_ids=0.0` verbatim from `LocalLociClient.query_scored`, which reports exact range filtering via `_hilbert_cover_is_empty` and leaves `QueryStats.hilbert_ids_in_filter=0`).

### Benchmark B — 4D Spatial Memory & Novelty-Gated Patrol

Config: `novelty_threshold=0.04`, `spatial_radius=0.08`, `sample_interval=1`, `pov=160×120`, `overview=640×540`, passes `[1, 2, 3]`.

| Pass | Baseline VLM Calls | LOCI VLM Calls | Saved | Novelty Spikes | Mean / Max Novelty |
| --- | --- | --- | --- | --- | --- |
| Pass 1 (initial map) | `66` | `66` | `0.00%` | `0` | `1.0000 / 1.0000` |
| Pass 2 (`red_mug` moved, `yellow_toolbox` added, `green_ball` removed) | `66` | `11` | `83.33%` | `11` | `0.0272 / 0.1335` |
| Pass 3 (`blue_crate` moved, `green_ball` re-added) | `66` | `9` | `86.36%` | `9` | `0.0256 / 0.1159` |
| **Pass 2+3** | **`132`** | **`20`** | **`84.85%`** | **`20`** | — |
| **All passes (1+2+3)** | **`198`** | **`86`** | **`56.57%`** | **`20`** | — |

| Metric | Value |
| --- | --- |
| Event-level change detection (`TP=5, FP=0, FN=0`) | `P=1.000` / `R=1.000` / `F1=1.000` |
| Step-level change detection (`TP=17, FP=3, FN=29`) | `P=0.850` / `R=0.3696` / `F1=0.5152` |
| 4D recall navigation steps (`8` queries, Baseline vs. LOCI) | `157` vs. `69` (**`56.05%` saved**) |
| Act 2 recall race highlight (`green_ball`, Pass 1 memory, SE) | `47` vs. `7` steps (**`85.11%` saved**) |
| 4D recall localization error / hit rate | `1.492 m` mean error / `100.0%` (`8/8`) hit rate |
| LOCI query stats (`215` queries, `86` stored states) | `0.099 ms` mean retrieval / `9.29` mean candidates (`mean_hilbert_ids=0.0` verbatim from `LocalLociClient`) |
