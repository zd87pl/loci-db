# LOCI-Fitness RL: 4-Room Quadruped Navigation Demo

An articulated 12-DoF quadruped learns to navigate a 4-room walled maze using **real LOCI episodic novelty fitness** (`LocalLociClient`, `PredictThenRetrieve`, `WorldState`, `QueryStats`) — with zero reward shaping on the baseline and zero mocks anywhere.

## Overview

In the 8.4 m × 8.4 m 2×2 maze, the robot starts in **Room 1** facing away from Doorway 1→2. There is **no shortcut** between Room 1 and Room 4; the wall at `x = 0, y ∈ [-4.2, 0.0]` is completely solid. Reaching the glowing golden target beacon in **Room 4** requires chaining three doorway crossings (`1 → 2 → 3 → 4`).

- **Baseline RL (`use_loci=False`)**: pure sparse reward only (`+25.0` goal reward, `-0.005` step penalty, `-5.0` fall penalty, `max_steps=120`). No distance-to-goal shaping and no doorway bonuses.
- **LOCI-Fitness RL (`use_loci=True`)**: adds intrinsic novelty bonus `r_total = r_sparse + β · novelty` (`β = 0.25` in the verified benchmark), computed online from real `PredictThenRetrieve` queries against an episodic `LocalLociClient`.

## Architecture

```text
MuJoCo 4.2 Quadruped (12 PD actuators, TrottingCPGController)
        │
        ├─ 16 ego mj_ray rangefinders + pose/kinematics ──► 26-D Observation ──► Pure-NumPy PPO Actor-Critic
        │
        └─ 32-D L2-normalized Embodied Embedding
                 │
                 ▼
       LOCI PredictThenRetrieve (linear forward predictor)
                 │   ├── QueryStats (candidates, Hilbert filter, elapsed_ms)
                 │   └── prediction_novelty = 1 - clamped_best_cosine ∈ [0, 1]
                 ▼
       LocalLociClient.insert(WorldState)  ──► 3D Glowing Breadcrumbs
                                                 (cyan=novel → slate-gray=revisited)
```

### 32-D Embodied Feature Vector

Each decision step builds a compact, L2-normalized 32-D vector directly from the robot's sensors (no vision backbone or mock embeddings):

- **`[0:16]`**: 16 centered world-frame `mj_ray` rangefinders cast strictly against `WALL_GEOM_GROUP` (robot self-geoms and decor excluded), giving heading-invariant wall/doorway geometry.
- **`[16:18]`**: scaled symmetric arena coordinates `(nx_sym, ny_sym)`.
- **`[18:22]`**: 4 coarse room-landmark RBF proximity features.
- **`[22:26]`**: low-weight velocity & heading terms `(vx_w, vy_w, sin_yaw, cos_yaw)` consumed by the deterministic linear forward-state predictor (`_linear_forward_predictor`), kept small so revisiting the same spot from a different heading still yields high cosine similarity (dropping novelty sharply).
- **`[26:32]`**: smooth spatial Fourier features (`sin`/`cos` at `10π` rotated deterministically by the predictor, plus `sin` at `2π`).

### Episodic `LocalLociClient` Design

Each episode runs on a **fresh** `LocalLociClient` (with `decay_lambda=0.0` for deterministic, wall-clock-independent multi-seed benchmarks), so novelty measures *within-episode* exploration — spots glow bright electric cyan on first visit and fade to dim slate-gray when revisited. `LociNoveltyTracker` records both:

- **Per-episode metrics**: `stored_states_episode`, merged breadcrumb trail, per-episode mean novelty.
- **Cumulative lifetime metrics**: `total_queries`, `total_stored_states`, `total_candidates`, `peak_client_states`, `mean_episode_states`, and `mean` / `p50` / `p95` / `max` retrieval latency (ms) across all queries.

## Reproduction

Run the full 8-seed × 320-episode pure-NumPy PPO benchmark, convergence plot, hero keyframe, and side-by-side H.264 video from the repository root:

```bash
.venv/bin/python examples/walking_fitness_demo/run_demo.py
```

CLI flags (showing defaults):

- `--seeds 8 --episodes 320 --workers 16 --loci-beta 0.25`
- `--output-dir examples/walking_fitness_demo/output`
- `--skip-video` (train + plot only)
- `--reuse-results` (re-render plots/video from existing `benchmark_results.json` and checkpoints)

Run unit and integration tests (real LOCI engine, zero mocks):

```bash
.venv/bin/pytest tests/test_walking_fitness_demo.py -v
```

## Verified Results

Source: `examples/walking_fitness_demo/output/benchmark_results.json` — **8 seeds (`0..7`) × 320 episodes**, 16 spawned single-threaded-BLAS workers, **`69.81 s`** total training wall time (`β = 0.25`, `max_steps = 120`, `control_substeps = 90`, `step_penalty = -0.005`, `fall_penalty = -5.0`, final window = last 20 episodes).

| Metric | Baseline RL (sparse only) | LOCI-Fitness RL |
|---|---|---|
| Final Goal Solve Rate (mean ± std) | `23.8% ± 41.2%` (6/8 seeds `0%`) | `96.2% ± 4.1%` (all 8 seeds `90–100%`) |
| Final Fall Rate (mean) | `0.6%` | `1.9%` |
| Room Coverage (rooms / 4, mean ± std) | `58.0% ± 29.3%` | `98.3% ± 2.4%` (`1.70×`) |
| Sparse Task Return (mean) | `+5.38` | `+23.70` (`4.40×`, `+72.5 pp` solve gain) |
| Representative Checkpoint (double-median) | seed `0`: `solved=False`, 2/4 rooms, 120 steps | seed `1`: `solved=True`, 4/4 rooms, 46 steps |
| Total LOCI Queries | — | `211,163` (`1,250,980` candidates) |
| Stored `WorldState`s (cumulative / mean per ep / peak) | — | `211,163` / `82.49` / `120` |
| LOCI Retrieval Latency (mean / p50 / p95 / max ms) | — | `0.109` / `0.104` / `0.160` / `7.157` |
| Mean Episode Novelty | — | `0.259` |

## Artifacts

| Path | Description |
|---|---|
| `examples/walking_fitness_demo/robot_scene.py` | Procedural 12-DoF quadruped MJCF, 4-room arena, `TrottingCPGController`, 3D `mjv_initGeom` breadcrumbs |
| `examples/walking_fitness_demo/loci_fitness.py` | `LociNoveltyTracker` wrapping real `LocalLociClient`, `PredictThenRetrieve`, `WorldState`, `QueryStats` |
| `examples/walking_fitness_demo/env.py` | `QuadrupedMazeEnv` Gymnasium wrapper with `mj_ray` sensors and strict reward isolation |
| `examples/walking_fitness_demo/rl_trainer.py` | Pure-NumPy Actor-Critic PPO trainer parallelized across seeds with `multiprocessing` |
| `examples/walking_fitness_demo/visualize.py` | Side-by-side 1280×720 H.264 video renderer, hero keyframe renderer, 2×2 convergence plot |
| `examples/walking_fitness_demo/run_demo.py` | End-to-end CLI entrypoint |
| `examples/walking_fitness_demo/output/walking_fitness_loci_demo.mp4` | 1280×720 H.264 (`yuv420p`, `30 fps`, `22.00 s`, faststart, `6.1M`) side-by-side video (gitignored) |
| `examples/walking_fitness_demo/output/walking_fitness_keyframe.png` | 1280×720 mid-stride hero keyframe with cyan→slate-gray breadcrumb trail (`226K`) |
| `examples/walking_fitness_demo/output/walking_fitness_convergence.png` | 1600×1000 (200 DPI) 2×2 dark editorial convergence & LOCI telemetry figure (`285K`) |
| `examples/walking_fitness_demo/output/benchmark_results.json` | Full per-seed curves, checkpoint metadata, and LOCI telemetry (`355K`) |
| `examples/walking_fitness_demo/output/baseline_policy.npz` | Representative Baseline checkpoint (seed `0`, `26K`) |
| `examples/walking_fitness_demo/output/loci_fitness_policy.npz` | Representative LOCI-Fitness checkpoint (seed `1`, `26K`) |
| `tests/test_walking_fitness_demo.py` | Fast pytest suite covering physics, topology, breadcrumbs, real LOCI, reward isolation, PPO finite-diff grads, and frame rendering |
