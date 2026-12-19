# Unitree G1 Humanoid: "Where is the mug?" (LOCI 0.4.0 vs. VLM-Only)

A reproducible, studio-grade Physical AI demo comparing a **VLM-Only Unitree G1 humanoid** against a **LOCI 0.4.0 + VLM Unitree G1 humanoid** solving a 2-act multi-room object-relocation task inside a sunlit modern architectural loft (`10.0 m × 8.0 m × 3.2 m`) rendered in **Blender 5.3.1 PBR** on Apple M5 Max.

## Quick Start (End-to-End)

Run from the repository root using `.venv/bin/python` (no new dependencies required):

```bash
# 1. Full pipeline: benchmark -> hero still -> animation sequence -> video & 2x2 chart
.venv/bin/python examples/humanoid_mug_demo/run_demo.py

# Fast smoke test: run real LOCI benchmark + render 1 diagnostic frame (frame 435)
.venv/bin/python examples/humanoid_mug_demo/run_demo.py --preview-frame 435
```

### Step-by-Step Reproducible Commands

```bash
# Step 1: Real LOCI 0.4.0 benchmark (12 relocation pairs + static control + trajectory export)
.venv/bin/python examples/humanoid_mug_demo/loci_benchmark.py

# Step 2: Generate the 2400x1350 dark editorial 2x2 benchmark chart
.venv/bin/python examples/humanoid_mug_demo/compose_video.py --chart-only

# Step 3a: Diagnostic preview frame (Blender 5.3.1 EEVEE RT)
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
  --python examples/humanoid_mug_demo/blender_render.py -- --preview-frame 435

# Step 3b: Hero architectural still (1920x1080 Cycles Metal, 96 spp + OIDN)
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
  --python examples/humanoid_mug_demo/blender_render.py -- --hero

# Step 3c: Full split-screen animation frames (0..659 for left & right panels, 640x720 each)
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
  --python examples/humanoid_mug_demo/blender_render.py -- --panel both

# Step 4: Composite HUD overlays & encode 1280x720 30 fps silent H.264 MP4 via ffmpeg
.venv/bin/python examples/humanoid_mug_demo/compose_video.py
```

### Verification Commands

```bash
.venv/bin/pytest tests/test_humanoid_mug_demo.py -v
.venv/bin/ruff check examples/humanoid_mug_demo tests/test_humanoid_mug_demo.py
.venv/bin/ruff format --check examples/humanoid_mug_demo tests/test_humanoid_mug_demo.py
.venv/bin/mypy \
  examples/humanoid_mug_demo/loci_benchmark.py \
  examples/humanoid_mug_demo/compose_video.py \
  examples/humanoid_mug_demo/run_demo.py
```

## Architecture & File Layout

```mermaid
flowchart LR
    A["loci_benchmark.py (.venv + LOCI 0.4.0)"] -->|"benchmark_results.json"| C["compose_video.py (.venv + Pillow + matplotlib)"]
    A -->|"trajectory.json (750 frames @ 30 fps)"| B["blender_render.py (Blender 5.3.1 Metal)"]
    A -->|"trajectory.json"| C
    B -->|"frames_left/*.png (640x720)"| C
    B -->|"frames_right/*.png (640x720)"| C
    B -->|"humanoid_mug_hero.png (1920x1080 Cycles)"| D["output/ Artifacts"]
    C -->|"humanoid_mug_loci_demo.mp4 (1280x720 H.264)"| D
    C -->|"humanoid_mug_benchmark.png (2400x1350)"| D
    E["run_demo.py"] -.->|"orchestrates"| A
    E -.->|"orchestrates"| B
    E -.->|"orchestrates"| C
```

| Path | Role | Git Status |
| :--- | :--- | :--- |
| `examples/humanoid_mug_demo/loci_benchmark.py` | Real LOCI 0.4.0 12-trial relocation benchmark, static control, and 750-frame trajectory generator | Tracked |
| `examples/humanoid_mug_demo/blender_render.py` | Procedural sunlit loft, articulated G1-style humanoid, 3D memory nodes, novelty rings, and mug prop | Tracked |
| `examples/humanoid_mug_demo/compose_video.py` | Editorial HUD compositor, `ffmpeg` H.264 encoder, and `matplotlib` 2×2 benchmark chart generator | Tracked |
| `examples/humanoid_mug_demo/run_demo.py` | End-to-end CLI orchestrator (`--skip-*`, `--preview-frame`, `--engine`, `--samples`) | Tracked |
| `examples/humanoid_mug_demo/output/benchmark_results.json` | Machine-readable benchmark results & per-trial telemetry | Tracked |
| `examples/humanoid_mug_demo/output/trajectory.json` | Shared 750-frame scene layout, mug path, agent poses, and pulse events | Tracked |
| `examples/humanoid_mug_demo/output/humanoid_mug_hero.png` | `1920×1080` Cycles Metal hero render | Tracked |
| `examples/humanoid_mug_demo/output/humanoid_mug_benchmark.png` | `2400×1350` dark editorial 2×2 benchmark chart | Tracked |
| `examples/humanoid_mug_demo/output/humanoid_mug_loci_demo.mp4` | `1280×720`, 30 fps, 25.0 s silent H.264 (`yuv420p`, `faststart`) | Ignored (`.gitignore`) |
| `examples/humanoid_mug_demo/output/frames_*/` | 1,320 intermediate panel PNGs (`0000..0659.png` × 2) | Ignored (`.gitignore`) |
| `examples/humanoid_mug_demo/output/preview_frame.png` | Single diagnostic preview render | Ignored (`.gitignore`) |

## Demo Timeline (`25.0 s`, `750` frames @ `30 fps`)

| Phase | Frames | Time | What Happens |
| :--- | :---: | :---: | :--- |
| **Act 1: Initial Patrol** | `0–149` | `0.0–5.0 s` | Terracotta mug rests on the marble **Kitchen Island**. Both humanoids patrol all 4 rooms in unison; the right agent inserts real `WorldState` entries and displays glowing cyan 3D memory nodes. |
| **Transition: Mug Moved** | `150–209` | `5.0–7.0 s` | Camera eases overhead as the mug arcs along a dashed glowing transfer path from **Kitchen Island → Home Office Desk**. |
| **Act 2: "Where is the mug?"** | `210–659` | `7.0–22.0 s` | **LOCI + VLM (right)** queries spatial memory for the mug prototype, checks the Kitchen Island (`novelty > 0.12` → VLM #1), skips unchanged rooms (`0` VLM calls), detects the mug at the Home Office Desk (`novelty > 0.12` → VLM #2), arrives near `t ≈ 14.5 s`, and holds. **VLM-Only (left)** re-patrols room-by-room calling the VLM on every frame (time-compressed to arrive near `t ≈ 21.5 s`). |
| **Summary Banner** | `660–749` | `22.0–25.0 s` | Final frame (`659`) gently zooms (`1.00 → 1.03`) behind a frosted-glass summary card populated directly from `benchmark_results.json`. |

## Measurement Honesty Policy

This demo separates **live measured LOCI runtime telemetry** from **synthetic inputs and modeled VLM costs**:

- **100% Real & Measured (zero mocks):**
  - `LocalLociClient`, `WorldState`, 4D Hilbert encoding (`loci.spatial.hilbert`, Rust `loci_core` extension active when installed), `PredictThenRetrieve`, cosine `prediction_novelty` scoring, and `QueryStats` inspection.
  - All query latencies (`mean`, `p50`, `p95` ms) measured live with `time.perf_counter()`.
  - `LocalLociClient.last_query_stats.hilbert_ids_in_filter` reports `0` on the in-memory backend (range conditions filter directly while `_hilbert_cover_is_empty` validates bucket overlap); it is logged verbatim without fabricating counts.
- **Explicitly Synthetic / Modeled:**
  - **Scene embeddings:** Deterministic 128-dim L2-normalized scene-feature vectors (`[0:48]` room/material signature, `[48:80]` viewpoint/gaze Fourier encoding, `[80:104]` static landmarks, `[104:128]` terracotta mug signature) with small seeded illumination jitter (`σ ≈ 0.015`) on Act 2 re-observations so the benchmark runs reproducibly offline with no camera stream or API keys.
  - **Frontier VLM cost & latency:** Modeled constants of `1.2 s/call` and `$0.004/call`, explicitly labeled in `benchmark_results.json`, HUD subtitles, chart footnotes, and the table below.

## Measured Benchmark Results

All metrics below are copied verbatim from [`output/benchmark_results.json`](output/benchmark_results.json) (seed `20261219`, `LocalLociClient`, Rust `loci_core` active for both Hilbert encoding and sharding).

### 12-Trial All-Pairs Relocation Suite (`4 × 3 = 12` ordered pairs)

| Metric | Value | Source |
| :--- | :---: | :--- |
| LOCI Version / Rust `loci_core` | `0.4.0` (`rust_hilbert_active=True`, `rust_sharding_active=True`) | Live runtime |
| Vector Dim / Spatial Resolution / Novelty Threshold | `128` / `4` / `0.12` | Config |
| Recall Accuracy (12 pairs) | `12/12` (`100.0%`) | Real cosine retrieval |
| Total VLM Calls (VLM-Only vs. LOCI + VLM) | `234` vs. `24` (`210` saved, **`89.74%`**) | Measured call counts |
| Total Navigation Steps (VLM-Only vs. LOCI + VLM) | `234` vs. `108` (`53.85%` saved) | Measured waypoint counts |
| LOCI Query Latency (`mean` / `p50` / `p95`) | `0.09045 ms` / `0.08592 ms` / `0.11123 ms` (`min 0.07437 ms`, `max 0.15758 ms`) | Live `time.perf_counter()` |
| Total `WorldState` Inserts / Queries | `456` / `120` | Real `LocalLociClient` |
| Cumulative Modeled Latency\* (VLM-Only vs. LOCI + VLM) | `280.8 s` vs. `28.81086 s` (`251.9891 s` saved) | Modeled `1.2 s/call` + measured LOCI |
| Cumulative Modeled Cost\* (VLM-Only vs. LOCI + VLM) | `$0.936` vs. `$0.096` (`$0.840` saved) | Modeled `$0.004/call` |

### Featured Scenario (`kitchen_island → home_office`) & Static Control

| Scenario | VLM-Only Calls | LOCI + VLM Calls | Calls Saved | Steps (VLM vs. LOCI) | Novelty (Static Max / Missing / Found) | LOCI Latency (`mean` / `p50` / `p95`) | Modeled Latency\* (VLM vs. LOCI) | Modeled Cost\* (VLM vs. LOCI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Featured: `kitchen_island → home_office` | `33` | `2` | **`93.94%`** | `33` vs. `6` (`81.82%` saved) | `0.01537` / `0.2578` / `0.25278` | `0.09394` / `0.08783` / `0.10841 ms` | `39.6 s` vs. `2.40066 s` (`37.1993 s` saved) | `$0.132` vs. `$0.008` (`$0.124` saved) |
| Control: Static Unchanged (`kitchen_island`, `mug_moved=False`) | n/a (`0`) | `0` (`0` spikes) | n/a | `36` queries (`36` states) | `min 0.00823` / `mean 0.01331` / `max 0.01896` | `0.07263` / `0.07687` / `0.08852 ms` | n/a | `$0.000` |

In the featured run, pure cosine retrieval with a mug-prototype query (zero metadata shortcut) recalled `kitchen_island` with score `0.66063` in `0.0845 ms`, triggering `missing_mug` at frame `286` (`novelty = 0.2578`), skipping 4 unchanged views (`match` ticks at frames `234`, `260`, `373`, `403`), and locating the mug (`found_mug`) at `home_office` on frame `435` (`novelty = 0.25278`).

\* Modeled frontier VLM constants: `1.2 s/call`, `$0.004/call` (not live API calls).

## Hardware & Render Notes

Target workstation tested for this demo:

- **Hardware:** Apple M5 Max, 128 GB unified memory, 40-core Metal GPU.
- **Blender:** **Blender 5.3.1** (`/Applications/Blender.app/Contents/MacOS/Blender`).
  - **Animation sequence (`--panel both`):** `BLENDER_EEVEE` (`use_raytracing=True`, `ray_tracing_method='SCREEN'`, `use_fast_gi=True`, `GLOBAL_ILLUMINATION`, `taa_render_samples=16`, `AgX - Medium High Contrast`) renders `660 × 2 = 1,320` frames at `640×720` in a single Blender process.
  - **Hero still (`--hero`):** `CYCLES` on `METAL` (`Apple M5 Max (GPU - 40 cores)`, `96` adaptive samples, `OPENIMAGEDENOISE`, `RGB_ALBEDO_NORMAL`) at `1920×1080`.
  - Pass `--engine cycles` or `--engine eevee` and `--samples <N>` to override defaults.
- **Blender 5.3.1 API compatibility:** Avoids deprecated `mat.use_nodes = True`, uses `ShaderNodeTexSky.sky_type = 'MULTIPLE_SCATTERING'` (`'NISHITA'` was removed), uses `OPENIMAGEDENOISE` on macOS, configures `scene.compositing_node_group` with socket-based `CompositorNodeGlare` inputs, and uses `mesh.polygons.foreach_set('use_smooth', ...)`.
- **Video encoding:** `/opt/homebrew/bin/ffmpeg` (`libx264`, `-preset slow -crf 19 -pix_fmt yuv420p -movflags +faststart`, silent `1280×720`, `30 fps`). Frames `660–749` hold frame `659` with a gentle `1.00 → 1.03` zoom and the frosted-glass summary card composited in Python.
- **Typography:** Uses macOS system fonts `Avenir Next.ttc` (editorial headings) and `Menlo.ttc` (tabular monospace telemetry), with safe fallback to `HelveticaNeue.ttc` and Pillow's default font.

## License

Apache-2.0 — see repository [LICENSE](../../LICENSE).
