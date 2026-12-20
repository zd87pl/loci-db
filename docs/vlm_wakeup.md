# Novelty-Triggered VLM Wakeup Gate

Calling a vision-language model (VLM) on every camera frame is expensive in latency, compute, and API cost, even when a room or scene is mostly static. `NoveltyVLMGate` sits in front of your VLM (or any heavy downstream perception callback) and uses LOCI's spatial-temporal `PredictThenRetrieve` novelty score to wake the VLM only when something genuinely new, moved, or removed happens.

The gate runs fully in-process on `LocalLociClient` with no external services, no network calls, and no `qdrant_client` import on load.

## Architecture

Each incoming observation `(frame, xyz, t, embedding)` passes through a deterministic, sub-millisecond state machine before the callback is ever invoked:

```mermaid
flowchart TD
    IN["Incoming observation<br/>(frame, xyz, t, embedding)"] --> VAL["Validate inputs &<br/>lazily init LocalLociClient"]
    VAL --> CELL["Map xyz to spatial cell<br/>(cell_resolution)"]
    CELL --> NOV["PredictThenRetrieve novelty<br/>('latest' or 'historical' window)"]
    NOV --> WARM{"frame_index &lt; warmup_frames?"}
    WARM -- yes --> SEED["Seed memory silently"] --> RET_W["GateDecision(triggered=False,<br/>reason='warmup')"]
    WARM -- no --> HYST{"Cell armed?<br/>(Schmitt trigger)"}
    HYST -- no --> REARM{"novelty <=<br/>reset_threshold?"}
    REARM -- yes --> ARM["Re-arm cell"] --> RET_B
    REARM -- no --> RET_H["GateDecision(triggered=False,<br/>reason='hysteresis')"]
    HYST -- yes --> THR{"novelty >=<br/>trigger_threshold?"}
    THR -- no --> RST["Reset debounce streak<br/>(optional remember_familiar)"] --> RET_B["GateDecision(triggered=False,<br/>reason='below_threshold')"]
    THR -- yes --> GCD{"Global cooldown<br/>active?"}
    GCD -- yes --> RET_G["GateDecision(triggered=False,<br/>reason='cooldown')"]
    GCD -- no --> CCD{"Per-cell cooldown<br/>active?"}
    CCD -- yes --> RET_C["GateDecision(triggered=False,<br/>reason='cell_cooldown')"]
    CCD -- no --> DEB{"streak + 1 >=<br/>min_consecutive_frames?"}
    DEB -- no --> RET_D["GateDecision(triggered=False,<br/>reason='debounce')"]
    DEB -- yes --> CB["Derive cell ROI (if derive_roi) &<br/>invoke on_novelty(frame, xyz, t, novelty, roi)"]
    CB --> LEARN["Remember state (if remember_on_wakeup),<br/>or disarm cell (if False); start cooldowns"]
    LEARN --> RET_T["GateDecision(triggered=True,<br/>reason='triggered')"]
```

### Decision Reasons

Every call to `observe()` or `observe_async()` returns a frozen `GateDecision` with one of seven `reason` values:

| Reason | `triggered` | Meaning |
|:--|:--:|:--|
| `"triggered"` | `True` | All guards passed and `on_novelty` was invoked. |
| `"warmup"` | `False` | Frame fell within `warmup_frames`; seeded into memory silently. |
| `"below_threshold"` | `False` | Novelty score was below `trigger_threshold`; debounce streak reset. |
| `"hysteresis"` | `False` | Cell was disarmed after a prior wakeup and novelty has not yet fallen to `reset_threshold`. |
| `"debounce"` | `False` | Novelty exceeded `trigger_threshold`, but fewer than `min_consecutive_frames` consecutive frames agreed. |
| `"cooldown"` | `False` | Suppressed by global `cooldown_ms` or `cooldown_frames`. |
| `"cell_cooldown"` | `False` | Suppressed by per-cell `cell_cooldown_ms` or `cell_cooldown_frames`. |

When suppressed by `"debounce"`, `"cooldown"`, or `"cell_cooldown"`, the gate does **not** learn the observation into memory and does **not** disarm the cell, so a persistent change can still trigger once the guard clears. Note that `"hysteresis"` only applies when `remember_on_wakeup=False` (when `remember_on_wakeup=True`, the cell stays armed so consecutive distinct transitions like `A -> B -> C` still trigger). Once a disarmed cell drops to `novelty_score <= reset_threshold`, it re-arms and returns `reason="below_threshold"`.

## Quick Start

`NoveltyVLMGate` and its dataclasses are lazily exported from the top-level `loci` package (importing them does not import `qdrant_client`):

```python
from loci import GateConfig, NoveltyVLMGate, ROI


def call_vlm(frame, xyz, t_ms: int, novelty: float, roi: ROI | None) -> str:
    # Replace with your VLM call, cropping to `roi` when desired.
    return f"VLM inspected cell={roi.cell if roi else None} (novelty={novelty:.2f})"


config = GateConfig(
    trigger_threshold=0.25,
    reset_threshold=0.15,
    min_consecutive_frames=2,
    novelty_mode="latest",
)
gate = NoveltyVLMGate(on_novelty=call_vlm, config=config)

decision = gate.observe(
    frame=my_frame,
    xyz=(0.25, 0.30, 0.55),
    t=1_000,
    embedding=my_embedding,  # non-empty sequence of finite floats
)
if decision.triggered:
    print(decision.callback_result, decision.roi)

print(gate.stats.to_dict())
```

### Async Callbacks

For async VLM clients, use `await gate.observe_async(...)`, which supports both coroutine and synchronous callbacks. Calling synchronous `gate.observe(...)` with a callback that returns an awaitable raises `TypeError` directing you to `observe_async()`.

### Custom Client and Overrides

- Pass an existing (even pre-populated) `LocalLociClient` as `client=...` to share memory with the rest of your pipeline. If `client` is omitted, the gate lazily constructs `LocalLociClient(vector_size=len(embedding))` on the first valid `observe()` call.
- Pass keyword overrides directly to `NoveltyVLMGate(config=base, trigger_threshold=0.30)`; unknown override names raise `TypeError`.
- Supply `roi=...` to override the auto-derived spatial `ROI`, or set `derive_roi=False` to pass `roi=None`.
- Set `callback_error_policy="raise"` (default) to skip learning and re-raise callback failures so the frame can be retried, or `"suppress"` to log a warning, increment `stats.callback_errors`, populate `decision.callback_error`, and still return `triggered=True`.

## Parameter Rationale

| Parameter | Default | Role and Tuning Guidance |
|:--|:--:|:--|
| `trigger_threshold` | `0.25` | Minimum novelty in `(0, 1]` to arm a trigger. Lower catches subtler changes; raise if sensor noise triggers wakeups. |
| `reset_threshold` | `0.15` | Schmitt-trigger re-arm floor in `[0, trigger_threshold]`. Keeping a gap below `trigger_threshold` stops flapping when novelty hovers near the boundary. |
| `min_consecutive_frames` | `1` | Debounce count (`>= 1`). Set to `2`–`3` to reject single-frame glitches (flicker, insects, brief occlusion) while keeping onset delay to a few frames. |
| `cooldown_ms` / `cooldown_frames` | `0` / `0` | Global rate limit after any wakeup (time- or frame-based). Useful when downstream VLM throughput or spend is capped globally. |
| `cell_cooldown_ms` / `cell_cooldown_frames` | `0` / `0` | Per-spatial-cell rate limit after a wakeup in that cell. Prevents repeated calls on one busy zone without blinding the gate to changes elsewhere in the room. |
| `novelty_mode` | `"latest"` | `"latest"` queries the exact most recently learned state (`search_time_window_ms=(last_learned_t, last_learned_t)`) so additions, moves, **and removals/reversions** all trigger. `"historical"` queries all stored history, treating previously seen states (such as an empty floor after a chair is removed) as familiar. |
| `spatial_radius` | `0.15` | Half-width in normalized `[0, 1]` coordinates around `xyz` used for neighborhood retrieval. |
| `cell_resolution` | `8` | Grid subdivisions per axis for discretizing `xyz` into `(ix, iy, iz)` cells (`per_cell_state=True`) and computing default cell `ROI` bounds `[i/res, (i+1)/res]`. Higher isolates adjacent zones more tightly. |
| `warmup_frames` | `0` | Initial frames seeded silently into memory without calling the VLM (independent of `remember_familiar` and `remember_on_wakeup`). Useful when starting from an empty store. |
| `remember_on_wakeup` | `True` | Inserts the triggering observation into memory so subsequent identical frames immediately drop to low novelty and stay quiet. |
| `remember_familiar` | `False` | Optionally records `below_threshold` frames (off by default to keep memory compact and fast). |
| `derive_roi` | `True` | On triggered frames (when no custom `roi` is supplied), attaches the triggered cell's clamped `ROI` bounding box and `cell` tuple for cropped VLM inspection. |
| `per_cell_state` | `True` | Tracks hysteresis, debounce, cooldown, and `last_learned_t` independently per spatial cell. Set `False` to share a single gate state globally. |
| `callback_error_policy` | `"raise"` | `"raise"` skips `remember_on_wakeup` and re-raises; `"suppress"` records the error on `GateDecision` and `GateStats` without aborting the stream. |
| `predictor_fn` | `None` | Optional world-model predictor passed to `PredictThenRetrieve` (defaults to identity). |
| `calibrator` | `None` | Optional novelty calibrator passed through to `PredictThenRetrieve`. |
| `retrieval_limit` | `5` | Number of nearest neighbors fetched per novelty check. |
| `latency_window` | `10_000` | Rolling window size for `GateStats` latency percentiles (`latency_p50_ms`, `latency_p99_ms`, `latency_mean_ms`). |

### Why `novelty_mode="latest"` Matters

Suppose a chair stands at `(0.45, 0.72, 0.30)` from frame 0, is moved away later, and the camera sees the empty floor behind it:

- In `"historical"` mode, if the empty floor was ever seen earlier in memory, the nearest historical analog matches closely and novelty stays low — the removal can be missed.
- In `"latest"` mode, the gate tracks `last_learned_t` per cell and restricts retrieval to that exact latest learned timestamp, so reverting to an earlier state still produces a high novelty score and wakes the VLM.

### Hysteresis and `remember_on_wakeup=False`

When `remember_on_wakeup=True`, memorizing the new object naturally drops novelty on the next frame. When `remember_on_wakeup=False` (for example, when only the VLM decides whether to persist an event), the Schmitt trigger disarms the cell after triggering and keeps suppressing frames until novelty drops to or below `reset_threshold`, preventing repeated wakeups on the same unresolved novelty spike.

## Runnable Demo

[`examples/vlm_wakeup_demo.py`](../examples/vlm_wakeup_demo.py) runs a deterministic, zero-external-service simulation (`seed=42`) over 1,000 frames at 1 fps (~16.7 min) with 64-d unit embeddings, Gaussian sensor noise (`noise_sigma=0.02`), three monitored zones (`desk` at `(0.25, 0.30, 0.55)`, `shelf` at `(0.65, 0.45, 0.40)`, `chair` at `(0.45, 0.72, 0.30)`), five single-frame transient glitches to exercise debounce, and three real persistent changes (mug placed on desk, box moved onto shelf, chair removed):

```bash
python examples/vlm_wakeup_demo.py
python examples/vlm_wakeup_demo.py --json
```

Demo `GateConfig` parameters: `trigger_threshold=0.25`, `reset_threshold=0.12`, `min_consecutive_frames=2`, `cooldown_ms=5000`, `cell_cooldown_ms=10000`, `spatial_radius=0.15`, `cell_resolution=8`, `novelty_mode="latest"`, `warmup_frames=3`, `remember_on_wakeup=True`, `per_cell_state=True`, `derive_roi=True`, `scene_id="room_monitor_demo"`, `vector_size=64`.

### Measured Output

```text
LOCI Novelty-Triggered VLM Wakeup Gate Demo
===========================================
Stream:             1000 frames @ 1 fps (~16.7 min, 64-d unit vecs, seed=42)
Real changes:       3 persistent  (+ 5 single-frame transient glitches)
VLM calls made:     3 / 1000
VLM calls saved:    997 (99.7%)
Change recall:      3/3 (100.0%, within 3 frames)
False wakeups:      0
Gate latency (ms):  p50=0.0363  p99=0.0570  mean=0.0371

Per-event detections:
  Event                  Onset Trigger Delay Novelty  ROI Cell
  ---------------------- ----- ------- ----- -------  -----------
  mug_placed_on_desk       228     229     1  0.4321  (2, 2, 4)
  box_moved_onto_shelf     548     549     1  0.4211  (5, 3, 3)
  chair_removed            823     824     1  0.4403  (3, 5, 2)

Suppression breakdown:
  below_threshold:  986
  hysteresis:       0
  debounce:         8
  cooldown:         0
  cell_cooldown:    0
  warmup:           3

Transient glitches rejected:
  frame  93 (desk , lighting_flicker): novelty=0.5654 -> debounce
  frame 368 (shelf, passing_insect  ): novelty=0.6819 -> debounce
  frame 473 (shelf, brief_shadow    ): novelty=0.6076 -> debounce
  frame 678 (desk , specular_glare  ): novelty=0.5701 -> debounce
  frame 928 (chair, passing_insect  ): novelty=0.5800 -> debounce
```

`debounce` counts 8 frames: the 5 single-frame transient glitches plus the 3 onset frames of the real changes (each real change triggered 1 frame later on `onset + 1`). Total accounting: `986 + 0 + 8 + 0 + 0 + 3 + 3 = 1000`. The chair removal at frame 823 triggers cleanly because `novelty_mode="latest"` compares against the latest learned state rather than the earlier empty-floor memory. All embeddings are synthetic deterministic vectors and no live VLM API is called; timings vary slightly by machine.

## Mapping to ESP32 / LOCUS Firmware

The same novelty-gating primitive exists directly on the [LOCUS hardware co-processor](../firmware/locus-fw/README.md) over the binary PT-ISA v0.1 protocol:

- **Opcode**: `PT_OP_NOVELTY = 0x03` in [`firmware/locus-fw/components/pt_core/include/pt_isa.h`](../firmware/locus-fw/components/pt_core/include/pt_isa.h).
- **Request wire struct**: packed `pt_novelty_req_t` (385 bytes) containing the observed `pt_record_t`, a `has_pred` flag (`uint8_t`), and an optional `int8_t pred[PT_EMB_DIM]` world-model prediction vector.
- **Handler & reply**: in [`firmware/locus-fw/components/pt_core/pt_proto.c`](../firmware/locus-fw/components/pt_core/pt_proto.c), `PT_OP_NOVELTY` invokes `pt_novelty(p->eng, &obs, pl[sizeof obs] ? pred : NULL, &nov)` and returns a 2-byte reply payload `[status, nov]` where `nov` is a `uint8_t` in `0..255`.
- **Scoring detail**: in [`firmware/locus-fw/components/pt_core/pt_engine.c`](../firmware/locus-fw/components/pt_core/pt_engine.c), `sim_to_novelty(c)` maps cosine similarity `c` in `[-1, 1]` to `(uint8_t)((1.0f - c) * 127.5f + 0.5f)` (`0` = identical, `255` = opposite; when `pred` is omitted and no neighbor exists within `novelty_radius_mm`, `novelty_vs_memory()` returns `255`). Normalize with `nov / 255.0` before comparing to a `[0.0, 1.0]` threshold. Note that Python's `PredictThenRetrieve` clamps cosine similarity to `[0, 1]` and returns `1.0 - best_cosine`, so orthogonal embeddings score `1.0` in Python vs. `128/255` (~`0.50`) on LOCUS.
- **On-device latency** (from [`firmware/locus-fw/RESULTS.md`](../firmware/locus-fw/RESULTS.md), ESP32-P4 bench build, 98,304 records, 300 mm neighborhood): **53 µs p50 / 101 µs p99** with an empty memtable (55 µs p50 / 104 µs p99 with 512 entries in the memtable).
- **Thin-client / co-processor gating**: a host can poll `PT_OP_NOVELTY` (or read the automatic `novelty` byte returned by `PT_OP_REMEMBER` in `pt_remember_resp_t`), normalize `nov / 255.0`, and run the exact same threshold, hysteresis, debounce, and cooldown rules before waking a remote VLM.

## See Also

- [`loci/vlm_wakeup.py`](../loci/vlm_wakeup.py) — gate implementation
- [`examples/vlm_wakeup_demo.py`](../examples/vlm_wakeup_demo.py) — runnable 1,000-frame demo
- [`tests/test_vlm_wakeup.py`](../tests/test_vlm_wakeup.py) — unit and integration tests
- [`docs/NOVELTY.md`](NOVELTY.md) — novelty claims vs. prior art
- [`docs/WORLD_MODEL_INTEGRATION.md`](WORLD_MODEL_INTEGRATION.md) — world-model integration guides
