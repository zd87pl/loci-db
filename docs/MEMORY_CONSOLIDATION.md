# Online Two-Tier Spatial Anchor Memory

`loci.temporal.anchors` adds an online, deterministic, zero-wall-clock memory consolidation layer that turns high-rate repeated observations into compact, persistence-gated spatial anchors with Ebbinghaus decay and forgetting.

It is exported from both `loci` (`AnchorMemory`, `AnchorPolicy`) and `loci.temporal` (`AnchorMemory`, `AnchorPolicy`, `AnchorStats`, `ConsolidationReport`, `NoveltyResult`, `ObservationResult`, `SpatialAnchor`).

## Two-tier architecture

```mermaid
flowchart LR
  OBS["WorldState<br/>(x, y, z, t, vector, scene_id)"] --> MATCH{"Matches live anchor<br/>(cos >= merge_similarity)?"}
  MATCH -->|"Yes"| REINF["Reinforce anchor in place<br/>O(1) running centroid + strength boost"]
  MATCH -->|"No"| STALE{"Stale for ring_window_ms?"}
  STALE -->|"Yes"| EVICT["Evict (not buffered)"]
  STALE -->|"No"| BUF["Tier 1: Working ring buffer<br/>(ring_capacity, ring_window_ms)"]
  BUF --> GATE{"min_hits AND min_persist_ms?"}
  GATE -->|"No"| KEEP["Remain buffered<br/>(novelty.is_persistent_novel = False)"]
  GATE -->|"Yes"| PROM["Score novelty, then promote<br/>Tier 2: SpatialAnchor"]
  PROM --> DECAY["Ebbinghaus decay & compaction<br/>(prune forgotten, merge duplicates, enforce caps)"]
  REINF --> DECAY
```

1. **Tier 1 — Working ring buffer**: A bounded `deque(maxlen=ring_capacity)` holding observations that do not yet match a live anchor and fall within `ring_window_ms` of the logical clock.
2. **Tier 2 — Long-term `SpatialAnchor`s**: Keyed strictly by `(scene_id, cell_id)` (3D Hilbert cell) by default. Candidate clusters are promoted only when they satisfy **both** `min_hits` and `min_persist_ms`. Once promoted, matching observations reinforce and update the anchor's float64 running centroid directly, bypassing the ring buffer.
3. **Ebbinghaus decay, forgetting, and compaction**: Each anchor maintains a `strength` checkpointed at `strength_ms` so repeated queries never double-decay. Forgotten anchors (`strength < forget_threshold`), duplicate anchors (`cosine >= merge_similarity`), and cap overflows (`max_anchors_per_cell`, `max_anchors`) are pruned during maintenance.
4. **Anchor-based novelty**: Evaluates observations against live anchors and candidate buffer clusters without relying on a single previous frame per cell, suppressing transient bursts and exit afterimages.

No wall-clock calls are made anywhere in `AnchorMemory`. An internal monotonic logical clock (`_clock_ms`) advances from `state.timestamp_ms` and explicit `now_ms` arguments passed to mutating methods. Thread safety is provided via `threading.RLock`.

### How it complements existing modules

| Module / class | Scope | Role alongside `AnchorMemory` |
|:--|:--|:--|
| [`loci/temporal/consolidation.py`](../loci/temporal/consolidation.py) | Offline, epoch-boundary | Folds raw epochs outside `raw_window_epochs` into per-scene k-means centroids in `{prefix}loci_summary`. `AnchorMemory` runs online per observation instead of waiting for epoch boundaries. |
| [`loci/temporal/decay.py`](../loci/temporal/decay.py) | Score-level decay | Provides `lambda_from_half_life()` and `decay_score()`, reused directly by `AnchorMemory` for anchor strength decay. |
| [`loci/temporal/retention.py`](../loci/temporal/retention.py) | Storage purging | Deletes raw points older than an epoch-aligned cutoff (`max_epochs` / `max_age_ms`). `AnchorMemory` forgets low-strength anchors continuously via Ebbinghaus decay. |
| [`loci/retrieval/novelty.py`](../loci/retrieval/novelty.py) (`NoveltyCalibrator`) | Statistical calibration | Maps `predict_and_retrieve` best-match scores to `[0, 1]` via a running z-score logistic squash. `AnchorMemory.novelty()` adds spatial persistence gating (instant vs `is_persistent_novel`). |

## Quickstart

### Standalone `AnchorMemory`

```python
from loci import AnchorMemory, AnchorPolicy, WorldState

policy = AnchorPolicy(
    min_hits=3,
    min_persist_ms=2_000,
    spatial_order=4,
    merge_similarity=0.85,
    base_half_life_ms=3_600_000.0,
    stability_growth=0.5,
)
memory = AnchorMemory(policy)

state = WorldState(
    x=0.25, y=0.50, z=0.25,
    timestamp_ms=1_700_000_000_000,
    vector=[1.0, 0.0, 0.0, 0.0],
    scene_id="studio_room",
)

obs = memory.observe(state)          # ObservationResult(action="buffered"|"promoted"|"reinforced"|"evicted", ...)
peek = memory.novelty(state)         # Strictly read-only NoveltyResult
live = memory.anchors()              # Detached SpatialAnchor snapshots (use .to_world_state())
report = memory.consolidate()        # ConsolidationReport (full two-tier cycle)
stats = memory.stats()               # Read-only AnchorStats telemetry
```

See [`examples/memory_consolidation.py`](../examples/memory_consolidation.py) for a complete runnable walkthrough (warm-up, transient walk-through with zero exit afterimage, persistent move detection, Ebbinghaus decay, and final compression stats).

### Optional `LocalLociClient` integration

`LocalLociClient` accepts an optional trailing `anchor_policy: AnchorPolicy | None = None` parameter:

```python
from loci import AnchorPolicy, LocalLociClient, WorldState

client = LocalLociClient(
    vector_size=64,
    anchor_policy=AnchorPolicy(min_hits=3, min_persist_ms=2_000),
)

client.insert(state)                         # Also calls anchor_memory.observe(state)
client.insert_batch([state_a, state_b])      # Observes batch sorted by ascending timestamp_ms
novelty = client.anchor_novelty(state)       # Read-only; raises ValueError if unconfigured
report = client.consolidate_anchors()        # Runs consolidate(); raises ValueError if unconfigured
memory = client.anchor_memory                # AnchorMemory instance, or None if unconfigured
```

- When `anchor_policy=None` (the default), there is **zero behavior change** on `LocalLociClient`.
- Raw store writes, `RetentionPolicy`, and `ConsolidationPolicy` behave identically when `anchor_policy` is set.
- `LociClient` and `AsyncLociClient` (Qdrant and Cloud backends) are untouched.

## Mechanics

### Ebbinghaus decay and spaced repetition

Each anchor's effective half-life grows logarithmically with its reinforcement count (`hit_count`), capped at `max_half_life_ms`:

$$h_{\text{eff}}(n) = \min\!\Big(h_{\max},\; h_{\text{base}} \cdot \big(1 + g \cdot \ln(1 + \max(0, n - 1))\big)\Big)$$

where $h_{\text{base}}$ is `base_half_life_ms`, $h_{\max}$ is `max_half_life_ms`, $g$ is `stability_growth`, and $n$ is `hit_count`. Setting `stability_growth=0.0` reduces exactly to constant-rate exponential decay.

Decay reuses `loci.temporal.decay`:

$$\lambda_{\text{eff}} = \texttt{lambda\_from\_half\_life}(h_{\text{eff}}) = \frac{\ln 2}{h_{\text{eff}}}$$

$$\text{strength}(t) = \texttt{decay\_score}(s_0, \Delta t, \lambda_{\text{eff}}) = s_0 \cdot \exp\!\big(\max(-\lambda_{\text{eff}} \cdot \Delta t,\; -700.0)\big)$$

with $\Delta t = \max(0,\; \text{now\_ms} - \text{strength\_ms})$.

- **Checkpointing**: Mutating reinforcement and pruning update `strength_ms` after decaying, preventing double-decay.
- **Out-of-order safety**: Clamping $\Delta t \ge 0$ ensures older timestamps never un-decay an anchor. Direct live-anchor matching runs before stale-on-arrival eviction so out-of-order anchor hits still reinforce without un-decaying, while unmatched stale hits are evicted without taking a buffer slot.
- **Reinforcement**: Matching observations decay the anchor to `ref_now`, add `reinforce_boost` clamped to `1.0`, update the float64 running centroid (position, confidence, vector; vectors with norm `<= 1e-12` are treated as zero similarity), and increment `hit_count`.
- **Read-only inspection**: `novelty()`, `anchors()`, and `stats()` never mutate internal state or counters; `anchors()` returns detached copies (`to_world_state()` deep-copies `metadata`).

### Score-before-promote novelty semantics

When an incoming observation does not match a live anchor, `AnchorMemory.observe()` forms its candidate buffer cluster and computes `NoveltyResult` **before** promoting and clearing that cluster:

- `score = 1.0 - max(0.0, best_similarity)` when a live anchor exists (or `1.0` if none exists). When `weight_novelty_by_strength=True`, `max(0.0, best_similarity)` is multiplied by the anchor's decayed strength first.
- `is_novel = score >= novelty_threshold`.
- `is_persistent_novel = (not matched_live) and (candidate_hits >= min_hits) and (candidate_dwell_ms >= min_persist_ms) and is_novel`.
- `persistent_score = score` when `meets_persistence` holds, otherwise `0.0`.

Because scoring happens before promotion, the confirming observation fires `is_persistent_novel=True` and then immediately promotes the pattern (when `auto_consolidate=True`). Subsequent observations matching that anchor reinforce it directly (`action="reinforced"`, `is_persistent_novel=False`).

### `consolidate()` vs `compact()`

| Method | Ring-buffer expiry | Cluster promotion | Decay & forget | Merge duplicates | Enforce caps |
|:--|:--:|:--:|:--:|:--:|:--:|
| `consolidate(*, now_ms=None)` | Yes | Yes | Yes | Yes | Yes |
| `compact(*, now_ms=None)` | No | No | Yes | Yes | Yes |

Use `consolidate()` to run the full two-tier cycle (for example when `auto_consolidate=False`, or after advancing logical time). Use `compact()` for anchor-tier maintenance only (`promoted=0`, `evicted=0`).

### Strict `(scene_id, cell_id)` vs opt-in `match_neighbor_cells=True`

Coordinates are encoded on a 3D Hilbert curve using `loci_core.encode_hilbert_3d` when the native Rust extension is installed and `spatial_order <= 21`, falling back to a cached `HilbertCurve(p=order, n=3)` with Python banker's rounding (bit-for-bit identical to Rust `round_ties_even`).

- **Strict mode (`match_neighbor_cells=False`, default)**: Live-anchor lookup, buffer clustering, and duplicate merging operate strictly within the exact `(scene_id, cell_id)` key.
- **Neighbor mode (`match_neighbor_cells=True`, opt-in)**: Expands live-anchor lookup, candidate buffer clustering, and duplicate merging across the 1-ring of adjacent 3D Hilbert grid cells (up to 27 cells, Chebyshev distance `<= 1`). Exact `cell_id` matches win similarity ties, and clustering checks Chebyshev distance `<= 1` against the cluster centroid grid cell to avoid unbounded transitive chaining. Centroid drift updates the anchor's indexed cell (`_reindex_anchor_cell`).

**Trade-off**: `match_neighbor_cells=True` eliminates cell-boundary splitting under pose jitter, but it collapses an object that genuinely shifts by 1 adjacent grid cell with the same embedding (`cosine >= merge_similarity`) into the existing anchor instead of registering a new anchor. Keep the strict default when single-voxel displacement must trigger novelty.

## `AnchorPolicy` parameters

All fields are validated in `__post_init__` on the frozen `AnchorPolicy` dataclass:

| Parameter | Default | Description |
|:--|:--|:--|
| `ring_capacity` | `256` | Maximum pending observations held in the working ring buffer (`>= 1`). |
| `ring_window_ms` | `30_000` | Max age in ms for buffered entries relative to logical `now_ms` (`0` disables age expiry). |
| `min_hits` | `3` | Minimum cluster observations required for promotion (`>= 1`). |
| `min_persist_ms` | `2_000` | Minimum cluster dwell (`max_ts - min_ts`) in ms required for promotion (`0` = hits-only). |
| `spatial_order` | `4` | 3D Hilbert resolution order in `[1, 21]` (`order=4` is a `16 x 16 x 16` grid). |
| `merge_similarity` | `0.85` | Minimum cosine similarity in `(0, 1]` to match an anchor or merge entries. |
| `novelty_threshold` | `0.35` | Novelty score threshold in `[0, 1]` for `is_novel` and `is_persistent_novel`. |
| `base_half_life_ms` | `3_600_000.0` | Base decay half-life in ms (1 hour, `> 0`). |
| `stability_growth` | `0.5` | Ebbinghaus multiplier on `log1p(hit_count - 1)` (`0.0` = constant exponential decay). |
| `max_half_life_ms` | `86_400_000.0` | Upper bound on effective half-life in ms (24 hours, `>= base_half_life_ms`). |
| `reinforce_boost` | `0.35` | Strength added on direct reinforcement before clamping to `1.0` (`[0, 1]`). |
| `forget_threshold` | `0.1` | Strength strictly below which an anchor is forgotten and pruned (`[0, 1)`). |
| `max_anchors` | `None` | Optional global cap on active anchors (lowest strength pruned first). |
| `max_anchors_per_cell` | `None` | Optional per-cell cap on active anchors (lowest strength pruned first). |
| `weight_novelty_by_strength` | `False` | Scale matched similarity by decayed anchor strength when scoring novelty. |
| `auto_consolidate` | `True` | Evict expired buffer entries, prune forgotten anchors, and promote inline during `observe()`. |
| `match_neighbor_cells` | `False` | Match, cluster, and merge across the 1-ring of adjacent 3D Hilbert cells (up to 27 cells). |

## Deterministic noisy-room benchmark

Source: [`benchmarks/results/memory_consolidation_latest.json`](../benchmarks/results/memory_consolidation_latest.json) (recorded on `arm64`, Python `3.14.7`).

Scenario: `noisy_living_room`, `vector_dim=64`, `step_ms=500` (2 Hz), `warmup_seconds=60`, `steady_seconds=600`, `forget_phase_hours=18`, `num_landmarks=8`, `num_bursts=25`, `num_glitches=40`, `num_inplace_moves=4`, `num_relocated_moves=4`, `embedding_noise_sigma=0.055`, `event_noise_sigma=0.03`, `pose_jitter_sigma=0.008`, `spatial_order=4`. Train seed `42` (`raw_observations=11379`, `raw_baseline_latest_per_cell_records=62`); held-out seeds `(101, 202, 303)` (`11383`, `11383`, `11394` raw observations). The raw baseline keeps only the latest observation per `(scene_id, cell_id)` and scores `1.0 - max(0.0, cosine)`.

### Train seed `42` — strict vs `match_neighbor_cells=True`

| Metric | Strict (`match_neighbor_cells=False`) | Neighbor (`match_neighbor_cells=True`) |
|:--|--:|--:|
| `raw_observations` | 11379 | 11379 |
| `total_promoted` | 59 | 16 |
| `excess_promoted_anchors` | 43 | 0 |
| `anchor_count` / `buffer_count` (final) | 17 / 0 | 6 / 0 |
| `peak_anchor_count` / `peak_buffer_count` / `peak_total_retained_records` | 59 / 51 / 83 | 16 / 32 / 32 |
| `compression_ratio_total` | 669.35x | 1896.50x |
| `compression_ratio_peak` | 137.10x | 355.59x |
| `byte_compression_ratio` (`raw` -> `total` bytes) | 318.74x (3641280 -> 11424) | 903.10x (3641280 -> 4032) |
| `merged_hits` / `total_reinforced` | 10977 / 10852 | 11234 / 11183 |
| `forgotten_anchors` / `evicted_buffer_entries` | 42 / 343 | 10 / 129 |
| `raw_baseline_transient_total_fp_count` (rate) | 108 (0.6835) | 108 (0.6835) |
| `anchor_instant_exit_afterimage_fp_count` (rate) | 1 (0.0154) | 0 (0.0000) |
| `anchor_persistent_burst_fp_count` (rate) | 0 (0.0000) | 0 (0.0000) |
| `anchor_persistent_exit_afterimage_fp_count` (rate) | 1 (0.0154) | 0 (0.0000) |
| `anchor_persistent_static_fp_count` (rate) | 14 (0.0015) | 0 (0.0000) |
| `transient_suppression_rate` (vs raw baseline) | 0.9907 | 1.0000 |
| `transient_suppression_vs_instant_rate` | 0.9894 | 1.0000 |
| `transient_promoted_count` | 0 | 0 |
| `persistent_move_recall` | 1.0 (8/8) | 1.0 (8/8) |
| `mean_detection_latency_ms` / `max_detection_latency_ms` | 3250.0 / 6500 | 2375.0 / 3000 |
| `forgotten_abandoned` / `retained_reinforced` | 2/2 / 6/6 | 2/2 / 6/6 |
| `mean_reinforced_effective_half_life_hours` | 4.21 | 4.51 |
| `boundary_flip_rate` (`4050/9539`) | 0.4246 | 0.4246 |
| `jitter_persistent_fp_count` / `jitter_promoted_anchors` | 25 / 43 | 5 / 9 |

### Held-out seeds `(101, 202, 303)` — mean (min–max)

| Metric | Strict (`match_neighbor_cells=False`) | Neighbor (`match_neighbor_cells=True`) |
|:--|--:|--:|
| `excess_promoted_anchors` | 30.3333 (24.0–40.0) | 0.0 (0.0–0.0) |
| `compression_ratio_total` | 885.5867x (759.6–948.58) | 1897.78x (1897.17–1899.0) |
| `compression_ratio_peak` | 175.8467x (140.67–203.27) | 345.26x (335.12–355.72) |
| `byte_compression_ratio` | 422.61x (361.71–454.41) | 903.7033x (903.41–904.29) |
| `raw_baseline_exit_afterimage_fp_rate` | 0.7282 (0.6923–0.7692) | 0.7282 (0.6923–0.7692) |
| `anchor_instant_exit_afterimage_fp_rate` | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| `anchor_persistent_exit_afterimage_fp_rate` | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| `anchor_persistent_static_fp_rate` | 0.0011 (0.0008–0.0017) | 0.0 (0.0–0.0) |
| `transient_suppression_rate` | 1.0 (1.0–1.0) | 1.0 (1.0–1.0) |
| `transient_promoted_count` | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| `persistent_move_recall` | 1.0 (1.0–1.0) | 1.0 (1.0–1.0) |
| `mean_detection_latency_ms` | 3083.3333 (2625.0–3875.0) | 2270.8333 (2125.0–2375.0) |
| `max_detection_latency_ms` | 4833.3333 (3500.0–7500.0) | 3166.6667 (2500.0–3500.0) |
| `forgotten_abandoned` / `retained_reinforced` | 2.0 (2.0–2.0) / 6.0 (6.0–6.0) | 2.0 (2.0–2.0) / 6.0 (6.0–6.0) |
| `boundary_flip_rate` | 0.2196 (0.1896–0.2636) | 0.2196 (0.1896–0.2636) |
| `jitter_persistent_fp_count` | 21.3333 (18.0–28.0) | 1.6667 (0.0–4.0) |
| `jitter_promoted_anchors` | 30.3333 (24.0–40.0) | 6.0 (3.0–10.0) |

In a separate wall-clock check (not stored in the JSON so benchmark output stays deterministic), `match_neighbor_cells=True` ran slightly faster than strict mode (`328.9 ms` vs `333.7 ms` on seed `42`; `967.5 ms` vs `978.3 ms` across the 3 held-out seeds) because keeping `peak_anchor_count=16` instead of `59` and routing more direct reinforcements (`11183` vs `10852`) bypassed ring-buffer work (`evicted_buffer_entries`: `129` vs `343`).

### Notes on byte model, jitter diagnostics, and default tuning

- **Byte-size model**: `byte_compression_ratio` uses a transparent analytical estimate rather than RSS profiling. At `vector_dim=64`: `raw_record_bytes = 64 * 4 + 64 = 320` bytes (float32 payload + fixed metadata), `anchor_record_bytes = 64 * 8 + 160 = 672` bytes, and `buffer_record_bytes = 64 * 8 + 112 = 624` bytes (float64 centroid/vector + extra bookkeeping).
- **Jitter diagnostics**: `excess_promoted_anchors = max(0, total_promoted - expected_object_states)` where `expected_object_states = 16` (8 landmarks + 4 in-place moves + 4 relocated moves). This isolates true duplicate anchors from `jitter_promoted_anchors` and `jitter_persistent_fp_count`, which also count legitimate first-time warm-up promotions that happened to land on jittered ticks. With `match_neighbor_cells=True`, `excess_promoted_anchors` is `0` on seed `42` and on all three held-out seeds (`16/16` promoted on every seed), while `jitter_persistent_fp_count` (`5` on seed `42`, mean `1.6667` held-out) reflects warm-up first-time promotions only (`anchor_persistent_static_fp_count = 0`).
- **Why the train-42 sweep winner was NOT promoted to defaults**: A 25-attempt single-change ratchet sweep on seed `42` (hard gates: `persistent_move_recall == 1.0`, `transient_promoted_count == 0`) selected `min_hits=2, min_persist_ms=1500` over the analytical defaults (`min_hits=3, min_persist_ms=2000, spatial_order=4`), improving seed `42` `transient_suppression_rate` (`0.9907` -> `1.0`) and `mean_detection_latency_ms` (`3250.0` -> `2500.0`). On held-out seeds `(101, 202, 303)`, however, `transient_suppression_rate` was already `1.0` under the defaults, and the sweep winner degraded mean `compression_ratio_peak` (`168.0533x` vs `175.8467x`), `anchor_persistent_static_fp_rate` (`0.0014` vs `0.0011`), `jitter_persistent_fp_count` (`24.6667` vs `21.3333`), and `jitter_promoted_anchors` (`37.3333` vs `30.3333`). It overfit a single boundary-jitter exit-afterimage FP on seed `42`, so `recommended_default_change` is `false`.

## Reproduction

```bash
# Runnable lifecycle demo (zero external dependencies)
uv run python examples/memory_consolidation.py

# Deterministic noisy-room benchmark (print markdown without overwriting JSON)
uv run --all-groups python benchmarks/memory_consolidation_benchmark.py --no-write

# Regenerate the checked-in results JSON
uv run --all-groups python benchmarks/memory_consolidation_benchmark.py \
    --output benchmarks/results/memory_consolidation_latest.json
```

## Limitations

- **Synthetic embeddings**: Both the example and the benchmark use seeded unit-Gaussian vectors with isotropic Gaussian noise, not learned visual embeddings (CLIP, DINOv2, V-JEPA 2). Real embedding noise and drift may require tuning `merge_similarity` and `novelty_threshold`.
- **Single-cell strict default**: Under `match_neighbor_cells=False`, pose jitter near cell boundaries splits objects into duplicate anchors (`boundary_flip_rate` `0.4246` on seed `42`, held-out mean `0.2196` at `spatial_order=4`). Diagnostic coarser-grid probes in the JSON reduce held-out boundary flips (`0.1169` at `spatial_order=3`, `0.0364` at `spatial_order=2`) at the cost of coarser spatial resolution.
- **1-cell shift trade-off in neighbor mode**: `match_neighbor_cells=True` merges an object that genuinely moves by 1 adjacent cell with the same embedding (`cosine >= merge_similarity`) into the existing anchor instead of flagging a new anchor.
- **Analytical byte model**: `byte_compression_ratio` is computed from fixed per-record byte assumptions at `vector_dim=64`, not measured Python/NumPy heap RSS.
- **In-process client only**: The optional `anchor_policy` hook is implemented on `LocalLociClient` only. Qdrant (`LociClient`, `AsyncLociClient`) and Cloud integration are left as follow-up work.
