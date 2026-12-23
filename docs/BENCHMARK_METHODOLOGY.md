# Benchmark Methodology

## Overview

LOCI benchmarks compare four query methods against a brute-force ground truth to measure both speed and recall. The checked-in script is tuned for fast local iteration; publication runs should keep the same method definitions but increase sample counts.

There are two retrieval benchmarks. `benchmarks/vs_naive_qdrant.py` (most of
this document) compares query strategies with a benchmark-local
reimplementation at 1k and 10k records. `benchmarks/bench_spatial_scale.py`
(see [Spatial scale benchmark](#spatial-scale-benchmark)) times the public
clients at 1k to 1M records and is the source of the numbers in the README and
in [BENCHMARK_RESULTS.md](../BENCHMARK_RESULTS.md).
`benchmarks/cosine_novelty_benchmark.py` is separate: it compares the
novelty similarity helpers with their previous pure-Python versions (see
[NOVELTY_PERFORMANCE.md](NOVELTY_PERFORMANCE.md)).

## Comparison Methods

1. **Naive Qdrant** — Single collection, 3 independent float-range payload filters (x, y, z) + timestamp range + HNSW vector search.
2. **LOCI r4** — Historical fixed-`r4` Hilbert baseline: single `MatchAny` integer pre-filter + timestamp range filter + exact payload post-filter + HNSW.
3. **LOCI r4 + overlap** — Same as above with `overlap_factor=1.2` (20% expanded spatial search region to catch boundary points) before exact post-filtering.
4. **LOCI current** — A benchmark-local reimplementation of the shipped query strategy: indexed timestamp-range filtering, epoch-local 4D Hilbert bounds for single-epoch windows (spatial-only cover otherwise), candidate overfetch, exact payload post-filtering, overlap-based Hilbert bucket expansion, and decay-weighted re-ranking before top-k truncation.

The `LOCI current` label does not guarantee parity with the public client: the
script builds its own per-epoch collections and reimplements the query logic
from the library's primitives (`HilbertIndex`, `apply_decay`,
`exact_payload_match`). It does not use the bounded `loci_data`/`loci_summary`
layout, and it does not include the exact coordinate/confidence range
conditions that the public client now adds to the backend filter before
top-k. Publication and pilot runs should exercise the public client directly
(see the [evidence gate](#evidence-gate)).

## Dataset Generation

### Synthetic Dataset
- **Vectors:** D-dimensional (default 512) sampled from N(0, 1), L2-normalized.
- **Positions:** (x, y, z) sampled uniformly from [0, 1]^3.
- **Timestamps:** Uniformly distributed across a configurable time range.
- **Scene IDs:** Assigned round-robin to simulate multi-agent scenarios.
- **Sizes:** N ∈ {1,000, 10,000} in the checked-in config (`benchmarks/results/latest.json` contains only these sizes; larger runs can be enabled for publication).

### Real Robot Data (Optional)
- Trajectories from Orange Pi 5 robot demo.
- Pre-recorded (x, y, z) from SLAM + V-JEPA 2 embeddings.

## Ground Truth Computation

Ground truth for recall@k is computed via brute-force exact search:
1. For each query vector, compute cosine similarity against ALL points in the dataset.
2. Apply exact float-range spatial and temporal filters.
3. Return top-k results sorted by similarity.
4. Recall@k = |retrieved ∩ ground_truth| / |ground_truth|, where ground truth
   holds up to k eligible records. The script scores a query with empty
   ground truth as 1.0; report the empty-query frequency separately so that
   convention cannot inflate the average.

For the `LOCI current` row, the checked-in benchmark applies the same decay-weighted re-ranking as the shipped client before truncating to top-k, so its recall is measured against a decay-aware brute-force ranking.

## Benchmark Scenarios

Measured results below are p50 latencies from `benchmarks/results/latest.json`
(512-dim, live Qdrant, N=1,000 and N=10,000; no larger run has been recorded):

| Scenario | Description | Spatial Radius | Temporal Window | Measured result (latest.json) |
|---|---|---|---|---|
| A | Tight spatial query | 0.05 | full | Naive Qdrant faster: LOCI 4.9x slower at N=1k (20.5ms vs 4.2ms), 3.7x slower at N=10k (162ms vs 44ms) |
| B | Wide spatial query | 0.5 | full | Naive Qdrant much faster: LOCI 23x slower at N=1k, 16x slower at N=10k |
| C | Combined spatial + temporal | 0.05 | tight | LOCI's best case: ~2x faster at N=10k (22.6ms vs 44.9ms, recall@10 0.99); still 2.1x slower at N=1k |
| D | Broader spatial radius, short time window | 0.3 | 1000ms | Naive Qdrant faster: LOCI 7.9x slower at N=1k, 1.8x slower at N=10k |

LOCI's relative performance improves with dataset size in every scenario, but
the only measured win is the combined tight spatial + temporal case (C) at
N=10,000 — where indexed temporal filtering and the Hilbert pre-filter compose.
Pure spatial filtering is not currently a speedup over naive float-range
filters; see `docs/NOVELTY.md` for the honest framing of the value proposition.

This benchmark script measures the retrieval path only. Scenario D is a broader-radius, short-window query, not the `predict_and_retrieve` API.

The table above was measured before the spatial scale work and with the
benchmark-local reimplementation, which still sends the Hilbert `MatchAny`
pre-filter. It does not describe the current public client on Qdrant, which
filters on the indexed coordinate ranges. Use the spatial scale benchmark
below for current numbers.

## Spatial scale benchmark

`benchmarks/bench_spatial_scale.py` answers one question: how long does a
spatial box query take through the public client as the collection grows to
one million records, and is the result still the right one?

It calls only the public API (`insert_batch`, `query`) of `LocalLociClient`
(in-process backend) and `LociClient` (Qdrant backend). The same file runs
unmodified against an older commit, which is how "before" and "after" are
measured.

### Datasets

Both are generated from a fixed seed (42) and a fixed end time, never the wall
clock. The site is 100 x 100 x 5 m, mapped per axis onto the unit cube, and
the records span 30 days. Vectors are random unit vectors.

| Dataset | What it is | Why it is there |
|---|---|---|
| `uniform` | Random positions and timestamps, 10 scenes | The easy case: points are spread evenly |
| `patrol` | 4 robots lapping fixed routes and re-observing the same objects, with small position jitter; objects occasionally move, appear or disappear. Each object is its own `scene_id` (5,976 objects at 1M and dim 128, 5,974 at dim 512) | Many records share a place and a label, and almost every record has a predecessor to link to. This stresses dense boxes, label filters and the insert path |

Sizes: 1,000, 10,000, 100,000 and 1,000,000 records. Vector size ("dim") 128
everywhere, plus 512 for the Qdrant 1M collections. Inserts go in batches of
10,000 (in-process) or 1,000 (Qdrant).

### Scenarios

| Scenario | Query | Limit |
|---|---|---|
| `small_box` | 2 m cube centred on a random record, with up to 0.5 m offset | 10 |
| `medium_box` | 10 x 10 m footprint, full height (1% of the site) | 10 |
| `wide_box` | 31.6 x 31.6 m footprint, full height (10% of the site) | 10 |
| `small_box_1h` | the small box plus a 1 h window ending at the centre record's timestamp | 10 |
| `label_only` | no box, no window, a `scene_id` filter (one scene on uniform; all objects of one class on patrol) | 10 |
| `what_changed_pair` | a 5 x 5 m full-height box queried twice: previous 24 h, then last 24 h. One sample is the sum of both calls | 500 per call |

Query vectors are seeded random unit vectors. The client runs with
`decay_lambda=0`, because the library default depends on the wall clock and
would make results impossible to compare with brute force. `epoch_size_ms` is
5000.

### Timing

- 20 warm-up queries, then 200 timed queries per scenario, one at a time on
  one client (no concurrency).
- Latency is the wall time of the `client.query` call (`time.perf_counter`).
  For the pair it is both calls together.
- Reported: p50, p95, p99, mean, min, max (numpy percentiles over the timed
  queries).
- A scenario has a 180 s budget. If it runs out, fewer than 200 queries are
  timed and the cell records how many (`n_timed`); the baseline in-process
  wide box at 1M timed 47.
- The script detects host suspend (wall clock advancing more than the
  monotonic clock) and counts library retry warnings. A cell with
  `host_suspended_s > 0` or warnings is not valid and must be rerun. Run long
  jobs under `caffeinate -ims` on macOS.
- Benchmarks run one at a time, never two processes against the same Qdrant.

### Correctness

Every timed query is checked against a brute-force reference computed with
numpy over the whole dataset: apply the exact box, time-window and label
conditions, score every remaining vector, take the top-k.

| Field | Meaning | Used for |
|---|---|---|
| `identical_fraction` | Share of queries whose result has the same ids in the same order as brute force | The in-process gate: must be 1.000 |
| `tie_tolerant_identical_fraction` | Same, but a query also counts when the score at every rank matches brute force within 1e-6 (a different member of a score tie came back) | Telling a real difference from an exact score tie |
| recall@10 (`recall.mean`) | Mean of the retrieved fraction of the brute-force top-k (for the pair, of the full result of each call) | The Qdrant gate: at least 0.99 |
| filter violations | Returned points that are outside the box, window or label | Must be 0 |
| `empty_query_fraction` | Share of queries whose brute-force result is empty | Reported separately, because an empty query scores recall 1.0 |

Each scenario also records the mean number of results and of matching records
(`result_count_mean`, `match_count`). The in-process backend reports the mean
number of rows it looked at (`rows_scanned_mean`); Qdrant has no equivalent.

### Qdrant specifics

- Server 1.18.3 from `benchmarks/docker-compose.yml`, REST, on the same
  machine as the client.
- After a load the script waits until the collection is green, the optimizer
  is idle and the indexed-vector count has stopped changing, then records
  whether HNSW was built. Qdrant builds HNSW per segment only above 10,000 KB
  of vectors. At 100k records and dim 128 no segment reaches that, so those
  collections are searched by exact scan. The 1M collections have HNSW on
  every segment.
- Each collection has a manifest in `benchmarks/results/manifests/` (who
  loaded it, with which code, index state, disk size). The query phase reuses
  a collection whose manifest matches the dataset key.
- The load also checks that every scene's causal chain is complete (exactly
  one record without a predecessor and one without a successor per scene).

**Cold and warm passes.** With a Docker VM of 8 GB, the four 1M collections
(about 11 GB on disk) do not stay in the page cache together. The first pass
after the server has served another collection reads cold pages and is slower,
mostly at p95. For the final results every 1M Qdrant cell was run twice in a
row and the second pass was recorded; the first-pass p95 is reported next to
it in `BENCHMARK_RESULTS.md`. If your deployment switches between large
collections with little memory, the cold numbers are the ones that apply.

### Baseline against new code

Both versions query the same collections with the same seeded queries.

```bash
git worktree add ../loci-baseline 59f0468
PYTHONPATH=../loci-baseline PYTHONDONTWRITEBYTECODE=1 \
  python benchmarks/bench_spatial_scale.py --backend qdrant --dataset patrol \
    --sizes 1000000 --phase query --label baseline
python benchmarks/bench_spatial_scale.py --backend qdrant --dataset patrol \
    --sizes 1000000 --phase query --label final
```

- Each cell records the commit of the `loci` package it imported, whether that
  checkout had uncommitted changes (`loci_dirty`), and the `loci_core` build.
- The baseline insert path reached only 283 to 764 records/s against Qdrant,
  so the 1M collections were loaded with the new insert path. Twelve 10k loads
  (one by one, batched, interleaved; both datasets; both clients) showed the
  two insert paths store identical ids, payloads, vectors and indexes. The
  `load` block of a Qdrant cell therefore describes who loaded the collection,
  not the insert rate of the code under test.
- The "not more than 10% worse" checks (label-only latency, insert rate) were
  not taken from single runs. One long-lived process per code version ran
  alternating rounds (baseline, new, baseline, new) and the medians were
  compared. Qdrant insert rounds went to scratch collections that were deleted
  afterwards.
- The comparison with plain Qdrant ran whole passes per variant in rotated
  order after a discarded warm pass. An earlier per-query interleaved version
  was biased: whichever variant queried a box first paid for the cold pages.

### Machine

Apple M5 Max, 18 cores, 128 GB RAM, macOS 26.7.1, Python 3.12.13, numpy 2.5.5,
qdrant-client 1.20.0, Qdrant server 1.18.3 in Docker (8 GB VM), `loci_core`
0.3.0 installed. Each result file repeats this in its `machine` block.

### What is not covered

- **Concurrency.** One query stream. No throughput or multi-client numbers.
- **Other hardware.** One laptop-class machine. A Raspberry Pi 5 run was
  planned and has not been done.
- **Network.** Qdrant is on localhost. A remote server adds its round trip to
  every query, and to the summary-collection probe LOCI makes per query.
- **Real embeddings.** Vectors are random unit vectors. Real embeddings
  cluster, which changes HNSW recall; the label-only recall of 0.498 at dim
  512 on uniform data is largely a property of random vectors.
- **Skewed boxes.** Both datasets fill the site. A box on a dense cluster can
  hold far more points than LOCI's exact-search estimate assumes; that case
  was measured separately, not by this script.
- **Decay.** Off, so recency re-ranking is not timed or checked here. The
  oracle tests cover decay for correctness.
- **In-process at dim 512.** Latency was measured at dim 128 only.
- **The async client and the cloud path.** The script times the sync clients.
- **Memory.** The script's `rss_per_record_bytes` is not reliable for the
  columnar store (allocator memory kept from dataset generation makes it go
  negative). Use a fresh process per size and touch every page before
  reading RSS.
- **Consolidation.** No summary collection exists in the benchmark, so
  queries that merge summaries are not timed.

## World-Model Proof Harness

`benchmarks/world_model_harness.py` complements the raw retrieval benchmarks
with a deterministic product-level proof. It creates a closed-loop patrol
episode in `LocalLociClient` and reports whether LOCI can:

- retrieve a historical analog for the current state,
- retrieve the predicted future phase better than a current-state query,
- raise novelty for an out-of-distribution spatial probe,
- reconstruct the trajectory around a retrieved state.

Run it locally with:

```bash
python benchmarks/world_model_harness.py
python benchmarks/world_model_harness.py --quick
```

The JSON artifact is written to `benchmarks/results/world_model_latest.json`.
The harness is intentionally deterministic so it can be used as a regression
test for the concept, not only as a performance benchmark.

## Metrics

For each scenario and dataset size:
- **Query latency:** avg, p50, p95, p99 (ms)
- **Recall@10:** fraction of ground-truth top-10 retrieved
- **QPS estimate:** reciprocal of the mean serial latency (`1000 / avg_latency_ms`); not concurrent throughput
- **Index build time:** seconds to insert all points

The current script writes latency, recall, estimated QPS, and insert-time metrics to `benchmarks/results/latest.json`. Memory usage and confidence intervals can be added for publication runs, but are not emitted by default in the checked-in script.

## Statistical Validity

- **Checked-in script defaults:** `n_runs=3` and `warmup_queries=5` for faster iteration.
- **Publication recommendation:** increase to `n_runs=10` and `warmup_queries=10`.
- **Confidence intervals:** derive 95% CIs from the saved per-run metrics in publication mode.
- **Randomization:** Queries generated with fixed seed for reproducibility.

## Hardware Specification

Benchmarks should report:
- CPU model and core count
- RAM size
- Qdrant version and configuration
- OS and kernel version
- Python version

## Output Format

Results are saved to `benchmarks/results/latest.json` and a markdown table is printed to stdout for direct copy-paste into README and paper.

## Comparison to ANN-Benchmarks Methodology

Our benchmark methodology follows the [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks) approach:
- Pre-computed ground truth from exact search.
- Recall@k as primary accuracy metric.
- QPS as primary throughput metric.
- Separation of build and query phases.

The key difference is that we measure spatiotemporal filtering performance, which ANN-Benchmarks does not cover — their focus is pure vector search without payload filters.

## Evidence Gate

Report workloads where LOCI wins, ties, or loses against the strongest tuned
baseline, and keep geometric eligibility, ANN recall, latency, operating cost,
and user task benefit as separate outcomes. Before citing a number for a
pilot or publication, run the public client (not the benchmark-local
reimplementation) on live Qdrant with pinned versions, and follow
[IMPLEMENTATION_READINESS.md](IMPLEMENTATION_READINESS.md) for the live
deployment, real-predictor, and customer acceptance gates.
