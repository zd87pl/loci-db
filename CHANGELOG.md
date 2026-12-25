# Changelog

All notable changes to loci-db are documented here.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).  
loci-db uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Security
- CI `pip-audit` temporarily ignores `CVE-2026-137940` /
  `GHSA-rr9w-vmjp-9cg9` on Pillow `<=13.0.0`. The advisory is an
  `ImageMath` divide/modulo SIGFPE; LOCI does not call `ImageMath`.
  Pillow `13.1.0` is the patched release and is not on PyPI yet. Remove
  the ignore once `pillow>=13.1.0` is published.

### Added
- **LOCI v2 structured embodied-memory index** for EmbodiedMemory-Bench
  (`examples/embodied_memory_bench/`): object-state tracking, owner-habit
  ledger, compact observation-note prompt builder, and `ProbeGuard`
  retry/loop guard, plus the deterministic unit tests and the clean
  188-episode held-out results. Docs:
  [`docs/embodied-memory-bench.md`](docs/embodied-memory-bench.md).
- **Fleet-memory decision reuse with a compound-anomaly guardrail**
  (`loci.fleet_memory`, `FleetMemory`): a later fault may reuse a stored
  `act` / `ignore` / `escalate` decision without calling the VLM / Jev
  model, but only when every current spatial delta is explained by the
  stored signature. An unexplained secondary delta (a leak beside a
  slipped crate) returns `compound_anomaly` and wakes the model.
  `NoveltyJevGate` accepts `fleet_memory=` and `spatial_deltas=` on
  `observe()`. Docs: [`docs/fleet_memory.md`](docs/fleet_memory.md).
- **Novelty-triggered Jev System-1 gate** (`loci.jev_wakeup`,
  `NoveltyJevGate`): reuses the `NoveltyVLMGate` Hilbert novelty state
  machine, then queries a Jev `/v1/systemone` endpoint with typed
  `Choice` / `Noul` / `Score` / `Box` questions. Quiet passes never call
  Jev. Triggered frames package prior spatial recall plus the current
  observation and return calibrated probabilities with a hard
  `act` / `ignore` / `escalate` route. Stdlib HTTP client; inject a
  custom client or callable for TypeSafe SDK, local `JevAny` /
  `SimpleJev`, or offline tests. Env: `TYPESAFE_API_KEY`,
  `TYPESAFE_BASE_URL`, `TYPESAFE_DEFAULT_MODEL`. Demo:
  [`examples/jev_gate_demo.py`](examples/jev_gate_demo.py). Docs:
  [`docs/jev_wakeup.md`](docs/jev_wakeup.md).
- **Closed-loop spatial memory self-grading** (`loci.self_grade`,
  `SpatialMemoryGrader`): robots grade their own spatial prior on repeat
  passes without offline labels. Telemetry tracks quiet-pass vs VLM
  wake-up ratios (global and per zone) and expectation-violation /
  stale-retrieval events (`where("mug")` vs observed reality). Violations
  recalibrate the novelty gate, decay confidence, and trigger a targeted
  memory write plus `diff()`. A safety floor preserves confidence TTL /
  decay and clamps the novelty gate so quiet passes cannot drive the
  trigger to zero or permanently suppress novel hazards. SDK helpers:
  `Loci.where(label)` and `Loci.diff(...)`. Docs:
  [`docs/self_grade.md`](docs/self_grade.md).
- **Per-zone novelty `trigger_threshold`** (`SpatialMemoryGrader`):
  quiet passes, expectation violations, and forced-probe misses adapt
  the novelty gate independently for each zone, clamped to
  `[min_novelty_floor, max_trigger_threshold]`. Unseen zones fall back
  to `base_trigger_threshold`. `SelfGradeReport.zone_thresholds` and
  `SpatialMemoryGrader.zone_trigger_threshold()` expose the per-zone
  values; the global `trigger_threshold` remains for callers that never
  name a zone. `NoveltyVLMGate` and `NoveltyJevGate` evaluate each pass
  with that zone's effective threshold.
- **Forced-probe silent-miss scoring** (`SpatialMemoryGrader.score_probe`):
  `safety_probe`, `ttl_expired`, `confidence_floor`, and `novelty_floor`
  wake-ups are scored against the stored prior. Telemetry tracks probes
  run, silent misses caught, and probe-miss rate globally and per zone.
  A probe miss lowers `trigger_threshold` toward the safety floor,
  penalises zone confidence, and repairs memory even when no `where()`
  query was made.
- Documented the multi-robot fleet world-model run (LOCI hippocampus, per-site
  QLoRA, Hugging Face Bucket / Xet sync) in the README and
  [`docs/fleet-world-model-demo.md`](docs/fleet-world-model-demo.md).

### Changed
- Novelty, re-ranking, the VLM wake-up gate and the MCP tools share one
  vectorised cosine module, `loci/retrieval/similarity.py`, instead of four
  pure-Python loops. The final similarity step is 2-3x faster for 5 or more
  candidates, and `Loci.novelty` is 10-30% faster at the default `limit`
  (up to about 2x at larger limits) with identical scores. `Loci.novelty` now
  scores NaN or infinite embeddings as `0.0` similarity, as the other paths
  already did, and very small but non-zero embeddings (around `1e-120`) no
  longer raise `ZeroDivisionError`. Benchmark:
  `benchmarks/cosine_novelty_benchmark.py`; details:
  [`docs/NOVELTY_PERFORMANCE.md`](docs/NOVELTY_PERFORMANCE.md).

## [0.6.0] - 2026-12-21

### Added
- **Foxglove / MCAP importer** (`loci.integrations.mcap`, extra `loci-stdb[mcap]`):
  offline `import_mcap` reads pose / odometry and image / embedding topics from
  `.mcap` recordings, aligns each frame to the nearest pose by timestamp,
  normalises `(x, y, z)` to `[0, 1]` against configurable or auto-fitted bounds
  (raw metres stay in `metadata`), sets `timestamp_ms` from message times, and
  batch-inserts into `LocalLociClient`. Default JSON / Foxglove / ROS-style
  extractors are overridable; frames use a deterministic offline descriptor
  unless a `loci[vision]` embedder is passed. CLI: `loci import-mcap`.
  `mcap` is lazily imported; the base install stays unchanged.
- **ROS 2 LOCI memory node** (#103, `examples/ros2_node/`): subscribe to
  odometry or tf2 pose plus `sensor_msgs/Image`, store each observation as a
  4D `WorldState` in `LocalLociClient`, and query recall / novelty. Default
  embedding is the download-free MuJoCo descriptor; `loci[vision]` encoders
  are optional. `rclpy` is imported lazily so the glue, offline demo, and
  unit tests run without ROS 2.
- **LeRobot dataset loader and policy-memory example** (#104,
  `examples/lerobot_memory/`): iterate LeRobot-shaped episodes/frames into
  `WorldState`s (`vector` from a deterministic offline image descriptor, or
  optional `loci[vision]`; `x, y, z` min-max normalised robot / end-effector
  position with raw values in `metadata`; `timestamp_ms` from frame index and
  FPS; `scene_id` = episode id). Insert with `LocalLociClient.insert_batch`,
  then query held-out frames via `query_scored` and `predict_and_retrieve`.
  Default path is a synthetic fixture (no downloads). Optional extra
  `loci-stdb[lerobot]` (Python 3.12+) opens Hub datasets.
- **`loci-core` prebuilt wheels**: GitHub Actions builds manylinux
  (`x86_64`, `aarch64`) and macOS `arm64` wheels for CPython 3.10–3.12 with
  `maturin`, smoke-tests each wheel by install + import, and publishes the
  wheels and sdist to PyPI on a matching `loci-core` release tag. Users on
  those platforms can `pip install loci-core` without a Rust toolchain.
- **`loci[vision]` visual encoders** (#107): optional `loci.encoders` package
  with a `VisualEncoder` protocol, DINOv2 (`timm` / `torch`), SigLIP / OpenCLIP
  (image + text), and a zero-PyTorch ONNX Runtime encoder. `Loci.observe_image`
  / `Loci.recall_text`, plus the same helpers on `LocalLociClient` and
  `LociClient`, accept raw RGB frames (PIL, NumPy, path, or torch tensor).
  Compatible with `AnchorMemory` and `NoveltyVLMGate`. Install with
  `pip install "loci-stdb[vision]"` or `"loci-stdb[vision-onnx]"`. Base
  `loci-stdb` stays free of vision weights and heavy runtimes.
- **Rerun Viewer bridge** (`loci.integrations.rerun`, extra `loci-stdb[rerun]`):
  `RerunBridge` streams `WorldState` observations, trajectories, novelty
  scores, `NoveltyVLMGate` decisions, `AnchorMemory` snapshots, and
  `SpatialDiffResult` scene diffs into Rerun on `timestamp_ms` / `frame`
  timelines. `rerun-sdk` is lazily imported; the base install stays unchanged.
- **Offline `.rrd` importer and `loci replay <file.rrd>`**: ingest recordings
  into in-process LOCI, print novelty spikes / relocations / timing, and
  optionally write SQLite or JSON (`--db` / `--output`). JSON fixture
  recordings and a pluggable frame extractor keep the path testable without
  the viewer SDK.
- **Hosted remote MCP** (`POST /p/<ref>/mcp` on LOCI Cloud): Streamable HTTP
  endpoint for Claude, Cursor, ChatGPT, and other MCP clients, authenticated
  with existing `loci_sk_` / `loci_pk_` keys. Same ten tools as local
  `loci-mcp`. Setup: [`cloud/workers/MCP.md`](cloud/workers/MCP.md). Registry
  manifests: `cloud/workers/mcp-registry/`.

## [0.5.0] — 2026-12-20

### Added
- **Launch README** (#109): Unitree G1 split-screen GIF, comparison against
  Qdrant / pgvector / sqlite-vec, and a tighter top-of-README path into install
  and demos.
- **Ergonomic Python SDK** (#110, `from loci import Loci`): `observe` /
  `novelty` / `recall` on an in-process memory with room-eval defaults (Hilbert
  order 8, radius 0.08, novelty threshold helper). Existing `LocalLociClient` /
  `LociClient` APIs are unchanged.
- **60-second quickstart** (`examples/quickstart_60s.py`) and drop-in dry-run
  hooks for ROS 2, NVIDIA Isaac Lab, and LeRobot / PyTorch.
- **Hilbert-Range Merkle Sync** (#111, `loci.sync`): deterministic SHA-256
  Merkle trees over epoch-stable 4D Hilbert keys, `sync_diff` / `apply_delta` /
  `sync_bidirectional`, and `LocalLociClient.merkle_tree()` /
  `sync_diff()` / `apply_delta()`. Fleet demo: 10,000 128-d states with 5 moved
  objects transfer 24,101 B vs 11,528,875 B (99.79% less bandwidth) in 6 rounds.
  See [`docs/hilbert-merkle-sync.md`](docs/hilbert-merkle-sync.md).
- **Novelty-triggered VLM wakeup gate** (#112, `NoveltyVLMGate`): hysteresis,
  debounce, and cooldowns in front of a VLM callback. Demo over 1,000 frames:
  3/1,000 VLM calls (99.7% fewer), 3/3 recall, 0 false wakeups. See
  [`docs/vlm_wakeup.md`](docs/vlm_wakeup.md).
- **Spatial diff (`client.diff(t1, t2, ...)`) (#113)**: compares 4D world states
  across two time windows and returns only the 3D Hilbert cells that changed
  (`~`), appeared (`+`), or disappeared (`-`) past a drift threshold, with
  optional cross-boundary `radius` matching, `region` scoping,
  `reduce="mean" | "latest" | "medoid"`, `scene_id` / `min_confidence` filters,
  and git-diff-style formatting. Backed by a columnar window fetch on
  `MemoryStore` (with non-cloud `LociClient` parity) and exports
  `SpatialDiffResult`, `CellChange`, `CellSnapshot`, and `DiffSummary`. See
  `examples/spatial_diff_demo.py`.
- **Online two-tier spatial anchor memory** (#114, `loci.temporal.anchors`):
  deterministic, thread-safe, zero-wall-clock `AnchorMemory` and `AnchorPolicy`
  (exported from `loci` and `loci.temporal`, alongside `AnchorStats`,
  `ConsolidationReport`, `NoveltyResult`, `ObservationResult`, and
  `SpatialAnchor`). Persistence-gated promotion, Ebbinghaus decay/forgetting,
  and opt-in `match_neighbor_cells` matching. Noisy-room benchmark, seed 42,
  strict mode: 669x storage compression, 99.1% transient false-positive
  suppression, 8/8 persistent-move recall. See
  [`docs/MEMORY_CONSOLIDATION.md`](docs/MEMORY_CONSOLIDATION.md).
- **Optional `LocalLociClient(anchor_policy=...)` hook**: attaches an
  `AnchorMemory` to `LocalLociClient` (`anchor_memory`, `consolidate_anchors()`,
  `anchor_novelty()`). Default `anchor_policy=None` leaves existing behaviour
  unchanged.
- **`loci-mcp` embodied-agent server** (#115): five structured 4D tools
  (`loci_observe`, `loci_novelty`, `loci_recall`, `loci_diff`, `loci_stats`)
  plus the existing `remember` / `recall` / `novelty` / `trajectory` /
  `memory_stats` tools. Default transport is a dependency-free stdlib JSON-RPC
  2.0 stdio loop; FastMCP remains available with `loci-stdb[mcp]`. MCP
  `loci_diff` keeps its dict contract (`changed_cells`) when core
  `client.diff` returns a `SpatialDiffResult`. See
  [`docs/MCP_SERVER.md`](docs/MCP_SERVER.md).

## [0.4.0] — 2026-12-19

### Changed — BREAKING
- **Storage layout: bounded two-collection design** (RFC-0001 P1). Each
  tenant/store now uses exactly two collections — `{prefix}loci_data` for raw
  states (payload-indexed `hilbert_r4/r8/r12`, `timestamp_ms`, `scene_id`,
  `scale_level`) and `{prefix}loci_summary` for consolidated summaries —
  replacing the old one-collection-per-epoch layout (`loci_{epoch}` /
  `loci_sum_{coarse}`, which grew by ~17k collections per day of continuous
  ingest at the default 5s epoch). Epochs are now purely logical (the unit of
  consolidation granularity and Hilbert t-normalization); time selectivity
  comes from an indexed `timestamp_ms` range filter, and every operation is
  O(1) in collection count. **Existing deployments must run
  `loci migrate-layout` once** to copy legacy per-epoch collections into the
  new layout before upgrading their clients.
- **`RetentionPolicy.archive_callback` removed.** Retention is now a
  filter-based delete of raw points older than an epoch-aligned cutoff
  (`max_epochs` / `max_age_ms` both reduce to a cutoff timestamp); there is no
  archive hook. Use a `ConsolidationPolicy` to age old epochs into summaries
  instead of losing them.
- **`RetentionManager` and consolidation helper APIs changed** for direct
  callers: `RetentionManager.maybe_purge(now_ms, delete_before)` takes an
  injected cutoff-deleter instead of enumerating epoch collections, and the
  per-epoch/per-coarse collection-name helpers are replaced by
  `data_collection_name()` / `summary_collection_name()` /
  `coarse_time_range()` / `fold_cutoff_ms()` in `loci.temporal.consolidation`.

### Added
- **LOCUS ESP32 firmware** in [`firmware/locus-fw/`](firmware/locus-fw/): PT-ISA v0.1
  Perception Tensor co-processor for ESP32-P4 and ESP32-S3, with the portable
  C engine, Python host client, simulator and measured bring-up results.
- **`loci migrate-layout` CLI command**: one-shot, idempotent migration of a
  legacy per-epoch Qdrant deployment to the bounded layout. Discovers legacy
  collections under a `--prefix` (other tenants untouched), copies every point
  verbatim (same ids, vectors, payloads) into `{prefix}loci_data` /
  `{prefix}loci_summary` (created with the same payload indexes the clients
  create), supports `--dry-run` (plan only), and only drops
  legacy collections with `--delete-old` after a per-collection point-count
  verification. Safe to re-run: already-copied points are skipped.
- **Memory consolidation** (RFC-0001 R1, all three clients): a
  `ConsolidationPolicy` that summarizes epochs older than a raw window into
  per-scene centroid states stored in the single summary collection instead of
  deleting them. Queries include summaries transparently (marked with
  `metadata["consolidated"]`); trajectories and causal context ignore them;
  storage stays bounded while old data remains findable.
- **MCP server** (RFC-0001 P2): `pip install "loci-stdb[mcp]"` + `loci-mcp`
  exposes LOCI as a Model Context Protocol server — `remember` / `recall` /
  `novelty` / `trajectory` / `memory_stats` over local, Qdrant, or cloud
  backends. See `docs/MCP_SERVER.md`.
- **RFC-0001** (`docs/RFC-0001-memory-for-world-models.md`): strategic
  direction and R&D roadmap to v1.0.

### Performance: spatial queries at one million records
A spatial box query now returns in under 20 ms at p95 with 1,000,000 records
on one machine, on both backends, with results checked against brute force.
Measured on an Apple M5 Max (18 cores, 128 GB); Qdrant 1.18.3 in Docker on
the same machine (8 GB VM), qdrant-client 1.20.0. "dim" is the vector size.
Numbers: `benchmarks/results/spatial_scale_baseline.json` (before) and
`spatial_scale_final.json` (after). Full report, including what did not work:
`BENCHMARK_RESULTS.md`. Method: `docs/BENCHMARK_METHODOLOGY.md`.

**In-process store (`LocalLociClient` / `MemoryStore`)**
- **Columnar store with a Morton spatial index.** Filtered payload fields are
  numpy columns, vectors are a float32 matrix for ranking plus the float64
  originals for exact re-scoring, and box candidates come from a sorted
  Morton key run. p95 before -> after at 1M, dim 128, uniform data: small box
  206.03 -> 0.45 ms, medium box 413.05 -> 2.03 ms, small box + 1 h window
  130.16 -> 0.22 ms, "what changed" pair 259.98 -> 1.54 ms, wide box
  3,039.63 -> 7.45 ms, label only 273.71 -> 4.37 ms. Every benchmark query
  from 1k to 1M records returned exactly the brute-force result.
- **Insert no longer scans the scene for a predecessor.** `insert_batch` at
  1M, dim 128: 1,394 -> 94,478 records/s on uniform data; patrol-style data
  (many records per scene) did not finish loading before and now loads at
  68,942 records/s.
- **Memory per record is lower at dim 128 and dim 512.** 1M records at
  dim 128 take 3.64 GB (7.23 GB before). 1M records at dim 512 take 8.63 GB,
  of which 6.65 GB is the two vector matrices.

**Qdrant query path (`LociClient` / `AsyncLociClient`)**
- **Box queries filter on the indexed `x` / `y` / `z` ranges alone.** The
  Hilbert bucket list selects the same points and is no longer sent when the
  collection has FLOAT indexes on `x`, `y`, `z` (every collection created
  since those indexes were introduced). At 1M it made the same search 1.2 to
  3 times slower.
- **Small boxes are searched exact.** When the box's share of the unit cube
  times the collection's point count is at most 250,000 points (and 64M
  vector components), the search runs with `exact=True`, so a filtered query
  no longer loses neighbours to the HNSW walk. Wide box recall@10 at 1M went
  from 0.45-0.93 to 1.000. Larger boxes and queries without a box run with
  Qdrant's defaults as before.
- p95 before -> after at 1M (uniform / patrol data). Dim 128: small box
  7.62 -> 4.18 / 5.52 -> 4.46 ms, medium box 11.33 -> 5.88 / 9.83 -> 6.08 ms,
  small box + 1 h window 4.06 -> 1.67 / 3.94 -> 1.57 ms, "what changed" pair
  20.38 -> 11.26 / 16.29 -> 11.61 ms, wide box 24.93 -> 9.62 / 20.25 -> 11.90 ms.
  Dim 512: small box 9.85 -> 6.56 / 11.08 -> 6.72 ms, medium box
  15.31 -> 9.78 / 13.40 -> 8.18 ms, pair 27.84 -> 15.15 / 30.60 -> 19.70 ms,
  wide box 26.43 -> 19.65 / 14.25 -> 18.41 ms. These are warm passes; on the
  first pass after the server switched between 1M collections the pair at
  dim 512 took 20.58 / 25.35 ms.

**Qdrant insert path**
- **`insert_batch` sends causal links with the points.** Links inside a batch
  ride in the upsert, links to stored predecessors go out as batched payload
  updates, and the predecessor of each scene is found with one indexed lookup
  instead of a scan of the scene. Stored points are unchanged (ids, payloads,
  vectors). `insert_batch` of 10,000 records in chunks of 1,000, dim 128:
  606 -> 11,254 records/s. Single `insert()`: 165 -> 316 records/s.
- **Connections to a local Qdrant are kept alive** (`localhost` / `127.0.0.1`
  only, with uncompressed responses); other hosts are reached as before.
- **A forked process gets its own Qdrant connections** on first use (both
  clients, every host), so parent and child never share a socket.

**Behaviour notes**
- **Order among exactly tied scores can differ.** In-process, the store now
  returns the earliest inserted of tied points first (before, the order among
  ties was unspecified and tended to favour later rows). With temporal decay
  on and more exact duplicates of the best vector than the client's candidate
  cut (`limit` x 3), the duplicates returned are therefore the oldest ones.
  On Qdrant, a different one of the tied points can be returned than before.
- **Collections without `x` / `y` / `z` indexes keep the Hilbert filter** and
  get the request they always got, with Qdrant's default search. Add the
  indexes (see Upgrade notes) to get the faster path; a running client
  notices within a minute.
- **Points without the `hilbert_r*` field now match on indexed collections.**
  A point written with different `resolutions` (or a different
  `epoch_size_ms`, under a single-epoch window) used to be excluded by the
  bucket list. It is now returned when it lies inside the box.
- **The exact-search threshold is an estimate.** It assumes evenly spread
  points and ignores the time window. A box on a dense region can cost up to
  an exact scan of the whole collection (measured at 1M: 40-43 ms p95 at
  dim 128 against 19 ms before, with recall@10 1.000 against 0.34; about
  100 ms at dim 512, simulated). A box over the limit stays approximate
  however few points its time window leaves.
- **Wide boxes at dim 512 are exact and can be slower than before.** On
  patrol data at 1M the wide box went from 14.25 to 18.41 ms p95, with
  recall@10 0.763 -> 1.000.
- **Label-only queries on Qdrant are unchanged in recall.** They have no box
  and stay approximate (recall@10 0.498 on uniform data at 1M, dim 512, before
  and after).
- **Overwriting an existing point at dim 512 is slower in-process**: 6.52 us
  per point at store level against 4.36-4.50 us before. A single new upsert
  at dim 512 is about 5% slower (6.68 against 6.34-6.35 us). Batch inserts
  and everything at dim 128 are faster.
- **Batches near Qdrant's 32 MiB request limit** (estimated from point count
  and vector size) are sent without the links in the upsert, as before, and
  their links are patched afterwards.
- **In-process error paths.** A vector with non-numeric elements now raises
  at `upsert` instead of at the first search. A row already rejected by one
  filter condition no longer reaches a later condition that would have raised
  `TypeError` on mixed types.

### Correctness fixes
- Temporal decay now defaults to a **one-hour half-life** (`DEFAULT_DECAY_LAMBDA`, derived via `lambda_from_half_life()`); the decay exponent is clamped so very old results degrade to similarity-order instead of collapsing to a 0.0 tie. Derive custom rates from a half-life rather than setting the per-millisecond `decay_lambda` directly.
- `predict_and_retrieve` novelty is now computed on an absolute scale: 0 = strong historical analog, 1 = no analog, independent of the rest of the result batch.
- Consistent nearest-first Euclidean ranking across the sync, async and local clients: the raw `score` is `-distance` (higher is better) and `decayed_score` is `1 / (1 + distance) × exp(-λ × age)`, so temporal decay can no longer promote a farther, older match (previously the negative raw score was multiplied by the recency weight, which inverted the order), and re-ranking and novelty behave consistently across distance metrics.
- Exact spatial, temporal and confidence predicates (`x`/`y`/`z`, `timestamp_ms` and `confidence` Range conditions) are part of the backend filter on both `loci_data` and `loci_summary` **before** top-k selection, so filtered queries are no longer avoidably empty when ineligible decoys share a Hilbert bucket; the geometric post-filter remains the final check. New collections get FLOAT payload indexes on `x`, `y`, `z` and `confidence`.
- Query backend failures now propagate (once the retry policy gives up) instead of being logged and folded into a partial or empty result set. The one tolerated case is a collection deleted out from under a client: the query returns an empty result and the client's readiness cache is reset so the collection is re-probed on the next call.
- Scroll pagination advances correctly across pages in multi-page scans.
- `min_confidence` filtering overfetches candidates so filtered queries can still fill the requested `limit`.
- LRU eviction (`max_cache_size`, default 4096) for `AdaptiveResolution._resolution_cache`.

### Removed
- The Fly.io managed stack. Removed: `cloud/api` (FastAPI service with Supabase API keys and Qdrant Cloud), the `cloud/edge` proxy Worker, the Supabase migrations, the AWS Terraform scaffold, the `cloud-api.yml` Fly deploy workflow and the `cloud-tests` CI job. LOCI Cloud runs on Cloudflare only (`cloud/workers`).
- The `loci cloud keys` CLI commands, which managed keys on that service. Cloudflare projects and keys come from `cloud/workers/scripts/bootstrap.py`.

### Cloud API
- State metadata now survives the insert → query round-trip.
- `scale_level`, `confidence` and the causal links (`prev_state_id` / `next_state_id`) round-trip through `/insert` and `/query`.
- `/query` accepts `min_confidence`, and both SDKs (`LociClient` in cloud mode and `AsyncLociClient`) forward it instead of raising.
- Retention cache correctness fix.
- Stricter namespace validation.

### Servers
- Root REST server (`server.py`): validation errors return **422** (parity with FastAPI request validation); `/query` spatial bounds are now optional — omit them to search everywhere.
- Request body size is capped.
- Vector size validation on `/query` (mirrors the `/insert` check); bounded `limit` (1–1000) and `overlap_factor` (0–10) via Pydantic `Field` constraints.
- `InsertRequest.metadata` mutable default replaced with `Field(default_factory=dict)` to prevent cross-request data leakage.
- `CORS_ORIGINS` env var for `demo_spatial` — replaces hardcoded wildcard; fixed an XSS vector in the `demo_spatial` frontend.
- Research `CodeRunner` now executes generated code sandboxed.
- Integration tests for `server.py` REST endpoints (`/health`, `/insert`, `/query`).

### Packaging & CI
- **Removed the published `[native]` extra** — it depended on `loci-core`, an unregistered PyPI name (dependency-confusion vector). The native bindings are now a local uv dependency group: `uv sync --group native`; pip users should `pip install -e ./loci-core`.
- Root `Dockerfile` now builds `loci` from the working tree instead of installing the last PyPI release under HEAD's `server.py` (which broke `/insert` in the compose quick start).
- `demo/Dockerfile` copies `README.md` so the hatchling build no longer aborts.
- Removed stale root `fly.toml` (duplicate of `cloud/fly.toml` without health checks; a root `flyctl deploy` would have clobbered production config).
- `benchmarks/docker-compose.yml` binds Qdrant to 127.0.0.1 and pins the image tag.
- CI: dependency audit now installs the project (library + dev + cloud API deps) before `pip-audit`; new Rust workflow runs `cargo test` for `loci-core`; the Fly deploy gates on the full library suite + ruff + mypy, not only cloud tests; new `docker-smoke` job builds the root image and exercises `/health`, `/insert`, `/query` against Qdrant; workflows declare least-privilege `permissions: contents: read`; publishing verifies the release tag matches the package version; mypy runs without a global `--ignore-missing-imports` (per-module overrides in `pyproject.toml`).
- `.gitignore` entries for secrets, IDE files, and coverage artifacts.

### Docs
- README repositioned around **spatial memory for Physical AI**: banner, demo GIF, a verified 60-second in-process quick start, use cases, and a one-line MCP setup. Adds `CITATION.cff`, issue/PR templates, and a social-preview image (`docs/assets/`); the internal project review and next-steps plan moved under `docs/`.
- README performance section rewritten from `benchmarks/results/spatial_scale_final.json` (in-process and Qdrant at 100k and 1M records), with a list of where LOCI is still slower than plain Qdrant; Docker quick-start examples now send correctly-sized vectors.
- `BENCHMARK_RESULTS.md` (new): gate verdicts, before/after tables, what was tried and dropped, and open decisions for the spatial query work. `docs/BENCHMARK_METHODOLOGY.md` describes the spatial scale benchmark; `benchmarks/BASELINE.md` holds the "before" numbers.
- `docs/NOVELTY.md` and `docs/BENCHMARK_METHODOLOGY.md` corrected to the measured results in `benchmarks/results/latest.json` (naive Qdrant is faster on pure spatial filtering; LOCI's measured win is combined tight spatial+temporal at N=10k, ~2x).
- `ARCHITECTURE.md`: documents all three clients (incl. `LocalLociClient`/`MemoryStore`), the actual `predict_and_retrieve` default (searches all stored history; explicit window optional), and a new "Known Limitations and Planned Refactors" section.
- `SECURITY.md` points to GitHub private vulnerability reporting; `docs/WORLD_MODEL_INTEGRATION.md` fixes the install name (`loci-stdb`); `NEXT_STEPS.md` (now `docs/NEXT_STEPS.md`) and `ROADMAP.md` refreshed with the deferred refactors.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `SECURITY.md` added for open-source readiness.
- `docs/IMPLEMENTATION_READINESS.md` (new, linked from `ROADMAP.md`): pilot scope, ingestion data contracts, reliability checks, live-Qdrant benchmark protocol and acceptance gates.

### Upgrade notes
- **Euclidean scores change scale.** Before 0.4.0 the Qdrant clients returned Qdrant's raw Euclidean distance as `score` (lower was better, and decay multiplied that raw value) while the local client returned `-distance`. All three clients now return `score = -distance` (higher is better) and `decayed_score = 1 / (1 + distance) × recency` in `(0, 1]`. Re-tune any thresholds on `score` or `decayed_score` for `distance="euclidean"`.
- **FLOAT payload indexes are recommended, not required.** New `{prefix}loci_data` / `{prefix}loci_summary` collections are created with FLOAT indexes on `x`, `y`, `z` and `confidence`. `loci migrate-layout` creates them on the target collections it creates (an existing target is left as is). Collections created before this change keep returning correct results because Qdrant evaluates Range conditions on unindexed payload fields by scanning; add the indexes with `create_payload_index(collection, field, PayloadSchemaType.FLOAT)` for both collections before benchmarking (snippet in `docs/IMPLEMENTATION_READINESS.md`).
- **Spatial query performance work: no migration.** Stored payloads, the
  Hilbert encoding and collection configuration are unchanged, and public
  method signatures are the same. To get the faster Qdrant box path on a
  collection created before the FLOAT indexes existed, add them on `x`, `y`,
  `z` (previous note); until then the client sends the old request.
- **Plan in-process memory by vector size.** About 3.5 KB per record at
  dim 128 and about 8.5 KB per record at dim 512 at one million records.
- **Programs that fork on macOS** should set `no_proxy=*` if a child uses a
  Qdrant client, as for any HTTP client created after a fork.
- **Local Qdrant responses are uncompressed.** If you reach a remote Qdrant
  through a tunnel on `localhost` / `127.0.0.1`, expect more bytes over the
  tunnel.
- **If you rely on which of several exactly tied results is returned**, check
  the behaviour notes above; the order among ties changed on both backends.
- **Deploy the cloud API before or together with the updated SDK.** Older servers silently ignore `min_confidence`, `prev_state_id` and `next_state_id` in requests and omit them from responses.

---

## [0.3.0] — 2026-03-01

### Added
- ADR-3: Spatial deduplication cross-frame NMS pipeline.
- ADR-2: Cross-frame temporal consensus buffer.
- ADR-1: Confidence filtering pipeline.
- Precomputed numpy Hilbert LUT replacing itertools enumeration.
- Retrieval benchmark and vectorised `MemoryStore`.

---

## [0.2.0] — 2025-12-01

### Added
- Phase A demo: `demo_spatial` assistive AI backend (voice + camera + WebSocket).
- `LociClient.insert` / `LociClient.query` high-level API.
- FastAPI REST server (`server.py`).

---

## [0.1.0] — 2025-10-01

### Added
- Initial release: `WorldState`, `MemoryStore`, Qdrant integration, Hilbert curve spatial indexing.
