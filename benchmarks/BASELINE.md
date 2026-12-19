# Spatial query baseline (before the scale work)

These are the "before" numbers. The final results, with before/after tables and
gate verdicts, are in [BENCHMARK_RESULTS.md](../BENCHMARK_RESULTS.md).

Code under test: commit `59f0468` (loci-stdb 0.4.0), `loci_core` 0.3.0 installed.
Measured 2026-12-05 with `benchmarks/bench_spatial_scale.py`; raw data in
`results/spatial_scale_baseline.json`, profiles in `results/profiles/`.

**Machine:** Apple M5 Max, 18 cores, 128 GB RAM, macOS 26.7.1, Python 3.12.13,
numpy 2.5.5. **Qdrant:** server 1.18.3 in Docker (8 GB VM) on the same machine,
client 1.20.0, REST.

**Setup for every number below:** vector size 128, 200 timed queries after 20
warm-up queries, `limit=10` (500 for the "what changed" pair), `decay_lambda=0`
so results can be compared with brute force, `epoch_size_ms=5000`. Every query
returned exactly the brute-force top-k (identical fraction 1.000, recall 1.000),
except in the Qdrant 1M section, which also covers vector size 512.

Datasets: **uniform** is random points in a 100 x 100 x 5 m site over 30 days.
**patrol** is four robots re-observing the same waypoints lap after lap, so many
records share a place and a label.

## In-process backend (`LocalLociClient`), p50 / p95 in ms

| Scenario | uniform 10k | uniform 100k | uniform 1M | patrol 10k | patrol 100k |
|---|---|---|---|---|---|
| Small box (2 m cube) | 1.7 / 1.9 | 15.0 / 16.1 | **195 / 206** | 1.9 / 2.8 | 20.8 / 23.3 |
| Medium box (1% of site) | 3.8 / 4.5 | 29.3 / 33.7 | **357 / 413** | 2.1 / 5.2 | 20.6 / 31.5 |
| Wide box (10% of site) | 32.3 / 44.3 | 299 / 422 | **2591 / 3040** (47 queries) | 24.3 / 36.1 | 263 / 439 |
| Small box + 1 h window | 1.7 / 2.0 | 16.5 / 21.9 | **119 / 130** | 1.2 / 1.3 | 17.7 / 19.0 |
| Label only | 3.4 / 3.8 | 43.1 / 50.8 | **255 / 274** | 1.4 / 4.0 | 28.4 / 91.2 |
| "What changed" pair | 3.8 / 4.4 | 36.1 / 38.9 | **243 / 260** | 2.9 / 3.2 | 37.8 / 40.4 |

Every scenario grows linearly with the number of records. At 1M all six miss
the 20 ms target by 6x to 150x.

Insert rate (records per second, batches of 10,000):

| | 1k | 10k | 100k | 1M |
|---|---|---|---|---|
| uniform | 80,826 | 82,804 | 15,245 | 1,394 |
| patrol | 114,974 | 105,653 | 2,868 | did not finish (122 rec/s when the 3,600 s budget ran out) |

Memory: about 4.3 KB of process RSS per record at uniform 1M (4.3 GB in total,
above the 4 GB line the brief asks to flag), 8.5 to 8.8 KB per record at 1k to
10k.

## Qdrant backend (`LociClient`), p50 / p95 in ms

| Scenario | uniform 10k | uniform 100k | patrol 10k | patrol 100k |
|---|---|---|---|---|
| Small box | 3.1 / 3.6 | 3.5 / 4.1 | 3.6 / 4.2 | 7.3 / 8.4 |
| Medium box | 5.0 / 5.6 | 6.0 / 6.6 | 4.8 / 5.9 | 10.1 / 11.6 |
| Wide box | 8.9 / 10.0 | 11.8 / 13.2 | 9.0 / 10.2 | 15.7 / 18.1 |
| Small box + 1 h window | 2.7 / 3.5 | 3.3 / 4.4 | 2.8 / 3.9 | 5.8 / 6.6 |
| Label only | 2.6 / 3.2 | 2.7 / 3.3 | 2.3 / 2.9 | 4.8 / 5.4 |
| "What changed" pair | 7.7 / 10.1 | 8.7 / 10.5 | 7.8 / 10.0 | 15.4 / 18.0 |

Caveats that matter:

- **The 1M Qdrant baseline is in its own section below.** The baseline insert
  path reached only 283 to 764 records per second against Qdrant (100k took 14
  to 18 minutes of wall time including back-off after connection resets, 4 to
  6 minutes of it inserting), so the 1M
  collections were loaded with the fixed insert path and the baseline query code
  was then timed against them.
- **These collections have no HNSW index.** Qdrant builds one per segment only
  above 10,000 KB of vectors; 100k vectors of size 128 spread over 8 segments
  stay below that, so every query here is an exact full scan. The 1M
  collections do have HNSW.
- The insert timing for uniform 100k is flagged invalid (connection resets
  during the load); query timings on that collection are unaffected.

## Qdrant backend at 1M records (baseline query code)

Query code: commit `59f0468`. Collections: loaded with the fixed insert path
(working tree on top of `2d7ff5b`), which stores the same points as the baseline
insert path: twelve 10k loads (insert one by one, batches of 1,000, interleaved
out-of-order batches; uniform and patrol; both clients) gave collections
identical to the baseline's in ids, payloads, vectors and payload indexes. All
four collections are green with HNSW built on every segment (7 or 8 segments).

p50 / p95 / p99 in ms (recall@10 against brute force; recall of the full result
for the "what changed" pair):

| Scenario | uniform, size 128 | patrol, size 128 | uniform, size 512 | patrol, size 512 |
|---|---|---|---|---|
| Small box | 6.8 / 7.6 / 8.6 (1.000) | 4.6 / 5.5 / 6.0 (1.000) | 8.2 / 9.8 / 10.4 (0.998) | 8.5 / 11.1 / 13.4 (1.000) |
| Medium box | 9.4 / 11.3 / 11.9 (1.000) | 8.1 / 9.8 / 10.1 (0.997) | 12.9 / 15.3 / 16.3 (0.978) | 11.4 / 13.4 / 13.9 (0.973) |
| Wide box | 21.0 / 24.9 / 26.4 (0.926) | 17.3 / 20.2 / 21.3 (0.772) | 17.3 / 26.4 / 76.6 (0.452) | 12.9 / 14.2 / 14.7 (0.763) |
| Small box + 1 h window | 3.1 / 4.1 / 4.4 (1.000) | 3.1 / 3.9 / 4.3 (1.000) | 3.7 / 5.1 / 5.5 (1.000) | 3.1 / 3.7 / 4.0 (1.000) |
| Label only | 4.7 / 6.2 / 6.7 (1.000) | 4.0 / 5.4 / 6.0 (0.995) | 7.3 / 8.6 / 10.1 (0.498) | 5.9 / 7.3 / 8.0 (0.982) |
| "What changed" pair | 16.7 / 20.4 / 21.5 (1.000) | 13.1 / 16.3 / 18.2 (1.000) | 24.5 / 27.8 / 28.9 (1.000) | 23.0 / 30.6 / 35.8 (1.000) |

- **Speed is mostly inside the target already; results are not.** With HNSW,
  filtered searches are approximate: the wide box returns the brute-force top 10
  in 0% to 54% of queries, label-only on uniform size 512 has recall 0.50, and
  the medium box drops to 0.97 at size 512. At 100k (no HNSW, exact scan) every
  query was exact.
- The "what changed" pair is at or over 20 ms p95 on three of four collections.

Where a baseline query spends its time at 1M (mean per query, uniform size 128,
Qdrant's own `time` field against client wall time): wide box 20.5 ms = 11.6 ms
inside Qdrant + 4.1 ms HTTP transfer and connection set-up + 4.9 ms client
(building a 106 KB filter of Hilbert ids, parsing). "What changed" pair 14.1 ms
= 3.0 ms inside Qdrant + 6.7 ms transfer (320 KB of JSON with 1,000 vectors,
gzip) + 4.4 ms client. Every query also pays about 1 ms for a `get_collection`
probe of the summary collection, which does not exist here.

## Where the time goes

In-process (cProfile, patrol 100k, small box): 99% of a query is
`MemoryStore.search` calling `_matches` once per stored point in Python
(100,000 calls and about 4 dict lookups each per query). Scoring, the Hilbert
cover, deep copies of the 30 returned points and decay together are under 3%.
The wide box adds a second cost: a `MatchAny` list of thousands of Hilbert ids
checked per point.

In-process insert: `_find_latest_predecessor` scans every stored point once per
distinct `scene_id` in a batch, so inserts are quadratic when scenes repeat
(patrol) and still slow down with size on uniform data.

Qdrant (cProfile, patrol 100k, wide box): about 75% of client time is the two
HTTP round trips (data collection, then summary collection, one after the
other); the rest is client-side request building and result handling. Insert cost is one `set_payload` request per
linked point on a new TCP connection each time.

## What the README said

When this baseline was taken, the README benchmark table (97.5 ms at 100
records, 580 ms at 1,000) did not match the code, which was more than 100x
faster at those sizes. The README now carries the final numbers.
