# Spatial query baseline (before the scale work)

Code under test: commit `59f0468` (loci-stdb 0.4.0), `loci_core` 0.3.0 installed.
Measured 2026-12-05 with `benchmarks/bench_spatial_scale.py`; raw data in
`results/spatial_scale_baseline.json`, profiles in `results/profiles/`.

**Machine:** Apple M5 Max, 18 cores, 128 GB RAM, macOS 26.7.1, Python 3.12.13,
numpy 2.5.5. **Qdrant:** server 1.18.3 in Docker (8 GB VM) on the same machine,
client 1.20.0, REST.

**Setup for every number below:** vector size 128, 200 timed queries after 20
warm-up queries, `limit=10` (500 for the "what changed" pair), `decay_lambda=0`
so results can be compared with brute force, `epoch_size_ms=5000`. Every query
returned exactly the brute-force top-k (identical fraction 1.000, recall 1.000).

Datasets: **uniform** is random points in a 100 x 100 x 10 m site over 30 days.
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
above the 4 GB line the brief asks to flag), 8.6 to 8.8 KB per record at 1k to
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

- **No 1M Qdrant baseline yet.** The public insert path reached only 283 to 764
  records per second against Qdrant (100k took 6 to 18 minutes including
  back-off after connection resets), so a 1M load was not practical. The 1M
  collections are loaded once the insert path is fixed, and the baseline query
  code is then timed against the same collections (the stored format does not
  change).
- **These collections have no HNSW index.** Qdrant builds one per segment only
  above 10,000 KB of vectors; 100k vectors of size 128 spread over 8 segments
  stay below that, so every query here is an exact full scan. The 1M numbers
  will exercise a different code path.
- The insert timing for uniform 100k is flagged invalid (connection resets
  during the load); query timings on that collection are unaffected.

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

## What the README says today

The README benchmark table (97.5 ms at 100 records, 580 ms at 1,000) does not
match current code, which is more than 100x faster at those sizes. It is replaced
in the final phase.
