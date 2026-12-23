# Novelty scoring performance

Where the time goes when LOCI scores novelty and how the final similarity step
is computed.

## Where novelty is computed

`Loci.novelty()` runs three stages:

1. **Candidate filter.** The Hilbert index and the exact `x`/`y`/`z`/time
   checks narrow the store to points near the query.
2. **Candidate ranking.** The in-memory backend scores those points against
   the query with NumPy (`_score_fast` / `_score_exact` in
   `loci/backends/memory.py`) and returns the top `limit * 2`.
3. **Novelty score.** `rerank_prediction_candidates` and `Loci.novelty` compute
   `1 - best clamped cosine` between the query and those few candidates
   (10 with the default `limit=5`).

Stage 3 used to be four separate pure-Python cosine loops with slightly
different edge-case handling (`loci/sdk.py`, `loci/retrieval/predict.py`,
`loci/mcp/server.py`, `loci/vlm_wakeup.py`). They now share
`loci/retrieval/similarity.py`:

| Function | Returns |
|---|---|
| `cosine_many(query, vectors)` | Unclamped cosine to each vector, as a float64 array |
| `best_clamped_cosine(query, vectors)` | Highest cosine clamped to `[0, 1]`, `0.0` for no vectors |
| `clamped_cosine(a, b)` | One pair, clamped to `[0, 1]` |

A missing, empty, length-mismatched, zero-norm or non-finite comparison scores
`0.0` in every helper, so a malformed vector can never make an observation look
familiar. Before this change `loci/sdk.py` did not guard against NaN or
infinity, and every loop divided by `sqrt(norm_a * norm_b)`, which underflows to
zero and raises `ZeroDivisionError` for very small but non-zero vectors; the
helpers take the two square roots separately.

## Implementation notes

Candidate vectors reach stage 3 as Python lists (`WorldState.vector`), and
converting them to an array takes most of the time: for 100 x 768 floats the
conversion takes about 1 000 µs and the matrix product about 17 µs. The helpers
convert with `np.fromiter`, which is faster than `np.asarray` for lists. They
use a plain loop for a single candidate or at most 1 024 elements, where the
conversion would cost more than it saves.

## Results

Run with `python benchmarks/cosine_novelty_benchmark.py` (`--quick` for a
smaller grid). The script copies the previous pure-Python helpers in as
`legacy_*` and patches them in per query, so both variants score the same store
in the same process. It exits non-zero if any result differs by more than
`1e-9`; the full run reports 0 mismatches. Raw numbers:
[`benchmarks/results/cosine_novelty_latest.json`](../benchmarks/results/cosine_novelty_latest.json).

**Stage 3 alone** (median µs, candidates as Python lists; legacy is the faster
of the two old loops):

| k | dim | Legacy | New | Speed-up |
|---|---|---|---|---|
| 1 | 768 | 25.6 | 25.7 | 1.0x |
| 5 | 768 | 125.4 | 67.3 | 1.9x |
| 10 | 768 | 247.4 | 112.6 | 2.2x |
| 10 | 16 | 9.5 | 10.7 | 0.9x |
| 100 | 768 | 2 512.9 | 939.6 | 2.7x |
| 1 000 | 768 | 25 917.4 | 9 625.0 | 2.7x |

`Loci.novelty` itself also computes `best_cosine` through the former
`loci/sdk.py` loop, which was about 2x slower than the `predict.py` loop, so its
real gain at stage 3 is roughly double the figures above.

**End to end** (`Loci.novelty`, 256-dim, 200 queries per row, p50 µs):

| N stored | radius | limit | Legacy | New | Speed-up |
|---|---|---|---|---|---|
| 1 000 | 0.08 | 5 | 416 | 382 | 1.09x |
| 10 000 | 0.08 | 5 | 568 | 468 | 1.21x |
| 10 000 | 0.08 | 50 | 1 521 | 829 | 1.83x |
| 100 000 | 0.05 | 5 | 530 | 431 | 1.23x |
| 100 000 | 0.05 | 50 | 2 634 | 1 420 | 1.86x |
| 100 000 | 0.2 | 50 | 3 615 | 2 376 | 1.52x |

With the default `limit=5`, novelty is 10-30% faster; with larger `limit`
values it is up to about 2x faster. `Loci.recall` does not use these helpers
and is reported as a control.
