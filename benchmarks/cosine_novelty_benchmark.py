#!/usr/bin/env python3
"""Compare the legacy pure-Python cosine helpers with the vectorised ones.

Two suites, both checking that the two implementations agree:

1. micro      best-match cosine over k candidate vectors, for a grid of k x dim
2. end-to-end Loci.novelty / Loci.recall latency on in-memory stores of N points;
              the legacy helpers are patched in per query, so both variants run
              in the same process against the same store

Run:  python benchmarks/cosine_novelty_benchmark.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import statistics
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

import loci.retrieval.predict as predict_module
import loci.sdk as sdk_module
from loci import Loci
from loci.retrieval.similarity import best_clamped_cosine
from loci.schema import WorldState

SEED = 42
TOLERANCE = 1e-9
RESULTS = Path(__file__).parent / "results" / "cosine_novelty_latest.json"


# --- legacy implementations, copied verbatim from before vectorisation ---------------


def legacy_predict_cosine(a: Any, b: Any) -> float:
    if a is None or b is None or len(a) != len(b) or len(a) == 0:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def legacy_predict_clamped(a: Any, b: Any) -> float:
    similarity = legacy_predict_cosine(a, b)
    if not math.isfinite(similarity):
        return 0.0
    return max(0.0, min(1.0, similarity))


def legacy_sdk_clamped(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += float(x) * float(y)
        na += float(x) * float(x)
        nb += float(y) * float(y)
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


def legacy_sdk_best(vector: Sequence[float], matches: Sequence[WorldState]) -> float:
    if not matches:
        return 0.0
    return max(legacy_sdk_clamped(vector, state.vector) for state in matches)


def legacy_predict_best(query: Any, vectors: Sequence[Any] | np.ndarray) -> float:
    return max((legacy_predict_clamped(query, v) for v in vectors), default=0.0)


@contextmanager
def legacy_helpers() -> Iterator[None]:
    saved = (sdk_module._best_cosine, predict_module.best_clamped_cosine)
    sdk_module._best_cosine = legacy_sdk_best
    predict_module.best_clamped_cosine = legacy_predict_best
    try:
        yield
    finally:
        sdk_module._best_cosine, predict_module.best_clamped_cosine = saved


# --- helpers ----------------------------------------------------------------------


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


def time_call(fn: Callable[[], object], min_seconds: float = 0.05) -> list[float]:
    """Per-call latencies in microseconds, batching fast calls for timer resolution."""
    fn()
    start = time.perf_counter()
    fn()
    single = time.perf_counter() - start
    batch = max(1, int(1e-4 / max(single, 1e-9)))
    samples: list[float] = []
    deadline = time.perf_counter() + min_seconds
    while len(samples) < 15 or time.perf_counter() < deadline:
        start = time.perf_counter()
        for _ in range(batch):
            fn()
        samples.append((time.perf_counter() - start) / batch * 1e6)
        if len(samples) >= 2000:
            break
    return samples


def summarise(samples: list[float]) -> dict[str, float]:
    return {"p50_us": statistics.median(samples), "p95_us": percentile(samples, 95)}


# --- suite 1: micro ---------------------------------------------------------------


def run_micro(ks: list[int], dims: list[int], rng: random.Random) -> list[dict[str, Any]]:
    print("\n== micro: best clamped cosine over k candidates (p50 / p95 in µs)")
    print(
        f"{'k':>6} {'dim':>6} {'legacy sdk':>18} {'legacy predict':>18} "
        f"{'vectorised':>18} {'speedup':>8}"
    )
    rows = []
    for k in ks:
        for dim in dims:
            query = [rng.gauss(0, 1) for _ in range(dim)]
            cands = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(k)]
            states = [WorldState(x=0, y=0, z=0, timestamp_ms=0, vector=v) for v in cands]
            sdk = summarise(time_call(partial(legacy_sdk_best, query, states)))
            pred = summarise(time_call(partial(legacy_predict_best, query, cands)))
            new = summarise(time_call(partial(best_clamped_cosine, query, cands)))
            diff = abs(best_clamped_cosine(query, cands) - legacy_predict_best(query, cands))
            speedup = min(sdk["p50_us"], pred["p50_us"]) / new["p50_us"]
            flag = "" if diff <= TOLERANCE else f"  MISMATCH {diff:.2e}"
            print(
                f"{k:>6} {dim:>6} {sdk['p50_us']:8.1f} /{sdk['p95_us']:8.1f} "
                f"{pred['p50_us']:8.1f} /{pred['p95_us']:8.1f} "
                f"{new['p50_us']:8.1f} /{new['p95_us']:8.1f} {speedup:7.1f}x{flag}"
            )
            rows.append(
                {
                    "k": k,
                    "dim": dim,
                    "legacy_sdk": sdk,
                    "legacy_predict": pred,
                    "vectorised": new,
                    "speedup_vs_fastest_legacy": speedup,
                    "max_abs_diff": diff,
                }
            )
    return rows


# --- suite 2: end-to-end ------------------------------------------------------------


def build_memory(n: int, dim: int, np_rng: np.random.Generator) -> tuple[Loci, np.ndarray]:
    memory = Loci(vector_size=dim)
    xyz = np_rng.random((n, 3))
    vectors = np_rng.standard_normal((n, dim))
    states = [
        WorldState(
            x=float(xyz[i, 0]),
            y=float(xyz[i, 1]),
            z=float(xyz[i, 2]),
            timestamp_ms=1_700_000_000_000 + i,
            vector=vectors[i].tolist(),
            scene_id="bench",
        )
        for i in range(n)
    ]
    for start in range(0, n, 5000):
        memory.client.insert_batch(states[start : start + 5000])
    return memory, vectors


def run_e2e(
    ns: list[int], dim: int, radii: list[float], limits: list[int], queries: int, seed: int
) -> list[dict[str, Any]]:
    print(f"\n== end-to-end (dim={dim}, {queries} queries per row, p50 / p95 in µs)")
    print(
        f"{'N':>7} {'call':>8} {'radius':>6} {'limit':>5} {'legacy':>18} {'vectorised':>18} "
        f"{'speedup':>8} {'mismatches':>10}"
    )
    np_rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        memory, stored = build_memory(n, dim, np_rng)
        t_query = 1_700_000_000_000 + n + 1
        for radius in radii:
            for limit in limits:
                legacy_us: list[float] = []
                new_us: list[float] = []
                mismatches = 0
                for q in range(queries):
                    pos = tuple(float(v) for v in np_rng.random(3))
                    familiar = q % 2 == 0
                    emb = stored[np_rng.integers(n)] if familiar else np_rng.standard_normal(dim)
                    call = partial(
                        memory.novelty, pos, t=t_query, embedding=emb, radius=radius, limit=limit
                    )
                    order = (True, False) if q % 2 else (False, True)
                    results: dict[bool, Any] = {}
                    for use_legacy in order:
                        start = time.perf_counter()
                        if use_legacy:
                            with legacy_helpers():
                                results[use_legacy] = call()
                        else:
                            results[use_legacy] = call()
                        elapsed = (time.perf_counter() - start) * 1e6
                        (legacy_us if use_legacy else new_us).append(elapsed)
                    old, new = results[True], results[False]
                    if (
                        abs(old.score - new.score) > TOLERANCE
                        or abs(old.best_cosine - new.best_cosine) > TOLERANCE
                        or old.is_novel != new.is_novel
                    ):
                        mismatches += 1
                rows.append(_e2e_row(n, "novelty", radius, limit, legacy_us, new_us, mismatches))
        recall_us = []
        for _ in range(queries):
            pos = tuple(float(v) for v in np_rng.random(3))
            start = time.perf_counter()
            memory.recall(pos, radius=radii[0])
            recall_us.append((time.perf_counter() - start) * 1e6)
        rows.append(_e2e_row(n, "recall", radii[0], 0, recall_us, recall_us, 0))
    return rows


def _e2e_row(
    n: int, call: str, radius: float, limit: int, legacy: list[float], new: list[float], bad: int
) -> dict[str, Any]:
    old_s, new_s = summarise(legacy), summarise(new)
    speedup = old_s["p50_us"] / new_s["p50_us"]
    label = "control" if call == "recall" else f"{speedup:7.2f}x"
    print(
        f"{n:>7} {call:>8} {radius:>6} {limit or '-':>5} "
        f"{old_s['p50_us']:8.0f} /{old_s['p95_us']:8.0f} "
        f"{new_s['p50_us']:8.0f} /{new_s['p95_us']:8.0f} {label:>8} {bad:>10}"
    )
    return {
        "n": n,
        "call": call,
        "radius": radius,
        "limit": limit,
        "legacy": old_s,
        "vectorised": new_s,
        "speedup": speedup,
        "mismatches": bad,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small grid for a fast sanity run")
    parser.add_argument("--dim", type=int, default=256, help="embedding size for end-to-end")
    parser.add_argument("--queries", type=int, default=200, help="queries per end-to-end row")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()

    if args.quick:
        ks, dims = [1, 10, 100], [16, 768]
        ns, radii, limits, queries = [1_000, 10_000], [0.08], [5], min(args.queries, 50)
    else:
        ks, dims = [1, 5, 10, 50, 100, 1000], [16, 128, 512, 768, 1152]
        ns, radii, limits, queries = (
            [1_000, 10_000, 100_000],
            [0.05, 0.08, 0.2],
            [5, 50],
            args.queries,
        )

    rng = random.Random(args.seed)
    micro = run_micro(ks, dims, rng)
    e2e = run_e2e(ns, args.dim, radii, limits, queries, args.seed)

    mismatches = sum(r["max_abs_diff"] > TOLERANCE for r in micro) + sum(
        r["mismatches"] for r in e2e
    )
    report = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "seed": args.seed,
        "quick": args.quick,
        "micro": micro,
        "end_to_end": e2e,
        "mismatches": mismatches,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nmismatches: {mismatches}  ->  {args.output}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
