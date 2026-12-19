#!/usr/bin/env python3
"""Spatial box query scale benchmark for the PUBLIC LOCI clients.

Measures ``client.query`` latency (p50/p95/p99) for spatial box, box + time
window, label-only and "what changed" query pairs at N = 1k .. 1M records, on
the in-process backend (``LocalLociClient``) and on Qdrant (``LociClient``),
and checks every timed query against a brute-force reference.

Only the public client API is used (``insert_batch``, ``query``), plus
optional ``getattr``-guarded introspection, so the same file runs unmodified
against older library commits (``PYTHONPATH=<worktree> python bench_...``).

Conventions (see docs/BENCHMARK_METHODOLOGY.md):

* ``decay_lambda=0`` so results are an exact top-k comparable with brute
  force (the library default is > 0 and wall-clock dependent).
* Query vectors are seeded random unit vectors in every scenario.
* Site is 100 x 100 x 5 m mapped per axis onto the unit cube.
* Empty-query frequency is reported separately from recall (an empty query
  scores recall 1.0).
* Each invocation read-modify-writes one JSON file: the cell keyed by
  (backend, dataset, n, dim, label) is replaced, other cells are kept.
  Scenarios the new run did not time are carried over from the replaced cell
  (each scenario records its own commit and date), so a load-only or
  single-scenario rerun never erases earlier timings. The file is
  checkpointed after the load and after every scenario.
* Run one size per process for RSS-per-record numbers (allocator memory kept
  from an earlier cell biases the next one), and never run two benchmark
  processes against the same Qdrant instance at once.

Examples:
    python benchmarks/bench_spatial_scale.py --backend local --dataset patrol \
        --sizes 1000,10000 --label baseline
    python benchmarks/bench_spatial_scale.py --backend qdrant --dataset patrol \
        --sizes 100000 --phase load --label baseline
    python benchmarks/bench_spatial_scale.py --backend qdrant --dataset patrol \
        --sizes 100000 --phase query --label baseline
"""

from __future__ import annotations

import argparse
import cProfile
import fcntl
import functools
import gc
import hashlib
import importlib
import io
import json
import logging
import os
import platform
import pstats
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import qdrant_client
from qdrant_client import QdrantClient
from qdrant_client import models as qmodels

import loci
from loci import LocalLociClient, LociClient, WorldState

# ── Constants ──────────────────────────────────────────────────────────────

GENERATOR_VERSION = 2  # bump whenever dataset generation changes
SCHEMA_VERSION = 2
SITE_M = (100.0, 100.0, 5.0)
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
SPAN_MS = 30 * DAY_MS
T_END_MS = 1_790_000_000_000  # fixed (2026-09-21T14:13:20Z), never wall clock
T_START_MS = T_END_MS - SPAN_MS
EPOCH_SIZE_MS = 5000
DECAY_LAMBDA = 0.0
INSERT_CHUNK = {"local": 10_000, "qdrant": 1_000}
QDRANT_CONTAINER = "benchmarks-qdrant-1"
BENCH_PREFIX = "bench_"

CLASS_NAMES = [
    "pallet", "shelf", "forklift", "crate", "door", "charger", "cone", "barrel",
    "cart", "bin", "rack", "extinguisher", "sign", "ladder", "conveyor", "desk",
    "chair", "drum", "toolbox", "person",
]  # fmt: skip
UNIFORM_SCENES = 10
PATROL_ROBOTS = 4
PATROL_JITTER_M = 0.05
PATROL_P_MOVE = 0.004  # per object per lap
PATROL_P_REMOVE = 0.002
PATROL_P_ADD = 0.002
PATROL_TS_NOISE_MS = 2000.0
PATROL_OBS_NOISE = 0.1  # norm of the per-observation embedding noise

SMALL_BOX_M = 2.0
SMALL_BOX_OFFSET_M = 0.5
MEDIUM_BOX_M = 10.0
WIDE_BOX_M = 31.6
WAYPOINT_BOX_M = 5.0
WHAT_CHANGED_W_MS = 24 * HOUR_MS
WHAT_CHANGED_LIMIT = 500
DEFAULT_LIMIT = 10

SLOW_WARMUP_S = 5.0
MIN_TIMED = 3
LOW_SAMPLE_N = 20
MAX_CHECKED = 200
TIE_EPS = 1e-6
PROFILE_QUERIES = 5
INDEX_POLL_S = 0.5
INDEX_SETTLE_S = 3.0  # green + optimizer ok + indexed count unchanged for this long = settled
INDEX_STALL_S = 60.0  # longer settle when HNSW is expected but not (yet) fully built
INDEX_POLL_RETRIES = 20  # consecutive failed status polls tolerated (2 s apart)
# The Qdrant client opens one TCP connection per request and insert_batch issues
# one set_payload per linked point, so a load leaves thousands of client sockets
# in TIME_WAIT (30 s on macOS). Requests start failing at roughly 9.5k of them, so
# the load pauses between chunks while the count is high (pause excluded from
# insert_s and from the load budget) and waits for them to drain before timing.
TIME_WAIT_HIGH = 4000
TIME_WAIT_POLL_S = 1.0
TIME_WAIT_MAX_PAUSE_S = 45.0  # our own sockets are gone by then; the rest is not ours
POST_LOAD_SETTLE_S = 35.0
CLIENT_TIMEOUT_NOTE = (
    " (LociClient builds its QdrantClient with the default request timeout and exposes no "
    "argument for it, so this limit is reached long before the benchmark's own time limits)"
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

SCENARIOS = {
    "small_box": "2 m cube centred on a random record (+ up to 0.5 m offset), limit 10",
    "medium_box": "10 x 10 m footprint, full height (1% of site), fully inside the site, limit 10",
    "wide_box": "31.6 x 31.6 m footprint, full height (10% of site), fully inside, limit 10",
    "small_box_1h": "small_box + 1 h window ending at the centre record's timestamp, limit 10",
    "label_only": "no box, no window, scene_id payload filter, limit 10",
    "what_changed_pair": (
        "5 x 5 m full-height waypoint box queried twice (previous 24 h, last 24 h), "
        "limit 500; sample = sum of both calls"
    ),
}


class TimeLimitExceededError(BaseException):
    """Raised from SIGALRM. BaseException so library retry loops cannot swallow it."""


class WarningCounter(logging.Handler):
    """Counts WARNING+ records from the ``loci`` logger (e.g. transient-retry notices)."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1
        print(f"  [loci {record.levelname}] {record.getMessage()}", file=sys.stderr)


LIBRARY_WARNINGS = WarningCounter()


# ── Data model ─────────────────────────────────────────────────────────────


@dataclass
class Dataset:
    """Benchmark-owned numpy copy of everything inserted (rows ordered by timestamp)."""

    name: str
    x: np.ndarray  # float64 unit coordinates, exactly what WorldState receives
    y: np.ndarray
    z: np.ndarray
    ts: np.ndarray  # int64 ms
    vecs: np.ndarray  # float32 (n, dim), unit norm
    conf: np.ndarray  # float64
    scene_code: np.ndarray  # int32 index into scene_names
    scene_names: list[str]
    label_code: np.ndarray  # int32 index into CLASS_NAMES
    extra_meta: dict[str, np.ndarray]
    info: dict[str, Any]
    vec_norm: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.vec_norm = np.linalg.norm(self.vecs.astype(np.float64), axis=1)

    @property
    def n(self) -> int:
        return int(self.ts.shape[0])


@dataclass
class Call:
    """One ``client.query`` invocation plus what the reference needs."""

    vector: list[float]
    bounds: dict[str, float] | None
    window: tuple[int, int] | None
    limit: int
    scene_filter: str | list[str] | None = None
    scene_codes: np.ndarray | None = None

    def kwargs(self) -> dict[str, Any]:
        extra = None if self.scene_filter is None else {"scene_id": self.scene_filter}
        return {
            "vector": self.vector,
            "spatial_bounds": self.bounds,
            "time_window_ms": self.window,
            "limit": self.limit,
            "_extra_payload_filter": extra,
        }


@dataclass
class Sample:
    """One timed query (one or more back-to-back calls)."""

    call_s: list[float]
    hits: list[list[int | None]]  # metadata["i"] per returned hit, per call
    stats: dict[str, float | None]


# ── Dataset generation ─────────────────────────────────────────────────────


def _unit_rows(rng: np.random.Generator, rows: int, dim: int) -> np.ndarray:
    v = rng.standard_normal((rows, dim), dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def _class_probs() -> np.ndarray:
    p = 1.0 / np.arange(1, len(CLASS_NAMES) + 1)
    return p / p.sum()


def generate_uniform(n: int, dim: int, seed: int) -> Dataset:
    """Uniform positions and timestamps, 10 random scenes, random unit vectors."""
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.integers(T_START_MS, T_END_MS + 1, size=n, dtype=np.int64))
    pos_m = rng.random((n, 3)) * np.array(SITE_M)
    return Dataset(
        name="uniform",
        x=pos_m[:, 0] / SITE_M[0],
        y=pos_m[:, 1] / SITE_M[1],
        z=pos_m[:, 2] / SITE_M[2],
        ts=ts,
        vecs=_unit_rows(rng, n, dim),
        conf=rng.uniform(0.5, 1.0, size=n),
        scene_code=rng.integers(0, UNIFORM_SCENES, size=n).astype(np.int32),
        scene_names=[f"scene-{k}" for k in range(UNIFORM_SCENES)],
        label_code=rng.choice(len(CLASS_NAMES), size=n, p=_class_probs()).astype(np.int32),
        extra_meta={},
        info={"scenes": UNIFORM_SCENES},
    )


def _patrol_vectors(
    rng: np.random.Generator, obj_emb: np.ndarray, obj_idx: np.ndarray, dim: int
) -> np.ndarray:
    """Per-observation vectors: object embedding + small noise, re-normalised."""
    out = np.empty((obj_idx.shape[0], dim), dtype=np.float32)
    scale = np.float32(PATROL_OBS_NOISE / np.sqrt(dim))
    for lo in range(0, obj_idx.shape[0], 100_000):
        sl = slice(lo, lo + 100_000)
        block = obj_emb[obj_idx[sl]] + scale * rng.standard_normal(
            (obj_idx[sl].shape[0], dim), dtype=np.float32
        )
        out[sl] = block / np.linalg.norm(block, axis=1, keepdims=True)
    return out


def generate_patrol(n: int, dim: int, seed: int) -> Dataset:
    """4 robots lapping fixed routes for 30 days, re-observing the same objects.

    Fully vectorised: an (object x lap) activity matrix decides which object
    is observed on which lap; the lap count is the smallest one whose
    observation total reaches ``n`` and the time-ordered tail of the last lap
    is cut so the total is exactly ``n``. Timestamps are then rescaled so the
    last kept observation lands on T_END_MS (the "last 24 h" is fully populated).
    """
    rng = np.random.default_rng(seed)
    m = int(np.clip(round(n / 250), 40, 4000))
    max_laps = 2 * int(np.ceil(n / m)) + 2
    n_added_pool = int(rng.binomial(m * (max_laps - 1), PATROL_P_ADD))
    pool = m + n_added_pool

    first_lap = np.zeros(pool, dtype=np.int64)
    first_lap[m:] = rng.integers(1, max_laps, size=n_added_pool)
    remove_lap = first_lap + rng.geometric(PATROL_P_REMOVE, size=pool)
    laps_axis = np.arange(max_laps)
    active = (first_lap[:, None] <= laps_axis) & (laps_axis < remove_lap[:, None])
    cum_obs = np.cumsum(active.sum(axis=0))
    if cum_obs[-1] < n:
        raise RuntimeError(f"patrol generator: {max_laps} laps yield only {cum_obs[-1]} < {n}")
    laps = int(np.searchsorted(cum_obs, n) + 1)
    active = active[:, :laps]

    moves = (rng.random((pool, laps)) < PATROL_P_MOVE) & active
    moves &= laps_axis[:laps] > first_lap[:, None]  # no move on an object's first lap
    version = np.cumsum(moves, axis=1)
    base_m = rng.random((pool, int(version.max()) + 1, 3)) * np.array(SITE_M)
    low = rng.random(base_m.shape[:2]) < 0.85  # z mostly 0-2 m
    base_m[..., 2] = np.where(low, base_m[..., 2] * 0.4, 2.0 + base_m[..., 2] * 0.6)

    obj_class = rng.choice(len(CLASS_NAMES), size=pool, p=_class_probs()).astype(np.int32)
    centroids = _unit_rows(rng, len(CLASS_NAMES), dim)
    obj_emb = centroids[obj_class] + np.float32(0.6) * _unit_rows(rng, pool, dim)
    obj_emb /= np.linalg.norm(obj_emb, axis=1, keepdims=True)
    robot = rng.integers(0, PATROL_ROBOTS, size=pool)
    route_pos = rng.random(pool)  # fixed position of the object along its robot's route

    lap_idx, obj_idx = np.nonzero(active.T)
    lap_ms = SPAN_MS / laps
    ts_f = T_START_MS + (lap_idx + 0.9 * route_pos[obj_idx]) * lap_ms
    ts_f += rng.normal(0.0, PATROL_TS_NOISE_MS, size=ts_f.shape[0])
    order = np.argsort(ts_f, kind="stable")[:n]
    lap_idx, obj_idx, rel = lap_idx[order], obj_idx[order], ts_f[order] - T_START_MS
    ts_scaled = T_START_MS + rel * (SPAN_MS / rel[-1])
    ts = np.clip(np.rint(ts_scaled), T_START_MS, T_END_MS).astype(np.int64)
    kept = np.zeros(active.shape, dtype=bool)
    kept[obj_idx, lap_idx] = True

    pos_m = base_m[obj_idx, version[obj_idx, lap_idx]]
    pos_m = np.clip(pos_m + rng.normal(0.0, PATROL_JITTER_M, size=pos_m.shape), 0.0, SITE_M)
    seen = np.zeros(pool, dtype=bool)
    seen[obj_idx] = True
    info = {
        "M": m,
        "objects_total": int(seen.sum()),
        "laps": laps,
        "last_lap_partial": bool(cum_obs[laps - 1] > n),
        "robots": PATROL_ROBOTS,
        "classes": len(CLASS_NAMES),
        "moved": int((moves & kept).sum()),
        "removed": int(((remove_lap < laps) & seen).sum()),
        "added": int(((first_lap > 0) & seen).sum()),
        "jitter_sigma_m": PATROL_JITTER_M,
        "p_move": PATROL_P_MOVE,
        "p_remove": PATROL_P_REMOVE,
        "p_add": PATROL_P_ADD,
    }
    return Dataset(
        name="patrol",
        x=pos_m[:, 0] / SITE_M[0],
        y=pos_m[:, 1] / SITE_M[1],
        z=pos_m[:, 2] / SITE_M[2],
        ts=ts,
        vecs=_patrol_vectors(rng, obj_emb, obj_idx, dim),
        conf=rng.uniform(0.5, 1.0, size=n),
        scene_code=obj_idx.astype(np.int32),
        scene_names=[f"obj-{k}" for k in range(pool)],
        label_code=obj_class[obj_idx],
        extra_meta={"obj": obj_idx, "robot": robot[obj_idx], "lap": lap_idx},
        info=info,
    )


def generate_dataset(name: str, n: int, dim: int, seed: int) -> Dataset:
    return generate_uniform(n, dim, seed) if name == "uniform" else generate_patrol(n, dim, seed)


def dataset_key(name: str, n: int, dim: int, seed: int) -> dict[str, Any]:
    """Everything that determines the stored records (manifest identity)."""
    return {
        "generator_version": GENERATOR_VERSION,
        "dataset": name,
        "n": n,
        "dim": dim,
        "seed": seed,
        "site_m": list(SITE_M),
        "t_end_ms": T_END_MS,
        "span_ms": SPAN_MS,
        "epoch_size_ms": EPOCH_SIZE_MS,
    }


def build_states(ds: Dataset, lo: int, hi: int) -> list[WorldState]:
    """WorldState objects for rows [lo, hi); metadata["i"] is the row index."""
    xs, ys, zs = ds.x[lo:hi].tolist(), ds.y[lo:hi].tolist(), ds.z[lo:hi].tolist()
    tss, confs = ds.ts[lo:hi].tolist(), ds.conf[lo:hi].tolist()
    vecs = ds.vecs[lo:hi].tolist()
    scenes = ds.scene_code[lo:hi].tolist()
    labels = ds.label_code[lo:hi].tolist()
    extras = {k: v[lo:hi].tolist() for k, v in ds.extra_meta.items()}
    states = []
    for j in range(hi - lo):
        meta = {"i": lo + j, "label": CLASS_NAMES[labels[j]]}
        meta.update({k: v[j] for k, v in extras.items()})
        states.append(
            WorldState(
                x=xs[j],
                y=ys[j],
                z=zs[j],
                timestamp_ms=tss[j],
                vector=vecs[j],
                scene_id=ds.scene_names[scenes[j]],
                confidence=confs[j],
                metadata=meta,
            )
        )
    return states


# ── Query generation ───────────────────────────────────────────────────────


def _box(centre_m: np.ndarray, size_m: tuple[float, float, float]) -> dict[str, float]:
    """Axis-aligned box in metres -> unit-cube bounds, clipped to the site."""
    bounds: dict[str, float] = {}
    for axis, c, size, site in zip("xyz", centre_m, size_m, SITE_M, strict=True):
        bounds[f"{axis}_min"] = float(np.clip(c - size / 2, 0.0, site) / site)
        bounds[f"{axis}_max"] = float(np.clip(c + size / 2, 0.0, site) / site)
    return bounds


def _record_pos_m(ds: Dataset, i: int) -> np.ndarray:
    return np.array([ds.x[i], ds.y[i], ds.z[i]]) * np.array(SITE_M)


def _label_filter(ds: Dataset, rng: np.random.Generator) -> tuple[str | list[str], np.ndarray]:
    """uniform: one scene (scalar match); patrol: all object ids of one class (any-of)."""
    if ds.name == "uniform":
        k = int(rng.integers(0, len(ds.scene_names)))
        return ds.scene_names[k], np.array([k], dtype=np.int32)
    present = np.unique(ds.label_code)
    cls = int(rng.choice(present))
    codes = np.unique(ds.scene_code[ds.label_code == cls])
    return [ds.scene_names[int(c)] for c in codes], codes


def generate_queries(ds: Dataset, scenario: str, count: int, seed: int) -> list[list[Call]]:
    """Pre-generate ``count`` queries (each a list of back-to-back calls)."""
    rng = np.random.default_rng((seed, 7919, list(SCENARIOS).index(scenario)))
    dim = ds.vecs.shape[1]
    full_h = SITE_M[2] * 2  # clipped to the site -> full height
    queries: list[list[Call]] = []
    for _ in range(count):
        vec = _unit_rows(rng, 1, dim)[0].tolist()
        rec = int(rng.integers(0, ds.n))
        if scenario in ("small_box", "small_box_1h"):
            centre = _record_pos_m(ds, rec) + rng.uniform(
                -SMALL_BOX_OFFSET_M, SMALL_BOX_OFFSET_M, 3
            )
            bounds = _box(centre, (SMALL_BOX_M, SMALL_BOX_M, SMALL_BOX_M))
            window = None
            if scenario == "small_box_1h":
                t_hi = int(ds.ts[rec]) + int(rng.integers(0, 5 * 60_000))
                window = (max(0, t_hi - HOUR_MS), t_hi)
            queries.append([Call(vec, bounds, window, DEFAULT_LIMIT)])
        elif scenario in ("medium_box", "wide_box"):
            side = MEDIUM_BOX_M if scenario == "medium_box" else WIDE_BOX_M
            half = np.array([side / 2, side / 2, 0.0])
            centre = half + rng.random(3) * (np.array(SITE_M) - 2 * half)
            queries.append([Call(vec, _box(centre, (side, side, full_h)), None, DEFAULT_LIMIT)])
        elif scenario == "label_only":
            scene_filter, codes = _label_filter(ds, rng)
            queries.append([Call(vec, None, None, DEFAULT_LIMIT, scene_filter, codes)])
        else:  # what_changed_pair
            bounds = _box(_record_pos_m(ds, rec), (WAYPOINT_BOX_M, WAYPOINT_BOX_M, full_h))
            w = WHAT_CHANGED_W_MS
            previous = (T_END_MS - 2 * w, T_END_MS - w - 1)  # [T-2W, T-W) as inclusive ints
            latest = (T_END_MS - w, T_END_MS)
            queries.append(
                [
                    Call(vec, bounds, previous, WHAT_CHANGED_LIMIT),
                    Call(vec, bounds, latest, WHAT_CHANGED_LIMIT),
                ]
            )
    return queries


# ── Timing ─────────────────────────────────────────────────────────────────


class SuspendWatch:
    """Detects host suspend: wall clock advancing more than the monotonic clock.

    ``time.perf_counter`` does not tick while the machine sleeps, so timed
    samples exclude the sleep itself, but a sleep/wake cycle still drops
    connections and stalls the Qdrant VM. A non-zero value marks the
    measurement as disturbed. Budgets use ``elapsed_s`` (the larger of the
    two clocks) so a sleeping host cannot stretch a budget over days.
    """

    def __init__(self) -> None:
        self._wall = time.time()
        self._mono = time.perf_counter()

    def elapsed_s(self) -> float:
        return max(time.time() - self._wall, time.perf_counter() - self._mono)

    def suspended_s(self) -> float:
        gap = (time.time() - self._wall) - (time.perf_counter() - self._mono)
        return round(gap, 1) if gap > 1.0 else 0.0


def _failure_reason(what: str, exc: Exception) -> str:
    """DNF text for a raised library call; names the client timeout when that is the cause."""
    text = f"{what} raised {type(exc).__name__}: {exc}"[:500]
    transport = any(word in f"{type(exc).__name__} {exc}".lower() for word in ("timeout", "timed"))
    return text + CLIENT_TIMEOUT_NOTE if transport else text


def _raise_time_limit(_signum: int, _frame: object) -> None:
    raise TimeLimitExceededError


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Abort the enclosed block with TimeLimitExceededError after ``seconds`` (main thread)."""
    previous = signal.signal(signal.SIGALRM, _raise_time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 0.001))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _backend_stats(client: Any) -> dict[str, float | None]:
    """Candidate counters when the backend exposes them; None otherwise (never guessed)."""
    out: dict[str, float | None] = {
        "total_candidates": None,
        "hilbert_ids_in_filter": None,
        "rows_scanned": None,
    }
    query_stats = getattr(client, "last_query_stats", None)
    if query_stats is not None:
        out["total_candidates"] = getattr(query_stats, "total_candidates", None)
        out["hilbert_ids_in_filter"] = getattr(query_stats, "hilbert_ids_in_filter", None)
    search_stats = getattr(getattr(client, "store", None), "last_search_stats", None)
    if isinstance(search_stats, dict):
        out["rows_scanned"] = search_stats.get("rows_scanned")
    return out


def _hit_rows(hits: list[WorldState]) -> list[int | None]:
    rows: list[int | None] = []
    for hit in hits:
        i = (hit.metadata or {}).get("i")
        rows.append(int(i) if isinstance(i, int) else None)
    return rows


def run_query(client: Any, calls: list[Call], timeout_s: float) -> Sample:
    """Run one query's calls back to back; only ``client.query`` is inside the clock."""
    sample = Sample(call_s=[], hits=[], stats={})
    for call in calls:
        kwargs = call.kwargs()
        with time_limit(timeout_s):
            t0 = time.perf_counter()
            hits = client.query(**kwargs)
            elapsed = time.perf_counter() - t0
        sample.call_s.append(elapsed)
        sample.hits.append(_hit_rows(hits))
        for key, value in _backend_stats(client).items():
            if value is None:
                sample.stats.setdefault(key, None)
            else:
                sample.stats[key] = (sample.stats.get(key) or 0) + value
    return sample


def _latency_ms(seconds: list[float]) -> dict[str, float] | None:
    if not seconds:
        return None
    ms = np.asarray(seconds) * 1000.0
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return {
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(ms.max()),
        "mean": float(ms.mean()),
        "min": float(ms.min()),
    }


def time_scenario(
    client: Any, warm: list[list[Call]], timed: list[list[Call]], args: argparse.Namespace
) -> tuple[dict[str, Any], list[Sample]]:
    """Warm up, then time queries until --queries or the scenario budget is reached.

    Warm-up stops early when the first warm-up query is slower than 5 s or
    half the scenario budget is spent. At least MIN_TIMED timed samples are
    attempted even when the budget is already exhausted.
    """
    out: dict[str, Any] = {"warmup_done": 0, "warmup_note": None, "dnf": False, "dnf_reason": None}
    samples: list[Sample] = []
    warnings_before = LIBRARY_WARNINGS.count
    watch = SuspendWatch()
    start = time.perf_counter()
    timed_out = False
    try:
        for k, calls in enumerate(warm):
            sample = run_query(client, calls, args.query_timeout_s)
            out["warmup_done"] = k + 1
            if k == 0 and sum(sample.call_s) > SLOW_WARMUP_S:
                out["warmup_note"] = f"first warm-up query > {SLOW_WARMUP_S:g} s; rest skipped"
                break
            if watch.elapsed_s() > args.scenario_budget_s / 2:
                out["warmup_note"] = "warm-up stopped at half the scenario budget"
                break
        for calls in timed:
            if watch.elapsed_s() > args.scenario_budget_s and len(samples) >= MIN_TIMED:
                break
            samples.append(run_query(client, calls, args.query_timeout_s))
    except TimeLimitExceededError:
        out["dnf"], out["dnf_reason"] = True, f"single query > {args.query_timeout_s:g} s"
        timed_out = True
    except Exception as exc:  # noqa: BLE001 - a failing query is a finding, recorded as DNF
        out["dnf"], out["dnf_reason"] = True, _failure_reason("query", exc)
    # A timed-out query is missing from the samples, so the percentiles are biased low.
    out["latency_censored"] = timed_out
    out["max_lower_bound_ms"] = args.query_timeout_s * 1000.0 if timed_out else None
    out["n_timed"] = len(samples)
    out["library_warnings"] = LIBRARY_WARNINGS.count - warnings_before
    out["host_suspended_s"] = watch.suspended_s()
    out["budget_exhausted"] = not out["dnf"] and len(samples) < len(timed)
    out["wall_s"] = time.perf_counter() - start
    out["low_sample"] = len(samples) < LOW_SAMPLE_N
    out["latency_ms"] = _latency_ms([sum(s.call_s) for s in samples])
    n_calls = len(timed[0]) if timed else 0
    out["calls_per_query"] = n_calls
    out["per_call_latency_ms"] = (
        [_latency_ms([s.call_s[c] for s in samples]) for c in range(n_calls)]
        if n_calls > 1
        else None
    )
    out["result_count_mean"] = (
        float(np.mean([sum(len(h) for h in s.hits) for s in samples])) if samples else None
    )
    out["candidates"] = {
        f"{key}_mean": _mean_or_none([s.stats.get(key) for s in samples])
        for key in ("total_candidates", "hilbert_ids_in_filter", "rows_scanned")
    }
    return out, samples


def _mean_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return float(np.mean(present)) if present and len(present) == len(values) else None


# ── Brute-force reference and correctness ──────────────────────────────────


def reference_mask(ds: Dataset, call: Call) -> np.ndarray:
    """Exact inclusive filters on the same float64 values passed to WorldState."""
    mask = np.ones(ds.n, dtype=bool)
    if call.bounds is not None:
        b = call.bounds
        mask &= (ds.x >= b["x_min"]) & (ds.x <= b["x_max"])
        mask &= (ds.y >= b["y_min"]) & (ds.y <= b["y_max"])
        mask &= (ds.z >= b["z_min"]) & (ds.z <= b["z_max"])
    if call.window is not None:
        mask &= (ds.ts >= call.window[0]) & (ds.ts <= call.window[1])
    if call.scene_codes is not None:
        mask &= np.isin(ds.scene_code, call.scene_codes)
    return mask


def reference_scores(ds: Dataset, call: Call, rows: np.ndarray) -> np.ndarray:
    """Cosine similarity in float64 between the query vector and dataset rows."""
    q = np.asarray(call.vector, dtype=np.float64)
    dots = ds.vecs[rows].astype(np.float64) @ q
    return dots / (ds.vec_norm[rows] * np.linalg.norm(q))


def check_call(ds: Dataset, call: Call, returned: list[int | None]) -> dict[str, Any]:
    """Compare one call's returned rows with the brute-force top-k."""
    mask = reference_mask(ds, call)
    rows = np.flatnonzero(mask)
    scores = reference_scores(ds, call, rows)
    top = np.lexsort((rows, -scores))[: call.limit]
    ref_rows, ref_scores = rows[top].tolist(), scores[top]
    mapped = [r for r in returned if r is not None and 0 <= r < ds.n]
    violations = sum(1 for r in mapped if not mask[r])
    identical = returned == ref_rows
    tie_ok = identical
    if not identical and len(returned) == len(ref_rows) == len(set(mapped)) and not violations:
        got_scores = reference_scores(ds, call, np.asarray(mapped, dtype=np.int64))
        tie_ok = bool(np.all(np.abs(got_scores - ref_scores) < TIE_EPS))
    denom = min(call.limit, len(rows))
    return {
        "match_count": len(rows),
        "identical": identical,
        "tie_ok": tie_ok,
        "set_equal": set(returned) == set(ref_rows),
        "recall": len(set(mapped) & set(ref_rows)) / denom if denom else 1.0,
        "violations": violations,
        "unmapped": len(returned) - len(mapped),
    }


def check_scenario(ds: Dataset, queries: list[list[Call]], samples: list[Sample]) -> dict[str, Any]:
    """Correctness and match statistics over the first MAX_CHECKED timed queries.

    A query counts as identical / set-equal only when every one of its calls
    is, and is empty when no call has any matching record. Recall statistics
    are taken over individual calls (so the worst call of a pair is not
    averaged away); ``mean_non_empty`` covers calls with at least one match.
    """
    per_query: list[list[dict[str, Any]]] = [
        [check_call(ds, call, hits) for call, hits in zip(calls, sample.hits, strict=True)]
        for calls, sample in zip(queries[:MAX_CHECKED], samples[:MAX_CHECKED], strict=False)
    ]
    if not per_query:
        return {"n_checked": 0}
    matches = np.array([sum(c["match_count"] for c in q) for q in per_query])
    recalls = np.array([c["recall"] for q in per_query for c in q])
    call_matches = np.array([c["match_count"] for q in per_query for c in q])
    flags = {
        key: np.array([all(c[key] for c in q) for q in per_query])
        for key in ("identical", "tie_ok", "set_equal")
    }
    return {
        "n_checked": len(per_query),
        "match_count": {
            "mean": float(matches.mean()),
            "min": int(matches.min()),
            "max": int(matches.max()),
        },
        "empty_query_fraction": float((matches == 0).mean()),
        "exact": {
            "identical_fraction": float(flags["identical"].mean()),
            "tie_tolerant_identical_fraction": float(flags["tie_ok"].mean()),
            "set_equal_fraction": float(flags["set_equal"].mean()),
            "tie_eps": TIE_EPS,
            "first_mismatches": np.flatnonzero(~flags["identical"])[:5].tolist(),
        },
        "recall": {
            "mean": float(recalls.mean()),
            "min": float(recalls.min()),
            "calls": int(recalls.shape[0]),
            "mean_non_empty": (
                float(recalls[call_matches > 0].mean()) if (call_matches > 0).any() else None
            ),
            "filter_violations": int(sum(c["violations"] for q in per_query for c in q)),
            "unmapped_hits": int(sum(c["unmapped"] for q in per_query for c in q)),
        },
    }


# ── Loading ────────────────────────────────────────────────────────────────


def time_wait_sockets() -> int | None:
    """TCP sockets in TIME_WAIT on this host (netstat); None when not obtainable."""
    raw = _run_tool(["netstat", "-an", "-p", "tcp"])
    return None if raw is None else sum(1 for line in raw.splitlines() if "TIME_WAIT" in line)


def drain_time_wait() -> float:
    """Sleep while too many client sockets sit in TIME_WAIT; returns the seconds slept."""
    t0 = time.perf_counter()
    while (time_wait_sockets() or 0) > TIME_WAIT_HIGH:
        if time.perf_counter() - t0 > TIME_WAIT_MAX_PAUSE_S:
            break
        time.sleep(TIME_WAIT_POLL_S)
    return time.perf_counter() - t0


def insert_dataset(
    client: Any, ds: Dataset, chunk: int, budget_s: float, throttle: Callable[[], float] | None
) -> dict[str, Any]:
    """Insert through the public ``insert_batch`` in chunks, enforcing the load budget.

    ``insert_s`` sums the ``insert_batch`` calls only; ``load_wall_s`` also
    includes building the WorldState objects and ``throttle_s`` (pauses
    between chunks, see TIME_WAIT_HIGH). The budget applies to elapsed time
    minus those pauses and can interrupt a single slow ``insert_batch`` call.
    """
    inserted, insert_s, throttle_s = 0, 0.0, 0.0
    warnings_before = LIBRARY_WARNINGS.count
    watch = SuspendWatch()
    start = time.perf_counter()
    dnf_reason = None
    try:
        for lo in range(0, ds.n, chunk):
            states = build_states(ds, lo, min(lo + chunk, ds.n))
            remaining = budget_s - (watch.elapsed_s() - throttle_s)
            if remaining <= 0:
                raise TimeLimitExceededError
            with time_limit(remaining):
                t0 = time.perf_counter()
                client.insert_batch(states)
                insert_s += time.perf_counter() - t0
            inserted += len(states)
            if (lo // chunk) % 20 == 0:
                print(f"  inserted {inserted}/{ds.n} in {insert_s:.1f} s", file=sys.stderr)
            if throttle is not None:
                throttle_s += throttle()
    except TimeLimitExceededError:
        dnf_reason = f"load budget {budget_s:g} s exceeded"
    except Exception as exc:  # noqa: BLE001 - a failing insert is a finding, recorded as DNF
        dnf_reason = _failure_reason("insert_batch", exc)
    wall = time.perf_counter() - start
    warnings = LIBRARY_WARNINGS.count - warnings_before
    suspended = watch.suspended_s()
    out: dict[str, Any] = {
        "insert_chunk": chunk,
        "records_inserted": inserted,
        "insert_s": insert_s,
        "load_wall_s": wall,
        "throttle_s": throttle_s,
        "insert_rate": inserted / insert_s if insert_s > 0 else None,
        "library_warnings": warnings,
        "host_suspended_s": suspended,
        # Retries (with backoff) or a host suspend inside the load make insert_s meaningless.
        "timing_valid": dnf_reason is None and warnings == 0 and suspended == 0,
        "dnf": dnf_reason is not None,
        "dnf_reason": dnf_reason,
    }
    if dnf_reason is not None:
        # Linear extrapolation: a lower bound when insert cost grows with N.
        active_s = wall - throttle_s
        out["extrapolated_full_load_s"] = active_s * ds.n / inserted if inserted else None
        out["extrapolation"] = "linear in records inserted (lower bound if superlinear)"
    return out


def load_local(ds: Dataset, args: argparse.Namespace) -> tuple[LocalLociClient, dict[str, Any]]:
    gc.collect()
    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    client = LocalLociClient(
        vector_size=ds.vecs.shape[1],
        decay_lambda=DECAY_LAMBDA,
        epoch_size_ms=EPOCH_SIZE_MS,
        collection_prefix=f"{BENCH_PREFIX}{ds.name}_{ds.n}_",
    )
    load = insert_dataset(client, ds, INSERT_CHUNK["local"], args.load_budget_s, None)
    gc.collect()
    rss_after = proc.memory_info().rss
    load["build_time_s"] = load["insert_s"]
    load["rss_before_bytes"] = rss_before
    load["rss_after_bytes"] = rss_after
    load["rss_per_record_bytes"] = (
        (rss_after - rss_before) / load["records_inserted"] if load["records_inserted"] else None
    )
    load["rss_note"] = (
        "RSS estimate: process RSS delta with the dataset arrays pre-allocated; biased when an "
        "earlier cell ran in the same process (see cells_before_in_process)"
    )
    return client, load


# ── Qdrant ─────────────────────────────────────────────────────────────────


def cell_prefix(dataset: str, n: int, dim: int) -> str:
    return f"{BENCH_PREFIX}{dataset}_{n}_{dim}_"


def cell_collections(prefix: str) -> tuple[str, str]:
    return f"{prefix}loci_data", f"{prefix}loci_summary"


def manifest_path(args: argparse.Namespace, prefix: str) -> Path:
    return Path(args.manifest_dir) / f"{prefix.rstrip('_')}.json"


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def drop_bench_collections(qc: QdrantClient, prefix: str) -> None:
    """Delete only this cell's own two collections; never anything outside bench_*."""
    for name in cell_collections(prefix):
        if not name.startswith(BENCH_PREFIX):
            raise RuntimeError(f"refusing to delete non-benchmark collection {name!r}")
        if qc.collection_exists(name):
            qc.delete_collection(name)


def reusable_manifest(
    qc: QdrantClient, args: argparse.Namespace, prefix: str, key: dict[str, Any]
) -> tuple[dict[str, Any] | None, str]:
    """Return the manifest when the stored collection matches this cell, else a reason."""
    data_name = cell_collections(prefix)[0]
    if not qc.collection_exists(data_name):
        return None, "collection missing"
    count = qc.count(data_name, exact=True).count
    if count != key["n"]:
        return None, f"collection holds {count} points, expected {key['n']}"
    try:
        manifest = read_json(manifest_path(args, prefix))
    except json.JSONDecodeError:
        return None, "manifest unreadable"
    if manifest is None:
        return None, "manifest missing"
    if manifest.get("key") != key:
        return None, "manifest does not match this dataset"
    return manifest, "reused"


def _dump(model: Any) -> Any:
    return model.model_dump(mode="json") if hasattr(model, "model_dump") else str(model)


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def _poll_collection(qc: QdrantClient, name: str) -> Any:
    """``get_collection`` with bounded retries (a host wake or a busy VM drops requests)."""
    for attempt in range(INDEX_POLL_RETRIES + 1):
        try:
            return qc.get_collection(name)
        except Exception:  # noqa: BLE001 - transient transport errors are retried
            if attempt == INDEX_POLL_RETRIES:
                raise
            time.sleep(2.0)
    raise AssertionError("unreachable")


def wait_until_indexed(
    qc: QdrantClient, name: str, dim: int, max_wait_s: float, expect_indexed: int | None = None
) -> dict[str, Any]:
    """Poll until the collection is quiet: green, optimizer ok, empty update queue, and
    the indexed-vector count unchanged for a settle period.

    Qdrant applies ``indexing_threshold`` (KB of vector data) per segment, so
    a collection well above the threshold in total can legitimately have no
    HNSW at all. The per-segment size is estimated as total / segments_count.
    When that estimate says HNSW is expected but the collection is not fully
    indexed (and the count differs from ``expect_indexed``, the count recorded
    at load time), the settle period is INDEX_STALL_S instead of
    INDEX_SETTLE_S. The quiet state has to hold for the whole period: a
    non-green poll restarts it.

    ``index_wait_s`` is the time until the collection became quiet (what the
    build cost); the settle dwell after that is reported separately. Nothing
    is hidden: ``hnsw_built`` / ``indexed_fraction`` say whether queries hit
    an HNSW graph or a full scan.
    """
    watch = SuspendWatch()
    last_indexed, last_change = -1, 0.0
    healthy_since: float | None = None
    while True:
        info = _poll_collection(qc, name)
        now = watch.elapsed_s()
        points = info.points_count or 0
        indexed = info.indexed_vectors_count or 0
        segments = info.segments_count or 1
        threshold_kb = info.config.optimizer_config.indexing_threshold
        segment_kb = points * dim * 4 / 1024 / segments
        below = threshold_kb is not None and (threshold_kb == 0 or segment_kb <= threshold_kb)
        queue = getattr(getattr(info, "update_queue", None), "length", None)
        healthy = (
            _enum_value(info.status) == "green"
            and _enum_value(info.optimizer_status) == "ok"
            and not queue
        )
        if indexed != last_indexed:
            last_indexed, last_change = indexed, now
        if not healthy:
            healthy_since = None
        elif healthy_since is None:
            healthy_since = now
        quiet_from = now if healthy_since is None else max(last_change, healthy_since)
        as_expected = below or indexed >= points or indexed == expect_indexed
        settled = healthy and now - quiet_from >= (INDEX_SETTLE_S if as_expected else INDEX_STALL_S)
        if settled or now > max_wait_s:
            return {
                "ready": settled,
                "index_wait_ended_by": "settled" if settled else "timeout",
                "index_wait_s": quiet_from,
                "index_dwell_s": now - quiet_from,
                "hnsw_built": indexed > 0,
                "hnsw_expected": not below,
                "indexed_fraction": indexed / points if points else None,
                "fully_indexed": indexed >= points,
                "points_count": points,
                "indexed_vectors_count": indexed,
                "segments_count": info.segments_count,
                "below_indexing_threshold": bool(below),
                "indexing_threshold_kb": threshold_kb,
                "vectors_kb_per_segment_estimate": segment_kb,
                "threshold_basis": "per segment; segment size estimated as total / segments_count",
                "update_queue_length": queue,
                "status": _enum_value(info.status),
                "optimizer_status": str(_enum_value(info.optimizer_status)),
                "host_suspended_s": watch.suspended_s(),
            }
        time.sleep(INDEX_POLL_S)


def verify_links(qc: QdrantClient, name: str, ds: Dataset) -> dict[str, Any]:
    """Check the causal chains stored by ``insert_batch``.

    The library patches links best effort and swallows failures, so a load can
    silently store incomplete chains. Every scene is one chain: exactly one
    point per scene has no ``prev_state_id`` and exactly one has no
    ``next_state_id``.
    """
    chains = int(np.unique(ds.scene_code).shape[0])
    missing = {}
    for key in ("prev_state_id", "next_state_id"):
        empty = qmodels.Filter(
            must=[qmodels.IsEmptyCondition(is_empty=qmodels.PayloadField(key=key))]
        )
        missing[key] = qc.count(name, count_filter=empty, exact=True).count
    return {
        "chains_expected": chains,
        "points_without_prev": missing["prev_state_id"],
        "points_without_next": missing["next_state_id"],
        "links_complete": all(count == chains for count in missing.values()),
    }


def _run_tool(argv: list[str]) -> str | None:
    """Run an external tool by absolute path; None when unavailable or failing."""
    exe = shutil.which(argv[0])
    if exe is None:
        return None
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, absolute executable
            [exe, *argv[1:]], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def container_stats(collection: str | None = None) -> dict[str, Any] | None:
    """Docker memory (and collection disk) for the benchmark Qdrant container, if obtainable."""
    raw = _run_tool(["docker", "stats", "--no-stream", "--format", "{{json .}}", QDRANT_CONTAINER])
    if not raw:
        return None
    try:
        stats = json.loads(raw.splitlines()[0])
    except json.JSONDecodeError:
        return None
    out: dict[str, Any] = {"mem_usage": stats.get("MemUsage"), "mem_perc": stats.get("MemPerc")}
    if collection is not None:
        storage = f"/qdrant/storage/collections/{collection}"
        du = (_run_tool(["docker", "exec", QDRANT_CONTAINER, "du", "-sk", storage]) or "").split()
        out["collection_disk_kb"] = int(du[0]) if du and du[0].isdigit() else None
    return out


def describe_collection(qc: QdrantClient, name: str) -> dict[str, Any]:
    """Current collection state and config; an error string when Qdrant cannot be asked."""
    try:
        info = _poll_collection(qc, name)
    except Exception as exc:  # noqa: BLE001 - descriptive only, must not lose the cell
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}
    config = info.config
    return {
        "points_count": info.points_count,
        "indexed_vectors_count": info.indexed_vectors_count,
        "segments_count": info.segments_count,
        "status": _enum_value(info.status),
        "hnsw_config": _dump(config.hnsw_config),
        "optimizer_config": _dump(config.optimizer_config),
        "full_scan_threshold": getattr(config.hnsw_config, "full_scan_threshold", None),
        "vectors": _dump(config.params.vectors),
        "payload_schema": {k: _dump(v) for k, v in (info.payload_schema or {}).items()},
        "container": container_stats(name),
    }


def qdrant_server_version(qc: QdrantClient) -> str | None:
    info = getattr(qc, "info", None)
    return getattr(info(), "version", None) if callable(info) else None


def make_qdrant_client(args: argparse.Namespace, prefix: str, dim: int) -> LociClient:
    return LociClient(
        qdrant_url=args.qdrant_url,
        vector_size=dim,
        decay_lambda=DECAY_LAMBDA,
        epoch_size_ms=EPOCH_SIZE_MS,
        collection_prefix=prefix,
    )


def finish_qdrant_load(
    qc: QdrantClient, ds: Dataset, args: argparse.Namespace, manifest: dict[str, Any]
) -> dict[str, Any]:
    """Verify links, wait for indexing and mark the manifest ready (or timed out)."""
    load: dict[str, Any] = manifest["load"]
    data_name = manifest["collection"]
    load.update(verify_links(qc, data_name, ds))
    index = wait_until_indexed(qc, data_name, ds.vecs.shape[1], args.load_budget_s)
    load["index"] = index
    load["index_wait_s"] = index["index_wait_s"]
    load["build_time_s"] = load["insert_s"] + index["index_wait_s"]
    load["post_load_settle_s"] = POST_LOAD_SETTLE_S
    time.sleep(POST_LOAD_SETTLE_S)
    load["container_after"] = container_stats(data_name)
    manifest["index_state"] = "ready" if index["ready"] else "timeout"
    write_json_atomic(manifest_path(args, cell_prefix(ds.name, ds.n, ds.vecs.shape[1])), manifest)
    return load


def load_qdrant(
    qc: QdrantClient, ds: Dataset, args: argparse.Namespace, key: dict[str, Any]
) -> dict[str, Any]:
    """Build (or reuse) this cell's collection, wait for indexing, write the manifest.

    The manifest is written right after a complete insert with
    ``index_state: "pending"`` and updated once the index wait is over, so an
    interruption during the wait does not throw the inserted data away: the
    next run resumes the wait instead of rebuilding.
    """
    dim = ds.vecs.shape[1]
    prefix = cell_prefix(ds.name, ds.n, dim)
    data_name = cell_collections(prefix)[0]
    manifest, reason = reusable_manifest(qc, args, prefix, key)
    if manifest is not None and not args.recreate:
        if manifest.get("index_state") != "ready":
            finish_qdrant_load(qc, ds, args, manifest)
        return {**manifest["load"], "reused": True, "loaded_by": manifest.get("loaded_by")}
    drop_bench_collections(qc, prefix)
    manifest_path(args, prefix).unlink(missing_ok=True)
    mem_before = container_stats()
    client = make_qdrant_client(args, prefix, dim)
    load = insert_dataset(client, ds, INSERT_CHUNK["qdrant"], args.load_budget_s, drain_time_wait)
    load["reused"] = False
    load["rebuild_reason"] = "--recreate" if manifest is not None else reason
    load["container_before"] = mem_before
    if not load["dnf"]:
        stored = qc.count(data_name, exact=True).count
        if stored != ds.n:
            load["dnf"], load["timing_valid"] = True, False
            load["dnf_reason"] = f"collection holds {stored} points after the load, expected {ds.n}"
    if load["dnf"]:
        drop_bench_collections(qc, prefix)  # do not leave a partial collection in the 8 GB VM
        load["partial_collection_dropped"] = True
        return load
    who = provenance()
    manifest = {
        "key": key,
        "collection": data_name,
        "dataset_info": ds.info,
        "index_state": "pending",
        "load": load,
        "loaded_by": {
            "loci_commit": who["loci_commit"],
            "loci_dirty": who["loci_dirty"],
            "date": run_date(args),
        },
        "provenance": who,
        "qdrant_version": qdrant_server_version(qc),
        "date": run_date(args),
    }
    write_json_atomic(manifest_path(args, prefix), manifest)
    return finish_qdrant_load(qc, ds, args, manifest)


# ── Machine / provenance ───────────────────────────────────────────────────


def loci_checkout() -> dict[str, Any]:
    """Git commit and dirty flag of the checkout the imported loci package lives in.

    The commit is reported only when ``loci`` is imported from the top level
    of a git work tree that tracks it (not, say, a copy installed into a venv
    that happens to sit inside a repository). Dirty covers tracked and
    untracked files under ``loci/`` and ``loci-core/``.
    """
    root = Path(loci.__file__).resolve().parent.parent
    git = ["git", "-C", str(root)]
    top = _run_tool([*git, "rev-parse", "--show-toplevel"])
    tracked = _run_tool([*git, "ls-files", "--error-unmatch", "loci/__init__.py"])
    if top is None or Path(top).resolve() != root or tracked is None:
        return {
            "root": str(root),
            "commit": None,
            "dirty": None,
            "note": "loci is not imported from the top level of a git checkout that tracks it",
        }
    changes = _run_tool([*git, "status", "--porcelain", "--", "loci", "loci-core"])
    return {
        "root": str(root),
        "commit": _run_tool([*git, "rev-parse", "HEAD"]),
        "dirty": bool(changes) if changes is not None else None,
        "dirty_scope": "tracked and untracked files under loci/ and loci-core/",
    }


def _dist_version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def loci_core_info() -> dict[str, Any]:
    """Where the optional Rust extension comes from (it is installed separately from loci)."""
    try:
        module = importlib.import_module("loci_core")
    except ImportError:
        return {"importable": False}
    file = getattr(module, "__file__", None)
    out: dict[str, Any] = {
        "importable": True,
        "file": file,
        "dist_version": _dist_version("loci_core"),
        "note": "built extension; its source commit is not known to the benchmark",
    }
    binaries = sorted(Path(file).parent.glob("*.so")) if file else []
    if binaries:
        stat = binaries[0].stat()
        out["binary"] = binaries[0].name
        out["binary_sha256"] = hashlib.sha256(binaries[0].read_bytes()).hexdigest()
        out["binary_mtime"] = datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(
            timespec="seconds"
        )
    return out


@functools.cache
def provenance() -> dict[str, Any]:
    """Which library code this process measures; stored in every cell, scenario and manifest."""
    checkout = loci_checkout()
    return {
        "loci_commit": checkout["commit"],
        "loci_dirty": checkout["dirty"],
        "loci_checkout": checkout,
        "loci_file": loci.__file__,
        "loci_version": getattr(loci, "__version__", None),
        "loci_core": loci_core_info(),
    }


def keep_awake() -> dict[str, Any]:
    """Hold a caffeinate assertion for this process and report the lid state (macOS).

    A closed lid without an external display makes the host cycle through
    maintenance sleep whatever idle-sleep assertions exist, which stretches a
    run over hours and drops Qdrant connections on every wake.
    """
    exe = shutil.which("caffeinate")
    if exe is not None:
        subprocess.Popen(  # noqa: S603 - fixed argv, absolute executable
            [exe, "-ims", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    lid = _run_tool(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "1"])
    closed = '"AppleClamshellState" = Yes' in lid if lid else None
    if closed:
        print(
            "WARNING: the lid is closed. The host may sleep during the run; affected loads and "
            "scenarios are flagged (host_suspended_s) and their timings are not valid. Open the "
            "lid or attach a display before a long run.",
            file=sys.stderr,
        )
    return {"caffeinate_started": exe is not None, "lid_closed": closed}


def machine_block(qdrant_version: str | None, power: dict[str, Any]) -> dict[str, Any]:
    cpu = _run_tool(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or None
    who = provenance()
    return {
        "note": "refreshed by every invocation; each cell carries its own provenance block",
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
        "os": platform.platform(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "qdrant_client": getattr(qdrant_client, "__version__", None)
        or _dist_version("qdrant-client"),
        "qdrant_server": qdrant_version,
        "loci_version": who["loci_version"],
        "loci_core_importable": who["loci_core"]["importable"],
        "loci_core": who["loci_core"],
        "loci_file": who["loci_file"],
        "loci_checkout": who["loci_checkout"],
        "power": power,
    }


def run_date(args: argparse.Namespace) -> str:
    return args.date or datetime.now(UTC).isoformat(timespec="seconds")


# ── Cell orchestration ─────────────────────────────────────────────────────


def profile_scenario(
    client: Any, queries: list[list[Call]], args: argparse.Namespace, path: Path
) -> str:
    """cProfile a handful of queries; write top-25 cumulative and tottime tables."""
    profiler = cProfile.Profile()
    done = 0
    note = ""
    profiler.enable()
    try:
        for calls in queries[:PROFILE_QUERIES]:
            run_query(client, calls, args.query_timeout_s)
            done += 1
    except TimeLimitExceededError:
        note = f" (aborted: single query > {args.query_timeout_s:g} s)"
    except Exception as exc:  # noqa: BLE001 - a failing query must not lose the cell
        note = f" (aborted: {_failure_reason('query', exc)})"
    finally:
        profiler.disable()
    buf = io.StringIO()
    buf.write(f"# cProfile of {done} queries{note}; loci {provenance()['loci_commit']}\n")
    for sort_key in ("cumulative", "tottime"):
        buf.write(f"\n## top 25 by {sort_key}\n")
        pstats.Stats(profiler, stream=buf).sort_stats(sort_key).print_stats(25)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buf.getvalue())
    return str(path)


def run_scenarios(
    client: Any,
    ds: Dataset,
    args: argparse.Namespace,
    cell: dict[str, Any],
    save: Callable[[dict[str, Any]], None],
) -> None:
    """Time and check each requested scenario; the cell is checkpointed after every one."""
    who = provenance()
    for name in args.scenarios:
        queries = generate_queries(ds, name, args.warmup + args.queries, args.seed)
        warm, timed = queries[: args.warmup], queries[args.warmup :]
        print(f"  scenario {name} ...", file=sys.stderr)
        result, samples = time_scenario(client, warm, timed, args)
        check = check_scenario(ds, timed, samples)
        result["match_count"] = check.pop("match_count", None)
        result["empty_query_fraction"] = check.pop("empty_query_fraction", None)
        result["correctness"] = check
        result["description"] = SCENARIOS[name]
        result["limit"] = timed[0][0].limit if timed else None
        result["query_vectors"] = "seeded random unit vectors"
        result["loci_commit"] = who["loci_commit"]
        result["loci_dirty"] = who["loci_dirty"]
        result["date"] = run_date(args)
        if args.profile == name:
            stem = f"{cell['label']}_{cell['backend']}_{cell['dataset']}_{cell['n']}_{name}"
            path = Path(args.out).parent / "profiles" / f"{stem}.txt"
            result["profile_file"] = profile_scenario(client, timed, args, path)
        cell["scenarios"][name] = result
        save(cell)


def qdrant_cell_client(
    qc: QdrantClient, ds: Dataset, args: argparse.Namespace, cell: dict[str, Any]
) -> LociClient:
    """Load or reuse the cell's collection and record whether it is fit for timing.

    A reused collection is re-checked before any timing (the container may
    have restarted, or the library may have started a background index build
    when the client connected); scenarios are skipped unless it is quiet.
    """
    dim = ds.vecs.shape[1]
    prefix = cell_prefix(ds.name, ds.n, dim)
    data_name = cell_collections(prefix)[0]
    cell["collection_prefix"] = prefix
    if args.phase == "query":
        manifest, reason = reusable_manifest(qc, args, prefix, cell["dataset_key"])
        if manifest is None or manifest.get("index_state") != "ready":
            state = reason if manifest is None else f"index state {manifest.get('index_state')!r}"
            raise RuntimeError(f"--phase query needs a loaded collection: {state}")
        cell["load"] = {**manifest["load"], "reused": True, "loaded_by": manifest.get("loaded_by")}
    else:
        cell["load"] = load_qdrant(qc, ds, args, cell["dataset_key"])
    load = cell["load"]
    client = make_qdrant_client(args, prefix, dim)
    if load["dnf"]:
        return client
    state = load["index"]
    if load["reused"]:
        at_load = state["indexed_vectors_count"]
        state = wait_until_indexed(qc, data_name, dim, args.load_budget_s, at_load)
        state["index_changed_since_load"] = state["indexed_vectors_count"] != at_load
    cell["index_state_at_query"] = state
    cell["collection"] = describe_collection(qc, data_name)
    if not state["ready"]:
        cell["scenarios_skipped"] = (
            f"collection not quiet after {args.load_budget_s:g} s "
            f"(status {state['status']}, optimizer {state['optimizer_status']})"
        )
    return client


def new_cell(n: int, args: argparse.Namespace, cells_before: int) -> dict[str, Any]:
    who = provenance()
    return {
        "backend": args.backend,
        "dataset": args.dataset,
        "n": n,
        "dim": args.dim,
        "label": args.label,
        "date": run_date(args),
        "phase": args.phase if args.backend == "qdrant" else "all",
        "decay_lambda": DECAY_LAMBDA,
        "decay_note": "decay disabled so results are an exact top-k comparable with brute force",
        "epoch_size_ms": EPOCH_SIZE_MS,
        "insert_chunk": INSERT_CHUNK[args.backend],
        "queries": args.queries,
        "warmup": args.warmup,
        "scenario_budget_s": args.scenario_budget_s,
        "query_timeout_s": args.query_timeout_s,
        "load_budget_s": args.load_budget_s,
        "seed": args.seed,
        "dataset_key": dataset_key(args.dataset, n, args.dim, args.seed),
        "loci_commit": who["loci_commit"],
        "loci_dirty": who["loci_dirty"],
        "provenance": who,
        "cells_before_in_process": cells_before,
        "error": None,
        "scenarios_skipped": None,
        "scenarios": {},
    }


def fill_cell(
    cell: dict[str, Any],
    args: argparse.Namespace,
    qc: QdrantClient | None,
    save: Callable[[dict[str, Any]], None],
) -> None:
    ds = generate_dataset(args.dataset, cell["n"], args.dim, args.seed)
    cell["dataset_info"] = ds.info
    client: Any
    if qc is None:
        client, cell["load"] = load_local(ds, args)
    else:
        client = qdrant_cell_client(qc, ds, args, cell)
    save(cell)
    if cell["load"]["dnf"]:
        cell["scenarios_skipped"] = "load did not finish"
    elif cell["scenarios_skipped"] is None and args.backend == "qdrant" and args.phase == "load":
        cell["scenarios_skipped"] = "--phase load"
    if cell["scenarios_skipped"] is None:
        run_scenarios(client, ds, args, cell, save)


def run_cell(
    n: int,
    args: argparse.Namespace,
    qc: QdrantClient | None,
    save: Callable[[dict[str, Any]], None],
    cells_before: int,
) -> dict[str, Any]:
    """Load (or reuse) one (backend, dataset, n, dim) cell and time its scenarios.

    An exception is recorded in ``cell["error"]``; whatever was measured
    before it (load, finished scenarios) is kept and saved.
    """
    print(f"cell {args.backend}/{args.dataset}/n={n}/dim={args.dim}", file=sys.stderr)
    cell = new_cell(n, args, cells_before)
    try:
        fill_cell(cell, args, qc, save)
    except Exception as exc:  # noqa: BLE001 - keep partial results, report the failure
        cell["error"] = f"{type(exc).__name__}: {exc}"[:500]
    if "load" in cell:  # a cell that never loaded must not replace an earlier good one
        save(cell)
    return cell


# ── Output ─────────────────────────────────────────────────────────────────


def _fmt(value: float | None, spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


def _disturbed(block: dict[str, Any]) -> str:
    """Flag measurements taken across a host suspend or with library retry warnings."""
    notes = []
    if block.get("host_suspended_s"):
        notes.append(f"host suspended {block['host_suspended_s']} s")
    if block.get("library_warnings"):
        notes.append(f"{block['library_warnings']} library warnings")
    return f" [DISTURBED: {', '.join(notes)}]" if notes else ""


def _load_line(load: dict[str, Any]) -> str:
    flags = ""
    if load.get("reused"):
        by = load.get("loaded_by") or {}
        flags += f", reused (loaded by loci {str(by.get('loci_commit'))[:8]} on {by.get('date')})"
    if load.get("dnf"):
        flags += f", LOAD DNF ({load.get('dnf_reason')})"
    elif not load.get("timing_valid", True):
        flags += ", LOAD TIMING NOT VALID"
    if load.get("links_complete") is False:
        flags += ", CAUSAL LINKS INCOMPLETE"
    return (
        f"load: {load.get('records_inserted')} records, insert {_fmt(load.get('insert_s'))} s "
        f"({_fmt(load.get('insert_rate'), '.0f')} rec/s), build {_fmt(load.get('build_time_s'))} s"
        f"{flags}{_disturbed(load)}"
    )


def _index_line(state: dict[str, Any]) -> str:
    kind = "HNSW" if state.get("hnsw_built") else "FULL SCAN (no HNSW built)"
    flags = "" if state.get("ready") else ", NOT QUIET"
    if state.get("hnsw_expected") and not state.get("fully_indexed"):
        flags += ", HNSW expected by the size estimate but not fully built"
    if state.get("index_changed_since_load"):
        flags += ", INDEXED COUNT CHANGED SINCE LOAD"
    return (
        f"qdrant index: {kind}, indexed {state.get('indexed_vectors_count')}/"
        f"{state.get('points_count')} ({_fmt(state.get('indexed_fraction'), '.3f')}), "
        f"{state.get('segments_count')} segments, status {state.get('status')}{flags}"
    )


def print_cell(cell: dict[str, Any]) -> None:
    """Compact markdown table for one cell."""
    print(
        f"\n### {cell['backend']} / {cell['dataset']} / n={cell['n']} / dim={cell['dim']} "
        f"/ {cell['label']}"
    )
    if cell.get("error"):
        print(f"ERROR: {cell['error']}")
    if "load" in cell:
        print(_load_line(cell["load"]))
    if cell.get("index_state_at_query"):
        print(_index_line(cell["index_state_at_query"]))
    if cell.get("scenarios_skipped"):
        print(f"scenarios skipped: {cell['scenarios_skipped']}")
    if not cell["scenarios"]:
        return
    print("| scenario | n_timed | p50 ms | p95 ms | p99 ms | max ms | matches | results ", end="")
    print("| exact | recall |")
    print("|" + "---|" * 10)
    for name, s in cell["scenarios"].items():
        lat = s["latency_ms"] or {}
        correctness = s["correctness"]
        exact = correctness.get("exact", {}).get("identical_fraction")
        recall = correctness.get("recall", {}).get("mean")
        matches = (s["match_count"] or {}).get("mean")
        flag = (f" DNF({s['dnf_reason']})" if s["dnf"] else "") + _disturbed(s)
        print(
            f"| {name}{flag} | {s['n_timed']} | {_fmt(lat.get('p50'))} | {_fmt(lat.get('p95'))} "
            f"| {_fmt(lat.get('p99'))} | {_fmt(lat.get('max'))} | {_fmt(matches, '.1f')} "
            f"| {_fmt(s['result_count_mean'], '.1f')} | {_fmt(exact, '.3f')} "
            f"| {_fmt(recall, '.3f')} |"
        )


def _cell_key(cell: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(cell[k] for k in ("backend", "dataset", "n", "dim", "label"))


def _read_results(path: Path) -> list[dict[str, Any]]:
    """Existing cells; an unreadable or foreign file is set aside, never overwritten blindly."""
    try:
        cells = (read_json(path) or {}).get("cells", [])
        for cell in cells:
            _cell_key(cell)
    except (json.JSONDecodeError, AttributeError, KeyError, TypeError) as exc:
        aside = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
        os.replace(path, aside)
        print(f"WARNING: {path} unreadable ({exc!r}); moved to {aside}", file=sys.stderr)
        return []
    return cells


def _with_carried_scenarios(
    cell: dict[str, Any], previous: dict[str, Any] | None
) -> dict[str, Any]:
    """Keep scenarios of the replaced cell that this run did not time (same dataset only)."""
    if previous is None or previous.get("dataset_key") != cell["dataset_key"]:
        return cell
    carried = {
        name: {**result, "carried_over": True}
        for name, result in (previous.get("scenarios") or {}).items()
        if name not in cell["scenarios"]
    }
    scenarios = {**carried, **cell["scenarios"]}
    ordered = {name: scenarios[name] for name in SCENARIOS if name in scenarios}
    return {**cell, "scenarios": ordered}


def merge_into_file(path: Path, machine: dict[str, Any], cell: dict[str, Any]) -> None:
    """Read-modify-write under a lock: replace the cell with the same key, keep the others."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        existing = _read_results(path)
        previous = next((c for c in existing if _cell_key(c) == _cell_key(cell)), None)
        kept = [c for c in existing if c is not previous]
        merged = sorted(
            [*kept, _with_carried_scenarios(cell, previous)],
            key=lambda c: (c["label"], c["backend"], c["dataset"], c["dim"], c["n"]),
        )
        write_json_atomic(
            path,
            {
                "schema_version": SCHEMA_VERSION,
                "generator_version": GENERATOR_VERSION,
                "benchmark": "bench_spatial_scale",
                "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "machine": machine,
                "cells": merged,
            },
        )
    finally:
        os.close(lock_fd)


# ── CLI ────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backend", choices=["local", "qdrant"], required=True)
    p.add_argument("--dataset", choices=["uniform", "patrol"], required=True)
    p.add_argument("--sizes", default="1000,10000,100000,1000000")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--scenarios", default=",".join(SCENARIOS))
    p.add_argument("--phase", choices=["load", "query", "all"], default="all")
    p.add_argument("--scenario-budget-s", type=float, default=180.0)
    p.add_argument("--query-timeout-s", type=float, default=600.0)
    p.add_argument("--load-budget-s", type=float, default=3600.0)
    p.add_argument("--label", default="baseline")
    p.add_argument("--out", default=None)
    p.add_argument("--qdrant-url", default="http://localhost:6333")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile", choices=list(SCENARIOS), default=None)
    p.add_argument("--recreate", action="store_true")
    p.add_argument("--date", default=None, help="run date to record (default: now, UTC)")
    p.add_argument(
        "--manifest-dir",
        default=str(RESULTS_DIR / "manifests"),
        help="where Qdrant collection manifests live",
    )
    args = p.parse_args(argv)
    args.sizes = [int(s) for s in args.sizes.split(",") if s]
    args.scenarios = [s for s in args.scenarios.split(",") if s]
    unknown = [s for s in args.scenarios if s not in SCENARIOS]
    if unknown:
        p.error(f"unknown scenarios: {unknown}")
    if args.out is None:
        args.out = str(RESULTS_DIR / f"spatial_scale_{args.label}.json")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.getLogger("loci").addHandler(LIBRARY_WARNINGS)
    power = keep_awake()
    qc = QdrantClient(url=args.qdrant_url, timeout=60) if args.backend == "qdrant" else None
    machine = machine_block(qdrant_server_version(qc) if qc is not None else None, power)
    save = functools.partial(merge_into_file, Path(args.out), machine)
    failed = False
    for done, n in enumerate(args.sizes):
        cell = run_cell(n, args, qc, save, done)
        print_cell(cell)
        failed = failed or bool(cell["error"])
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
