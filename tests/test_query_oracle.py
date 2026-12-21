"""Correctness oracle for ``query`` / ``query_scored`` on every backend.

Each test runs the same query through a real client (the in-process
``LocalLociClient`` and the sync and async Qdrant clients on qdrant-client's
embedded ``:memory:`` engine, which scores exactly) and through an
independent brute-force reference written in this module, then compares the
two.  The reference is computed from what is actually stored, read back
through a path that does not involve the query code (``store.scroll`` /
Qdrant ``scroll`` without a filter), so consolidation, retention and deletes
are modelled for free.

Only observable behaviour is pinned: which states come back, with which
scores, in which order.  Nothing here looks at which backend methods are
called or what the backend filter looks like.

"Exact top-k" is defined tolerantly, because backends may score in float32:

* every returned score equals the reference score for that id within
  ``rel=REL_TOL`` / ``abs=TOL`` (decayed scores are unbounded: a negative
  cosine/dot score is divided by ``exp(-lambda * age)``);
* returned scores are non-increasing within that same tolerance;
* the result length is ``min(limit, matches)``;
* no match that was left out scores more than that tolerance above the
  lowest returned score (equal-score ties may come back in any order).

The documented pipeline is: each collection (raw data, summaries) returns
its top ``fetch_limit`` by raw score, where ``fetch_limit`` is ``3 * limit``
when a box, a confidence threshold, an epoch restriction or decay is in
play and ``limit`` otherwise; the two lists are merged, restricted to the
requested epochs, re-ranked by decayed score and truncated.  With
``decay_lambda == 0`` and no epoch restriction that is the exact top-k of
the filtered set; otherwise the reference models the overfetch.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qdrant_client import AsyncQdrantClient, QdrantClient

from loci import AsyncLociClient, LocalLociClient, LociClient, WorldState
from loci.temporal.consolidation import ConsolidationPolicy
from loci.temporal.retention import RetentionPolicy

# The embedded engine warns that payload indexes are no-ops; irrelevant here.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect in the local Qdrant")

KINDS = ["local", "qdrant", "async_qdrant"]
DISTANCES = ["cosine", "dot", "euclidean"]
TOL = 1e-4
# Backends score in float32 (~1e-7 relative). Absolute ``TOL`` alone fails
# once |score| is large: a 1e-4 gap at |score|~1e3 is already > float32 ULP,
# and at |score|~1e11 even float64 ULP exceeds 1e-4. ``rel=1e-6`` matches
# the vector tolerance used below and stays above float32 noise.
REL_TOL = 1e-6
_CLOCK_MODULE = {
    "local": "loci.local_client",
    "qdrant": "loci.client",
    "async_qdrant": "loci.async_client",
}
_DATA = "loci_data"
_SUMMARY = "loci_summary"


# ---------------------------------------------------------------------------
# Harness: one client per backend behind a synchronous facade
# ---------------------------------------------------------------------------


def _nid(point_id: object) -> str:
    """Backend-neutral id (Qdrant may canonicalise UUID formatting)."""
    return str(point_id).lower().replace("-", "")


@dataclass
class _Stored:
    """One stored point as read back through the independent read path."""

    id: str
    vector: list[float]
    payload: dict[str, Any]
    summary: bool


@dataclass
class _Query:
    vector: list[float]
    bounds: dict[str, float] | None = None
    window: tuple[int, int] | None = None
    limit: int = 10
    extra: dict[str, Any] | None = None
    epoch_ids: set[int] | None = None
    min_confidence: float | None = None
    overlap_factor: float | None = None  # None: the client's default

    def kwargs(self) -> dict[str, Any]:
        kwargs = {
            "spatial_bounds": self.bounds,
            "time_window_ms": self.window,
            "limit": self.limit,
            "_extra_payload_filter": self.extra,
            "_epoch_ids": self.epoch_ids,
            "min_confidence": self.min_confidence,
        }
        if self.overlap_factor is not None:
            kwargs["overlap_factor"] = self.overlap_factor
        return kwargs


class _Harness:
    """A client of one kind plus the plumbing the oracle needs.

    The async client is driven on a private event loop so the same
    synchronous test body (and hypothesis) works for all three kinds.
    """

    def __init__(self, kind: str, *, share_backend_of: _Harness | None = None, **options: Any):
        options.setdefault("decay_lambda", 0.0)
        self.kind = kind
        self.distance: str = options.get("distance", "cosine")
        self.epoch_size_ms: int = options.get("epoch_size_ms", 5000)
        self.decay_lambda: float = options["decay_lambda"]
        self.policy: ConsolidationPolicy | None = options.get("consolidation_policy")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._backend: Any = None
        self._owns_backend = share_backend_of is None
        self.inserted: dict[str, WorldState] = {}
        self.order: list[str] = []
        if kind == "local":
            self.client: Any = LocalLociClient(**options)
        elif kind == "qdrant":
            backend = share_backend_of._backend if share_backend_of else QdrantClient(":memory:")
            with mock.patch("loci.client.QdrantClient", lambda **_: backend):
                self.client = LociClient("http://unused", max_retries=0, **options)
            self._backend = backend
        else:
            self._loop = share_backend_of._loop if share_backend_of else asyncio.new_event_loop()
            backend = (
                share_backend_of._backend if share_backend_of else AsyncQdrantClient(":memory:")
            )
            with mock.patch("loci.async_client.AsyncQdrantClient", lambda **_: backend):
                self.client = AsyncLociClient("http://unused", max_retries=0, **options)
            self._backend = backend

    def _run(self, result: Any) -> Any:
        if inspect.isawaitable(result):
            assert self._loop is not None
            return self._loop.run_until_complete(result)
        return result

    def close(self) -> None:
        if not self._owns_backend:
            return
        if self._backend is not None:
            self._run(self._backend.close())
        if self._loop is not None:
            self._loop.close()

    @contextlib.contextmanager
    def frozen(self, now_ms: int | None):
        """Pin the client module's wall clock (maintenance and decay)."""
        if now_ms is None:
            yield
            return
        target = f"{_CLOCK_MODULE[self.kind]}.time.time"
        with mock.patch(target, return_value=now_ms / 1000.0):
            yield

    # -- writes -----------------------------------------------------------

    def insert(self, state: WorldState, *, now_ms: int | None = None) -> str:
        with self.frozen(now_ms):
            point_id = self._run(self.client.insert(state))
        self.inserted[_nid(point_id)] = state
        self.order.append(_nid(point_id))
        return point_id

    def insert_batch(self, states: list[WorldState], *, now_ms: int | None = None) -> list[str]:
        with self.frozen(now_ms):
            ids = self._run(self.client.insert_batch(states))
        assert len(ids) == len(states)
        for point_id, state in zip(ids, states, strict=True):
            self.inserted[_nid(point_id)] = state
            self.order.append(_nid(point_id))
        return ids

    # -- reads ------------------------------------------------------------

    def query_scored(self, query: _Query, *, now_ms: int | None = None) -> list[Any]:
        with self.frozen(now_ms):
            return self._run(self.client.query_scored(query.vector, **query.kwargs()))

    def query(self, query: _Query, *, now_ms: int | None = None) -> list[WorldState]:
        with self.frozen(now_ms):
            return self._run(self.client.query(query.vector, **query.kwargs()))

    def stored(self) -> list[_Stored]:
        """Everything currently stored, without going through the query path."""
        out: list[_Stored] = []
        for name, summary in ((_DATA, False), (_SUMMARY, True)):
            if self.kind == "local":
                store = self.client.store
                count = store.collection_count(name)
                rows = store.scroll(name, None, limit=count) if count else []
                assert len(rows) == count
                out.extend(
                    _Stored(_nid(r["id"]), list(r["vector"]), r["payload"], summary) for r in rows
                )
            else:
                if not self._run(self._backend.collection_exists(name)):
                    continue
                points, offset = self._run(
                    self._backend.scroll(name, limit=100_000, with_payload=True, with_vectors=True)
                )
                assert offset is None
                out.extend(_Stored(_nid(p.id), list(p.vector), p.payload, summary) for p in points)
        return out


@contextlib.contextmanager
def _harness(kind: str, **options: Any):
    harness = _Harness(kind, **options)
    try:
        yield harness
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Brute-force reference
# ---------------------------------------------------------------------------


@dataclass
class _RefHit:
    score: float
    decayed: float
    stored: _Stored


@dataclass
class _Expectation:
    pool: dict[str, _RefHit]
    # True when the documented per-collection overfetch cut falls inside a
    # score tie (within tolerance), so the candidate pool is not unique.
    ambiguous: bool = False
    matches: dict[str, _RefHit] = field(default_factory=dict)


def _ref_score(distance: str, query: list[float], vector: list[float]) -> float:
    if distance == "euclidean":
        return -math.sqrt(sum((a - b) ** 2 for a, b in zip(query, vector, strict=True)))
    dot = sum(a * b for a, b in zip(query, vector, strict=True))
    if distance == "dot":
        return dot
    q_norm = math.sqrt(sum(a * a for a in query))
    v_norm = math.sqrt(sum(b * b for b in vector))
    if q_norm == 0.0 or v_norm == 0.0:
        return 0.0
    return dot / (q_norm * v_norm)


def _ref_matches(payload: dict[str, Any], query: _Query) -> bool:
    if query.bounds is not None:
        for axis in ("x", "y", "z"):
            low = query.bounds.get(f"{axis}_min", 0.0)
            high = query.bounds.get(f"{axis}_max", 1.0)
            if payload[axis] < low or payload[axis] > high:
                return False
    if query.window is not None:
        start, end = query.window
        if payload["timestamp_ms"] < start or payload["timestamp_ms"] > end:
            return False
    if query.min_confidence is not None and payload["confidence"] < query.min_confidence:
        return False
    for key, wanted in (query.extra or {}).items():
        value = payload.get(key)
        if isinstance(wanted, (list, tuple, set, frozenset)):
            if not any(value == option for option in wanted):
                return False
        elif value != wanted:
            return False
    return True


def _expect(harness: _Harness, query: _Query, now_ms: int | None) -> _Expectation:
    """Model the documented pipeline over the stored points."""
    if query.epoch_ids is not None and not query.epoch_ids:
        return _Expectation(pool={})
    lam = harness.decay_lambda
    assert now_ms is not None or lam == 0, "decay needs a frozen clock"
    size = harness.epoch_size_ms
    policy = harness.policy
    ratio = policy.summary_epoch_ratio if policy is not None else None

    low, high = -math.inf, math.inf
    if query.window is not None:
        low, high = query.window
    if query.epoch_ids:
        first, last = min(query.epoch_ids), max(query.epoch_ids)
        env_low, env_high = first * size, (last + 1) * size - 1
        if ratio is not None:
            # The envelope is widened to whole coarse groups so summaries
            # standing for a requested epoch stay reachable.
            env_low = min(env_low, (first // ratio) * ratio * size)
            env_high = max(env_high, (last // ratio + 1) * ratio * size - 1)
        low, high = max(low, env_low), min(high, env_high)

    overfetch = (
        query.bounds is not None
        or query.min_confidence is not None
        or query.epoch_ids is not None
        or lam > 0
    )
    fetch_limit = query.limit * 3 if overfetch else query.limit
    # Without decay or an epoch restriction nothing can reorder or drop a
    # backend hit, so the result is the exact top-k of the filtered set and
    # the per-collection cut is irrelevant.
    cut_matters = lam > 0 or query.epoch_ids is not None
    # The clock is read as int(time.time() * 1000).
    now = int((now_ms / 1000.0) * 1000) if now_ms is not None else 0

    expectation = _Expectation(pool={})
    stored = harness.stored()
    for summary in (False, True):
        candidates: list[_RefHit] = []
        for point in stored:
            if point.summary != summary:
                continue
            ts = point.payload["timestamp_ms"]
            if not (_ref_matches(point.payload, query) and low <= ts <= high):
                continue
            score = _ref_score(harness.distance, query.vector, point.vector)
            age = max(0, now - ts)
            factor = math.exp(max(-lam * age, -700.0))
            if harness.distance == "euclidean":
                decayed = (1.0 / (1.0 - score)) * factor
            elif score < 0.0:
                decayed = score / factor
            else:
                decayed = score * factor
            candidates.append(_RefHit(score, decayed, point))
        candidates.sort(key=lambda hit: hit.score, reverse=True)
        expectation.matches.update({hit.stored.id: hit for hit in candidates})
        if cut_matters and len(candidates) > fetch_limit:
            cut_hi = candidates[fetch_limit - 1].score
            cut_lo = candidates[fetch_limit].score
            if cut_hi - cut_lo <= 2 * _score_slack(cut_hi, cut_lo):
                expectation.ambiguous = True
            candidates = candidates[:fetch_limit]
        for hit in candidates:
            if query.epoch_ids is not None:
                epoch = hit.stored.payload["timestamp_ms"] // size
                if not summary:
                    if epoch not in query.epoch_ids:
                        continue
                elif ratio is None or epoch // ratio not in {e // ratio for e in query.epoch_ids}:
                    continue
            expectation.pool[hit.stored.id] = hit
    return expectation


def _approx_vector(expected: list[float]) -> Any:
    return pytest.approx(expected, rel=1e-6, abs=1e-9)


def _approx_score(expected: float | list[float]) -> Any:
    """Score equality with absolute ``TOL`` and relative ``REL_TOL``."""
    return pytest.approx(expected, rel=REL_TOL, abs=TOL)


def _score_slack(*values: float) -> float:
    """Absolute slack for ranking comparisons on possibly huge scores."""
    magnitude = max((abs(value) for value in values), default=0.0)
    return max(TOL, REL_TOL * magnitude)


def _scores_close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=REL_TOL, abs_tol=TOL)


def _typed(value: Any) -> Any:
    """*value* with every leaf tagged by its exact type (``5`` is not ``5.0``)."""
    if isinstance(value, dict):
        return {key: _typed(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_typed(item) for item in value]
    return (type(value).__name__, value)


def _link(point_id: object) -> str | None:
    return None if point_id is None else _nid(point_id)


def _assert_stored_is_what_was_inserted(harness: _Harness) -> None:
    """The independent read path the reference is built from is itself
    checked against the inserted states (valid while no policy, delete or
    retention has removed anything)."""
    stored = {point.id: point for point in harness.stored()}
    assert set(stored) == set(harness.inserted)
    assert not any(point.summary for point in stored.values())
    for point_id, state in harness.inserted.items():
        payload = stored[point_id].payload
        got = [payload[key] for key in ("x", "y", "z", "timestamp_ms", "scene_id")]
        assert _typed(got) == _typed(
            [state.x, state.y, state.z, state.timestamp_ms, state.scene_id]
        )
        assert (payload["scale_level"], payload["confidence"]) == (
            state.scale_level,
            state.confidence,
        )
        assert _typed(payload["metadata"] or {}) == _typed(state.metadata)
        assert stored[point_id].vector == _approx_vector(_stored_vector_for(harness, state.vector))


def _stored_vector_for(harness: _Harness, vector: list[float]) -> list[float]:
    """What a backend hands back for an inserted vector (Qdrant stores
    cosine vectors unit-normalised)."""
    if harness.kind == "local" or harness.distance != "cosine":
        return [float(v) for v in vector]
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else [0.0 for _ in vector]


def _check(harness: _Harness, query: _Query, *, now_ms: int | None = None) -> list[str]:
    """Run *query*, compare with the reference, return the returned ids."""
    hits = harness.query_scored(query, now_ms=now_ms)
    expectation = _expect(harness, query, now_ms)
    ids = [_nid(hit.state.id) for hit in hits]
    assert len(set(ids)) == len(ids), "a state was returned twice"
    assert len(hits) <= query.limit

    reference = expectation.matches if expectation.ambiguous else expectation.pool
    for hit, point_id in zip(hits, ids, strict=True):
        assert point_id in reference, f"returned a state the reference excludes: {hit.state}"
        ref = reference[point_id]
        assert hit.score == _approx_score(ref.score)
        assert hit.decayed_score == _approx_score(ref.decayed)
        # Plain Python floats: a float32 scalar would poison the decay maths.
        assert type(hit.score) is float and type(hit.decayed_score) is float
        # Returned state == what is stored (independent read path).
        payload = ref.stored.payload
        state = hit.state
        assert (state.x, state.y, state.z) == (payload["x"], payload["y"], payload["z"])
        assert state.timestamp_ms == payload["timestamp_ms"]
        assert state.scene_id == payload["scene_id"]
        assert state.scale_level == payload["scale_level"]
        assert state.confidence == payload["confidence"]
        assert state.metadata == (payload["metadata"] or {})
        fields = [state.x, state.y, state.z, state.timestamp_ms, state.confidence, state.metadata]
        assert _typed(fields) == _typed(
            [*(payload[k] for k in ("x", "y", "z", "timestamp_ms", "confidence"))]
            + [payload["metadata"] or {}]
        )
        assert _link(state.prev_state_id) == _link(payload.get("prev_state_id"))
        assert _link(state.next_state_id) == _link(payload.get("next_state_id"))
        assert type(state.vector) is list and all(type(v) is float for v in state.vector)
        assert list(state.vector) == _approx_vector(ref.stored.vector)
        # Returned state == what was inserted (raw points only).
        original = harness.inserted.get(point_id)
        if original is not None and not ref.stored.summary:
            assert (state.x, state.y, state.z) == (original.x, original.y, original.z)
            assert state.timestamp_ms == original.timestamp_ms
            assert state.scene_id == original.scene_id
            assert state.scale_level == original.scale_level
            assert state.confidence == original.confidence
            assert state.metadata == original.metadata
            assert list(state.vector) == _approx_vector(
                _stored_vector_for(harness, original.vector)
            )

    decayed = [hit.decayed_score for hit in hits]
    assert all(a >= b or _scores_close(a, b) for a, b in zip(decayed, decayed[1:], strict=False))
    if harness.decay_lambda == 0:
        scores = [hit.score for hit in hits]
        assert all(a >= b or _scores_close(a, b) for a, b in zip(scores, scores[1:], strict=False))

    if expectation.ambiguous:
        return ids

    pool = expectation.pool
    assert len(hits) == min(query.limit, len(pool))
    if hits:
        left_out = [hit for point_id, hit in pool.items() if point_id not in set(ids)]
        floor = min(pool[point_id].decayed for point_id in ids)
        assert all(hit.decayed <= floor or _scores_close(hit.decayed, floor) for hit in left_out)
        if harness.decay_lambda == 0:
            score_floor = min(pool[point_id].score for point_id in ids)
            assert all(
                hit.score <= score_floor or _scores_close(hit.score, score_floor)
                for hit in left_out
            )
    return ids


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

DIM = 3
EPOCH_MS = 1000
_GRID = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]
_SCENES = ["", "a", "b", "c"]
_SCALES = ["patch", "frame", "sequence"]

_unit = st.one_of(
    st.sampled_from(_GRID),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
# Components are exactly zero or at least 1e-3 in magnitude so float32 scoring
# stays well inside the comparison tolerance.
_component = st.one_of(
    st.integers(-8, 8).map(lambda i: i / 4),
    st.integers(-1000, 1000).map(lambda i: i / 1000),
)
_vector = st.lists(_component, min_size=DIM, max_size=DIM)
_timestamp = st.one_of(
    st.sampled_from([0, 999, 1000, 1001, 1999, 2000, 4999, 5000]),
    st.integers(0, 6 * EPOCH_MS - 1),
)
_metadata = st.dictionaries(
    st.sampled_from(["k", "label", "n"]),
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-5, 5),
        st.sampled_from(["", "cup", "door"]),
        st.lists(st.integers(0, 3), max_size=2),
    ),
    max_size=2,
)


@st.composite
def _states(draw, min_size: int = 1, max_size: int = 12) -> list[WorldState]:
    count = draw(st.integers(min_size, max_size))
    # A small pool of positions makes identical positions common.
    positions = draw(st.lists(st.tuples(_unit, _unit, _unit), min_size=1, max_size=count))
    states = []
    for _ in range(count):
        x, y, z = draw(st.sampled_from(positions))
        states.append(
            WorldState(
                x=x,
                y=y,
                z=z,
                timestamp_ms=draw(_timestamp),
                vector=draw(_vector),
                scene_id=draw(st.sampled_from(_SCENES)),
                scale_level=draw(st.sampled_from(_SCALES)),
                confidence=draw(_unit),
                metadata=draw(_metadata),
            )
        )
    return states


@st.composite
def _boxes(draw, states: list[WorldState]) -> dict[str, float]:
    """A box whose faces often coincide exactly with point coordinates."""
    box: dict[str, float] = {}
    for axis in ("x", "y", "z"):
        values = sorted({getattr(s, axis) for s in states})
        bound = st.one_of(st.sampled_from(values), st.sampled_from(values), _unit)
        low, high = draw(bound), draw(bound)
        if draw(st.integers(0, 9)) > 0:  # one in ten boxes may stay inverted
            low, high = min(low, high), max(low, high)
        keys = draw(st.sampled_from(["both", "both", "both", "min", "max", "none"]))
        if keys in ("both", "min"):
            box[f"{axis}_min"] = low
        if keys in ("both", "max"):
            box[f"{axis}_max"] = high
    return box


@st.composite
def _windows(draw, states: list[WorldState]) -> tuple[int, int]:
    """An inclusive window whose ends often sit exactly on a timestamp."""
    values = sorted({s.timestamp_ms for s in states})
    bound = st.one_of(st.sampled_from(values), st.sampled_from(values), _timestamp)
    start, end = draw(bound), draw(bound)
    if draw(st.integers(0, 9)) > 0:
        start, end = min(start, end), max(start, end)
    return start, end


@st.composite
def _labels(draw) -> dict[str, Any]:
    """Label predicates as the real callers build them (scene_id, scale_level)."""
    extra: dict[str, Any] = {}
    if draw(st.booleans()):
        extra["scene_id"] = draw(
            st.one_of(
                st.sampled_from(_SCENES),
                st.lists(st.sampled_from([*_SCENES, "zz"]), min_size=1, max_size=3),
            )
        )
    if draw(st.booleans()):
        extra["scale_level"] = draw(
            st.one_of(
                st.sampled_from(_SCALES),
                st.lists(st.sampled_from(_SCALES), min_size=1, max_size=2),
            )
        )
    return extra


def _confidence_bound(states: list[WorldState]) -> st.SearchStrategy[float]:
    values = sorted({s.confidence for s in states})
    in_range = st.one_of(st.sampled_from(values), _unit)
    return st.one_of(in_range, in_range, in_range, in_range, st.just(1.5))


# ---------------------------------------------------------------------------
# A.1  Result SET equality (limit >= number of points, no decay)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "parts",
    [
        ("box",),
        ("window",),
        ("confidence",),
        ("labels",),
        ("box", "window", "confidence", "labels"),
        ("random",),
    ],
    ids=lambda parts: "+".join(parts),
)
@settings(max_examples=20, deadline=None, print_blob=True)
@given(data=st.data())
def test_filtered_result_set_matches_reference(kind, parts, data):
    states = data.draw(_states())
    distance = data.draw(st.sampled_from(DISTANCES))
    if parts == ("random",):
        parts = tuple(
            name
            for name in ("box", "window", "confidence", "labels")
            if data.draw(st.booleans(), label=name)
        )
    query = _Query(vector=data.draw(_vector), limit=len(states) + 3)
    if "box" in parts:
        query.bounds = data.draw(_boxes(states))
    if "window" in parts:
        query.window = data.draw(_windows(states))
    if "confidence" in parts:
        query.min_confidence = data.draw(_confidence_bound(states))
    if "labels" in parts:
        query.extra = data.draw(_labels())

    with _harness(
        kind, vector_size=DIM, distance=distance, epoch_size_ms=EPOCH_MS, resolutions=[2]
    ) as harness:
        harness.insert_batch(states)
        _assert_stored_is_what_was_inserted(harness)
        returned = _check(harness, query)
        # With limit >= N and no decay the result is the whole filtered set.
        expected = {point.id for point in harness.stored() if _ref_matches(point.payload, query)}
        assert set(returned) == expected


# ---------------------------------------------------------------------------
# A.2  Exact top-k for every metric
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("distance", DISTANCES)
@pytest.mark.parametrize("shape", ["vector", "box+vector", "box+window+vector"])
@settings(max_examples=15, deadline=None, print_blob=True)
@given(data=st.data())
def test_top_k_matches_reference(kind, distance, shape, data):
    states = data.draw(_states(min_size=2))
    query = _Query(vector=data.draw(_vector), limit=data.draw(st.integers(1, len(states))))
    if "box" in shape:
        query.bounds = data.draw(_boxes(states))
    if "window" in shape:
        query.window = data.draw(_windows(states))
    resolutions = data.draw(st.sampled_from([[2], [1, 2], [2, 3]]))

    with _harness(
        kind, vector_size=DIM, distance=distance, epoch_size_ms=EPOCH_MS, resolutions=resolutions
    ) as harness:
        harness.insert_batch(states)
        _check(harness, query)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("distance", DISTANCES)
def test_top_k_is_a_strict_subset_when_limit_is_below_matches(kind, distance):
    """Deterministic twin of the property: well separated scores, limit < matches."""
    rng = np.random.default_rng(11)
    states = [
        WorldState(
            x=0.3 + 0.01 * i,
            y=0.5,
            z=0.5,
            timestamp_ms=1000 + 400 * i,
            vector=[round(float(v), 3) for v in rng.uniform(-1, 1, size=4)],
            scene_id="s",
        )
        for i in range(30)
    ]
    with _harness(kind, vector_size=4, distance=distance) as harness:
        ids = [_nid(i) for i in harness.insert_batch(states)]
        box = {"x_min": 0.3, "x_max": 0.5, "y_min": 0.4, "y_max": 0.6, "z_min": 0.4, "z_max": 0.6}
        target = [0.2, -0.4, 0.9, 0.1]
        for query in (
            _Query(target, limit=5),
            _Query(target, bounds=box, limit=5),
            _Query(target, bounds=box, window=(3000, 12_000), limit=5),
        ):
            returned = _check(harness, query)
            assert len(returned) == 5
            best = sorted(
                (
                    i
                    for i, s in enumerate(states)
                    if (query.bounds is None or 0.3 <= s.x <= 0.5)
                    and (query.window is None or 3000 <= s.timestamp_ms <= 12_000)
                ),
                key=lambda i: _ref_score(
                    distance, target, _stored_vector_for(harness, states[i].vector)
                ),
                reverse=True,
            )[:5]
            assert returned == [ids[i] for i in best]


@pytest.mark.parametrize("kind", KINDS)
def test_zero_query_vector_scores_everything_zero_under_cosine(kind):
    with _harness(kind, vector_size=2, distance="cosine") as harness:
        harness.insert_batch(
            [
                WorldState(x=0.1 * i, y=0.5, z=0.5, timestamp_ms=1000 + i, vector=[1.0, float(i)])
                for i in range(5)
            ]
        )
        query = _Query([0.0, 0.0], limit=10)
        assert len(_check(harness, query)) == 5
        assert [hit.score for hit in harness.query_scored(query)] == [0.0] * 5


@pytest.mark.parametrize("kind", KINDS)
def test_zero_stored_vector_scores_zero_under_cosine(kind):
    vectors = [[1.0, 0.0], [0.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [0.6, 0.8]]
    states = [
        WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=1000 + i, vector=vector)
        for i, vector in enumerate(vectors)
    ]
    with _harness(kind, vector_size=2, distance="cosine") as harness:
        ids = [_nid(i) for i in harness.insert_batch(states)]
        for query in (_Query([1.0, 0.0], limit=10), _Query([1.0, 0.0], bounds={}, limit=10)):
            returned = _check(harness, query)
            assert returned[0] == ids[0] and returned[1] == ids[4] and returned[4] == ids[2]
            assert set(returned[2:4]) == {ids[1], ids[3]}
            scores = [hit.score for hit in harness.query_scored(query)]
            assert scores == _approx_score([1.0, 0.6, 0.0, 0.0, -1.0])
        assert _check(harness, _Query([1.0, 0.0], limit=2)) == [ids[0], ids[4]]


# ---------------------------------------------------------------------------
# A.3  Overfetch pipeline: decay re-rank, epoch restriction, summaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("distance", DISTANCES)
@settings(max_examples=25, deadline=None, print_blob=True)
@given(data=st.data())
def test_decay_epochs_and_summaries_match_pipeline_model(kind, distance, data):
    first = data.draw(_states(max_size=10))
    second = data.draw(_states(max_size=4))
    policy = data.draw(
        st.one_of(
            st.none(),
            st.builds(
                ConsolidationPolicy,
                raw_window_epochs=st.integers(1, 3),
                summary_epoch_ratio=st.integers(1, 3),
                max_states_per_scene=st.integers(1, 2),
            ),
        )
    )
    decay_lambda = data.draw(st.sampled_from([0.0, 1e-4, 1e-3, 5e-3]))
    now_ms = data.draw(st.integers(0, 9000))
    everything = [*first, *second]
    query = _Query(vector=data.draw(_vector), limit=data.draw(st.integers(1, 6)))
    if data.draw(st.booleans()):
        query.epoch_ids = data.draw(st.sets(st.integers(0, 7), max_size=4))
    if data.draw(st.booleans()):
        query.bounds = data.draw(_boxes(everything))
    if data.draw(st.booleans()):
        query.window = data.draw(_windows(everything))
    if data.draw(st.booleans()):
        query.min_confidence = data.draw(_confidence_bound(everything))

    with _harness(
        kind,
        vector_size=DIM,
        distance=distance,
        epoch_size_ms=EPOCH_MS,
        resolutions=[2],
        decay_lambda=decay_lambda,
        consolidation_policy=policy,
    ) as harness:
        harness.insert_batch(first, now_ms=now_ms)
        harness.insert_batch(second, now_ms=now_ms)
        _check(harness, query, now_ms=now_ms)


def _fan(count: int, step: float = 0.15) -> list[list[float]]:
    """Unit vectors fanning away from [1, 0]: strictly decreasing score under
    every metric for the query [1, 0], with gaps far above the tolerance."""
    return [[math.cos(step * (i + 1)), math.sin(step * (i + 1))] for i in range(count)]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("distance", DISTANCES)
def test_decay_reranks_within_the_threefold_overfetch(kind, distance):
    now_ms = 1_000_000
    # limit=2 -> each collection contributes its top 6 by raw score.  The six
    # best raw matches are old, except #5 which is brand new; #6..#8 are brand
    # new too but sit outside the overfetch budget.
    ages = [40_000, 30_000, 50_000, 20_000, 60_000, 0, 0, 0, 0]
    states = [
        WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=now_ms - age, vector=vector)
        for age, vector in zip(ages, _fan(len(ages)), strict=True)
    ]
    with _harness(kind, vector_size=2, distance=distance, decay_lambda=1e-4) as harness:
        ids = [_nid(i) for i in harness.insert_batch(states, now_ms=now_ms)]
        query = _Query([1.0, 0.0], limit=2)
        returned = _check(harness, query, now_ms=now_ms)
        # Newest of the fetched six first, then the least-decayed old one.
        assert returned == [ids[5], ids[3]]
        hits = harness.query_scored(query, now_ms=now_ms)
        assert hits[0].decayed_score > hits[1].decayed_score
        assert hits[0].score < hits[1].score  # decay really reordered them

        # A larger limit widens the budget and lets the other new points in.
        wide = _check(harness, _Query([1.0, 0.0], limit=3), now_ms=now_ms)
        assert wide == [ids[5], ids[6], ids[7]]

        # Future-dated points have age 0, not a boost.
        future = _check(harness, _Query([1.0, 0.0], limit=9), now_ms=now_ms - 100_000)
        assert future == ids


@pytest.mark.parametrize("kind", KINDS)
def test_decay_exponent_clamp_keeps_similarity_order_for_very_old_points(kind):
    """Beyond the clamp horizon (exponent -700) every point gets the same,
    still positive, decay factor, so ancient points rank by similarity
    instead of collapsing to 0.0 or favouring the marginally newer one."""
    now_ms = 2_000_000
    vectors = _fan(6)
    states = [
        WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=now_ms - 720_000, vector=vectors[0]),
        WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=now_ms - 701_000, vector=vectors[5]),
    ]
    with _harness(kind, vector_size=2, decay_lambda=1e-3) as harness:
        ids = [_nid(i) for i in harness.insert_batch(states, now_ms=now_ms)]
        assert _check(harness, _Query([1.0, 0.0], limit=2), now_ms=now_ms) == ids
        hits = harness.query_scored(_Query([1.0, 0.0], limit=2), now_ms=now_ms)
        assert hits[0].decayed_score > hits[1].decayed_score > 0.0


@pytest.mark.parametrize("kind", KINDS)
def test_epoch_envelope_excludes_the_first_ms_of_the_next_epoch(kind):
    """Three better matches sit on the first millisecond after the requested
    epoch; they must not eat the overfetch budget of ``limit=1``."""
    size = 5000
    vectors = _fan(5)
    states = [
        WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=2 * size, vector=vectors[i]) for i in range(3)
    ]
    states.append(WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=2 * size - 1, vector=vectors[3]))
    states.append(WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=size, vector=vectors[4]))
    states += [
        WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=size - 1, vector=[1.0, 0.0]) for _ in range(3)
    ]
    with _harness(kind, vector_size=2, epoch_size_ms=size) as harness:
        ids = [_nid(i) for i in harness.insert_batch(states)]
        assert _check(harness, _Query([1.0, 0.0], epoch_ids={1}, limit=1)) == [ids[3]]
        assert _check(harness, _Query([1.0, 0.0], epoch_ids={1}, limit=5)) == [ids[3], ids[4]]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("batch", [False, True], ids=["insert", "insert_batch"])
def test_single_epoch_window_with_box_finds_points_late_in_the_epoch(kind, batch):
    """A single-epoch window narrows the Hilbert cover in t, so the write
    path must have encoded each point's position within its epoch, whether
    it came through ``insert`` or ``insert_batch``."""
    size = 5000
    states = [
        WorldState(
            x=0.1 + 0.1 * i,
            y=0.5,
            z=0.5,
            timestamp_ms=3 * size + (4990 - i if i < 4 else 10 * (i - 4)),
            vector=[1.0, float(i)],
        )
        for i in range(8)
    ]
    with _harness(kind, vector_size=2, epoch_size_ms=size) as harness:
        ids = harness.insert_batch(states) if batch else [harness.insert(s) for s in states]
        ids = [_nid(i) for i in ids]
        whole = {"x_min": 0.0, "x_max": 1.0}
        late = _Query([1.0, 0.0], bounds=whole, window=(3 * size + 4980, 3 * size + 4999))
        assert set(_check(harness, late)) == set(ids[:4])
        early = _Query([1.0, 0.0], bounds=whole, window=(3 * size, 3 * size + 35))
        assert set(_check(harness, early)) == set(ids[4:])
        middle = _Query([1.0, 0.0], bounds=whole, window=(3 * size + 2000, 3 * size + 3000))
        assert _check(harness, middle) == []


@pytest.mark.parametrize("kind", KINDS)
def test_causal_links_survive_the_query_path(kind):
    states = [
        WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=1000 + i, vector=[1.0, float(i)], scene_id="s")
        for i in range(3)
    ]
    with _harness(kind, vector_size=2) as harness:
        ids = [_nid(i) for i in harness.insert_batch(states)]
        for query in (_Query([1.0, 0.0], limit=5), _Query([1.0, 0.0], bounds={}, limit=5)):
            _check(harness, query)
            hits = {_nid(h.state.id): h.state for h in harness.query_scored(query)}
            assert [_link(hits[i].prev_state_id) for i in ids] == [None, ids[0], ids[1]]
            assert [_link(hits[i].next_state_id) for i in ids] == [ids[1], ids[2], None]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_out_of_box_neighbours_do_not_starve_the_top_k(kind, axis):
    """Eight better matches lie just outside one pair of faces, inside the
    same Hilbert cells; if any axis were only checked after the backend
    top-k they would use up the overfetch budget and the query would come
    back empty."""

    def at(value: float, vector: list[float]) -> WorldState:
        position = {"x": 0.5, "y": 0.5, "z": 0.5, axis: value}
        return WorldState(timestamp_ms=1000, vector=vector, **position)

    states = [at(0.52, [1.0, 0.0, 0.0]) for _ in range(4)]
    states += [at(0.49, [1.0, 0.0, 0.0]) for _ in range(4)]
    states.append(at(0.505, [0.6, 0.8, 0.0]))
    with _harness(kind, vector_size=3) as harness:
        ids = [_nid(i) for i in harness.insert_batch(states)]
        box = {f"{a}_{side}": v for a in "xyz" for side, v in (("min", 0.4), ("max", 0.6))}
        box[f"{axis}_min"], box[f"{axis}_max"] = 0.50, 0.51
        assert _check(harness, _Query([1.0, 0.0, 0.0], bounds=box, limit=1)) == [ids[8]]
        assert len(_check(harness, _Query([1.0, 0.0, 0.0], bounds={}, limit=20))) == 9


@pytest.mark.parametrize("kind", KINDS)
def test_box_faces_between_grid_lines(kind):
    """Faces that fall inside a Hilbert cell rather than on a cell boundary
    (0.08 * 15 = 1.2 and 0.92 * 15 = 13.8 on the default order-4 grid): the
    cover must round outwards on both sides."""
    states = []
    for value in (0.08, 0.92):
        for axis in "xyz":
            position = {"x": 0.5, "y": 0.5, "z": 0.5, axis: value}
            states.append(WorldState(timestamp_ms=1000, vector=[1.0, 0.5], **position))
    with _harness(kind, vector_size=2) as harness:
        ids = [_nid(i) for i in harness.insert_batch(states)]
        for i, axis in enumerate("xyz"):
            low = _Query([1.0, 0.0], bounds={f"{axis}_min": 0.08, f"{axis}_max": 0.3})
            assert _check(harness, low) == [ids[i]]
            high = _Query([1.0, 0.0], bounds={f"{axis}_min": 0.7, f"{axis}_max": 0.92})
            assert _check(harness, high) == [ids[3 + i]]
            both = _Query([1.0, 0.0], bounds={f"{axis}_min": 0.08, f"{axis}_max": 0.92})
            assert len(_check(harness, both)) == 6


@pytest.mark.parametrize("kind", KINDS)
def test_box_faces_window_ends_and_confidence_compare_in_double_precision(kind):
    """Neighbouring doubles around a face, realistic epoch-millisecond
    timestamps and a confidence threshold one ulp above a stored value."""
    below, above = math.nextafter(0.25, 0.0), math.nextafter(0.25, 1.0)
    t = 1_700_000_000_000
    states = [
        WorldState(x=x, y=x, z=x, timestamp_ms=ts, vector=[1.0, float(i)], confidence=2 * x)
        for i, (x, ts) in enumerate([(below, t - 1), (0.25, t), (above, t + 1)])
    ]
    with _harness(kind, vector_size=2, epoch_size_ms=5000) as harness:
        a, b, c = (_nid(i) for i in harness.insert_batch(states))

        def ask(**kwargs: Any) -> set[str]:
            return set(_check(harness, _Query([1.0, 0.0], limit=10, **kwargs)))

        for axis in "xyz":
            assert ask(bounds={f"{axis}_min": 0.25}) == {b, c}
            assert ask(bounds={f"{axis}_max": 0.25}) == {a, b}
            assert ask(bounds={f"{axis}_min": 0.25, f"{axis}_max": 0.25}) == {b}
        assert ask(window=(t, t)) == {b}
        assert ask(window=(t - 1, t - 1)) == {a}
        assert ask(window=(t, t + 1), bounds={}) == {b, c}
        assert ask(min_confidence=0.5) == {b, c}
        assert ask(min_confidence=2 * above) == {c}
        assert ask(extra={"timestamp_ms": t + 1}) == {c}


@pytest.mark.parametrize("kind", KINDS)
def test_epoch_restriction_contiguous_and_non_contiguous(kind):
    size = 5000
    # Epochs 0..5, six states each; raw score decreases with the index, so the
    # best matches are in epoch 0 and the worst in epoch 5.
    vectors = _fan(36, step=0.08)
    states = [
        WorldState(
            x=0.5,
            y=0.5,
            z=0.5,
            timestamp_ms=(i // 6) * size + 100 * (i % 6),
            vector=vectors[i],
            scene_id="s",
        )
        for i in range(36)
    ]
    with _harness(kind, vector_size=2, distance="cosine", epoch_size_ms=size) as harness:
        ids = [_nid(i) for i in harness.insert_batch(states)]

        assert _check(harness, _Query([1.0, 0.0], epoch_ids=set(), limit=5)) == []
        # Contiguous: the envelope is exactly the requested epochs.
        assert _check(harness, _Query([1.0, 0.0], epoch_ids={2, 3}, limit=4)) == ids[12:16]
        assert _check(harness, _Query([1.0, 0.0], epoch_ids={5}, limit=50)) == ids[30:36]
        assert _check(harness, _Query([1.0, 0.0], epoch_ids={9}, limit=5)) == []
        # Non-contiguous {1, 4}: the envelope spans epochs 1..4 and the top
        # 3 * limit of it are post-filtered, so with limit=4 the budget of 12
        # is spent on epochs 1 and 2 and epoch 4 is never reached.
        assert _check(harness, _Query([1.0, 0.0], epoch_ids={1, 4}, limit=4)) == ids[6:10]
        # With limit=2 the budget of 6 holds exactly epoch 1.
        assert _check(harness, _Query([1.0, 0.0], epoch_ids={1, 4}, limit=2)) == ids[6:8]
        # A budget covering the whole envelope returns both epochs.
        both = _check(harness, _Query([1.0, 0.0], epoch_ids={1, 4}, limit=12))
        assert both == ids[6:12] + ids[24:30]
        # The window is intersected with the envelope.
        windowed = _check(
            harness,
            _Query([1.0, 0.0], epoch_ids={1, 4}, window=(4 * size + 200, 5 * size), limit=4),
        )
        assert windowed == ids[26:30]


_CONSOLIDATION = ConsolidationPolicy(
    raw_window_epochs=2, summary_epoch_ratio=4, max_states_per_scene=2
)


def _fill_epochs(harness: _Harness, epochs: int, size: int) -> None:
    """Insert 2 scenes x 4 states per epoch, advancing the pinned clock."""
    rng = np.random.default_rng(5)
    for epoch in range(epochs):
        for scene in ("a", "b"):
            for i in range(4):
                ts = epoch * size + 100 * i + (0 if scene == "a" else 50)
                harness.insert(
                    WorldState(
                        x=round(float(rng.uniform(0, 1)), 3),
                        y=round(float(rng.uniform(0, 1)), 3),
                        z=0.5,
                        timestamp_ms=ts,
                        vector=[round(float(v), 3) for v in rng.uniform(-1, 1, size=4)],
                        scene_id=scene,
                        scale_level=_SCALES[i % 3],
                        confidence=[0.25, 0.5, 0.75, 1.0][i],
                    ),
                    now_ms=ts,
                )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("distance", "decay_lambda"),
    [("cosine", 0.0), ("cosine", 2e-5), ("dot", 2e-5), ("euclidean", 0.0)],
)
def test_summaries_are_merged_with_raw_points(kind, distance, decay_lambda):
    size = 5000
    with _harness(
        kind,
        vector_size=4,
        distance=distance,
        epoch_size_ms=size,
        decay_lambda=decay_lambda,
        consolidation_policy=_CONSOLIDATION,
    ) as harness:
        _fill_epochs(harness, epochs=10, size=size)
        now_ms = 9 * size + 400
        stored = harness.stored()
        raw = [p for p in stored if not p.summary]
        summaries = [p for p in stored if p.summary]
        # Epochs 0..7 were folded; 8 and 9 are still raw.
        assert sorted({p.payload["timestamp_ms"] // size for p in raw}) == [8, 9]
        assert summaries
        assert all(p.payload["timestamp_ms"] < 8 * size for p in summaries)

        target = [0.3, -0.2, 0.7, 0.1]
        everything = _check(harness, _Query(target, limit=len(stored) + 5), now_ms=now_ms)
        # limit >= N: nothing is cut, summaries and raw points are merged.
        assert set(everything) == {p.id for p in stored}

        box = {"x_min": 0.2, "x_max": 0.8, "y_min": 0.1, "y_max": 0.9}
        queries = [
            _Query(target, limit=3),
            _Query(target, limit=7),
            _Query(target, bounds=box, limit=5),
            _Query(target, bounds=box, limit=100),
            _Query(target, window=(0, 4 * size - 1), limit=100),  # summaries only
            _Query(target, window=(8 * size, 10 * size), limit=100),  # raw only
            _Query(target, window=(3 * size, 9 * size), bounds=box, limit=4),
            _Query(target, min_confidence=0.75, limit=100),
            _Query(target, extra={"scene_id": "a"}, limit=100),
            _Query(target, extra={"scene_id": ["b", "zz"], "scale_level": "patch"}, limit=6),
            # Epoch restrictions: summaries pass when their coarse group
            # (4 epochs) covers a requested epoch.
            _Query(target, epoch_ids={0, 1}, limit=100),
            _Query(target, epoch_ids={5}, limit=2),
            _Query(target, epoch_ids={8, 9}, limit=100),
            _Query(target, epoch_ids={1, 9}, limit=2),
            _Query(target, epoch_ids={1, 9}, limit=100),
            _Query(target, epoch_ids={2, 6, 8}, bounds=box, limit=3),
            _Query(target, epoch_ids=set(), limit=5),
        ]
        for query in queries:
            _check(harness, query, now_ms=now_ms)

        # Explicit expectations on top of the reference comparison.
        old_only = _check(harness, _Query(target, epoch_ids={0, 1}, limit=100), now_ms=now_ms)
        group_zero = {p.id for p in summaries if p.payload["timestamp_ms"] < 4 * size}
        assert set(old_only) == group_zero
        mixed = _check(harness, _Query(target, epoch_ids={1, 9}, limit=100), now_ms=now_ms)
        raw_nine = {p.id for p in raw if p.payload["timestamp_ms"] // size == 9}
        assert set(mixed) == group_zero | raw_nine

        # The confidence threshold applies to the summary search itself, not
        # only afterwards: query with a low-confidence summary's own vector
        # (the best raw match) and limit=1.
        confidences = sorted({p.payload["confidence"] for p in summaries})
        assert len(confidences) > 1
        found = 0
        for threshold in confidences[1:]:
            for low in summaries:
                if low.payload["confidence"] >= threshold:
                    continue
                query = _Query(
                    list(low.vector), window=(0, 8 * size - 1), min_confidence=threshold, limit=1
                )
                returned = _check(harness, query, now_ms=now_ms)
                assert low.id not in returned
                found += len(returned)
        assert found


@pytest.mark.parametrize("kind", ["qdrant", "async_qdrant"])
def test_summaries_never_pass_an_epoch_restriction_without_a_policy(kind):
    """A reader without a consolidation policy sees raw points only under an
    epoch restriction, even when another writer left summaries in the store.
    (Not reachable on the local client: its store is private to one client.)"""
    size = 5000
    options = {"vector_size": 4, "epoch_size_ms": size}
    with _harness(kind, consolidation_policy=_CONSOLIDATION, **options) as writer:
        _fill_epochs(writer, epochs=6, size=size)
        now_ms = 5 * size + 400
        assert any(p.summary for p in writer.stored())
        with _harness(kind, share_backend_of=writer, **options) as reader:
            target = [0.3, -0.2, 0.7, 0.1]
            assert _check(reader, _Query(target, epoch_ids={0, 1}, limit=100), now_ms=now_ms) == []
            returned = _check(reader, _Query(target, epoch_ids={1, 5}, limit=100), now_ms=now_ms)
            assert len(returned) == 8
            # Without a restriction the summaries are still merged in.
            merged = _check(reader, _Query(target, limit=100), now_ms=now_ms)
            assert len(merged) == len(reader.stored())


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("distance", DISTANCES)
def test_retention_purge_removes_points_from_results(kind, distance):
    size = 5000
    # [-1, 1] ranks [i, 1] by increasing i under every metric.
    probe = [-1.0, 1.0]
    with _harness(
        kind,
        vector_size=2,
        distance=distance,
        epoch_size_ms=size,
        retention_policy=RetentionPolicy(max_epochs=2),
    ) as harness:
        ids: list[str] = []
        timestamps = [1000, 1500, 6000, 6500, 11_000, 11_500, 16_000, 16_500]
        for i, ts in enumerate(timestamps):
            state = WorldState(
                x=0.1 * (i + 1), y=0.5, z=0.5, timestamp_ms=ts, vector=[float(i), 1.0]
            )
            ids.append(_nid(harness.insert(state, now_ms=ts)))
        now_ms = 16_500
        # Epoch 3 is current; max_epochs=2 keeps epochs 2 and 3.
        assert {p.id for p in harness.stored()} == set(ids[4:])
        assert _check(harness, _Query(probe, limit=20), now_ms=now_ms) == ids[4:]
        assert _check(harness, _Query(probe, window=(0, 10_999), limit=20), now_ms=now_ms) == []
        box = {"x_min": 0.0, "x_max": 0.65}
        assert _check(harness, _Query([9.0, 1.0], bounds=box, limit=20), now_ms=now_ms) == [
            ids[5],
            ids[4],
        ]
        assert _check(harness, _Query(probe, epoch_ids={0, 1, 2}, limit=1), now_ms=now_ms) == [
            ids[4]
        ]


@pytest.mark.parametrize("distance", DISTANCES)
def test_deleted_points_disappear_from_results(distance):
    """Local client only: the Qdrant clients expose no public delete
    (retention covers removal there)."""
    kind = "local"
    rng = np.random.default_rng(3)
    states = [
        WorldState(
            x=round(float(rng.uniform(0, 1)), 2),
            y=round(float(rng.uniform(0, 1)), 2),
            z=0.5,
            timestamp_ms=1000 + 250 * i,
            vector=[round(float(v), 3) for v in rng.uniform(-1, 1, size=4)],
            scene_id="ab"[i % 2],
        )
        for i in range(40)
    ]
    with _harness(kind, vector_size=4, distance=distance) as harness:
        ids = harness.insert_batch(states)
        doomed = ids[::3] + ids[1:10]
        doomed_set = {_nid(i) for i in doomed}
        # demo_spatial deletes straight through the store.
        assert harness.client.store.delete_points(_DATA, doomed) == len(doomed_set)
        assert harness.client.store.delete_points(_DATA, doomed) == 0

        target = [0.5, 0.1, -0.3, 0.8]
        box = {"x_min": 0.1, "x_max": 0.9, "y_min": 0.0, "y_max": 0.7}
        queries = [
            _Query(target, limit=100),
            _Query(target, limit=4),
            _Query(target, bounds=box, limit=100),
            _Query(target, bounds=box, window=(2000, 9000), limit=3),
            _Query(target, extra={"scene_id": "a"}, limit=100),
        ]
        for query in queries:
            assert doomed_set.isdisjoint(_check(harness, query))
        survivors = {_nid(i) for i in ids} - doomed_set
        assert set(_check(harness, queries[0])) == survivors

        # Inserting after deletes keeps working (new ids, old ones stay gone).
        fresh = [_nid(i) for i in harness.insert_batch(states[:6])]
        for query in queries:
            assert doomed_set.isdisjoint(_check(harness, query))
        assert set(_check(harness, queries[0])) == survivors | set(fresh)

        # Time-range deletes (what retention and consolidation use underneath).
        live = {p.id: p.payload["timestamp_ms"] for p in harness.stored()}
        in_range = {point_id for point_id, ts in live.items() if 3000 <= ts < 6000}
        assert in_range
        removed = harness.client.store.delete_points_in_time_range(_DATA, 3000, 6000)
        assert removed == len(in_range)
        for query in queries:
            assert in_range.isdisjoint(_check(harness, query))
        assert set(_check(harness, queries[0])) == set(live) - in_range


# ---------------------------------------------------------------------------
# A.3  Deterministic edge cases on a fixed world, default configuration
# ---------------------------------------------------------------------------

W_EPOCH = 5000
W_BASE = 100_000  # first timestamp; the world spans epochs 20..29
_BOX = {"x_min": 0.25, "x_max": 0.75, "y_min": 0.25, "y_max": 0.75, "z_min": 0.25, "z_max": 0.75}
_TARGET = [0.4, -0.1, 0.8, 0.3]


def _world_states() -> tuple[list[WorldState], dict[str, int]]:
    positions: list[tuple[str, tuple[float, float, float]]] = []
    for i, axis in enumerate("xyz"):
        for side, on, off in (("min", 0.25, 0.2499), ("max", 0.75, 0.7501)):
            inside = [0.5, 0.5, 0.5]
            inside[i] = on
            outside = [0.5, 0.5, 0.5]
            outside[i] = off
            positions.append((f"face_{axis}_{side}", tuple(inside)))
            positions.append((f"out_{axis}_{side}", tuple(outside)))
    positions.append(("corner_min", (0.25, 0.25, 0.25)))
    positions.append(("corner_max", (0.75, 0.75, 0.75)))
    positions.append(("origin", (0.0, 0.0, 0.0)))
    positions.append(("far", (1.0, 1.0, 1.0)))
    # Three states at one identical position.
    positions.extend((f"dup{i}", (0.4, 0.6, 0.5)) for i in range(3))
    # Thirty states inside a single cell of the default order-4 grid.
    positions.extend(
        (f"dense{i}", (0.9 + 0.001 * i, 0.1 + 0.001 * (i % 5), 0.9)) for i in range(30)
    )
    # Scattered filler.
    rng = np.random.default_rng(7)
    positions.extend(
        (f"fill{i}", tuple(round(float(v), 3) for v in rng.uniform(0, 1, size=3)))
        for i in range(20)
    )

    states: list[WorldState] = []
    index: dict[str, int] = {}
    for i, (tag, (x, y, z)) in enumerate(positions):
        index[tag] = i
        states.append(
            WorldState(
                x=x,
                y=y,
                z=z,
                # 700 ms apart: seven or eight states per 5 s epoch, and i == 50
                # lands exactly on an epoch boundary (135_000).
                timestamp_ms=W_BASE + 700 * i,
                vector=[round(float(v), 3) for v in rng.uniform(-1, 1, size=4)],
                scene_id=["", "kitchen", "hall", "lab"][i % 4],
                scale_level=_SCALES[i % 3],
                confidence=[0.0, 0.25, 0.5, 0.75, 1.0][i % 5],
                metadata={"tag": tag, "i": i},
            )
        )
    return states, index


class _World:
    def __init__(self, harness: _Harness) -> None:
        self.harness = harness
        self.states, self.index = _world_states()
        self.ids = [_nid(i) for i in harness.insert_batch(self.states)]

    def id(self, tag: str) -> str:
        return self.ids[self.index[tag]]

    def tags(self, returned: list[str]) -> set[str]:
        by_id = {
            point_id: state.metadata["tag"]
            for point_id, state in zip(self.ids, self.states, strict=True)
        }
        return {by_id[point_id] for point_id in returned}

    def check(self, **kwargs: Any) -> list[str]:
        kwargs.setdefault("limit", len(self.states) + 10)
        return _check(self.harness, _Query(kwargs.pop("vector", _TARGET), **kwargs))

    def where(self, predicate) -> set[str]:
        return {
            point_id
            for point_id, state in zip(self.ids, self.states, strict=True)
            if predicate(state)
        }


@pytest.fixture(scope="module", params=KINDS)
def world(request):
    """A fixed data set in a default-configuration client (read-only tests)."""
    with _harness(request.param, vector_size=4, epoch_size_ms=W_EPOCH) as harness:
        yield _World(harness)


def test_unfiltered_query_returns_everything(world):
    assert set(world.check()) == set(world.ids)
    assert len(world.check(limit=7)) == 7


def test_query_returns_the_states_of_query_scored(world):
    for query in (
        _Query(_TARGET, limit=9),
        _Query(_TARGET, bounds=_BOX, window=(W_BASE, W_BASE + 30_000), limit=9),
    ):
        scored = world.harness.query_scored(query)
        plain = world.harness.query(query)
        assert [s.id for s in plain] == [hit.state.id for hit in scored]
        assert plain == [hit.state for hit in scored]


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("side", ["min", "max"])
def test_points_exactly_on_a_box_face_are_included(world, axis, side):
    returned = set(world.check(bounds=_BOX))
    assert world.id(f"face_{axis}_{side}") in returned
    assert world.id(f"out_{axis}_{side}") not in returned
    assert {world.id("corner_min"), world.id("corner_max")} <= returned
    assert world.id("origin") not in returned

    # A slab whose only stated face is the one under test.
    value = _BOX[f"{axis}_{side}"]
    slab = world.check(bounds={f"{axis}_{side}": value})
    compare = (lambda v: v >= value) if side == "min" else (lambda v: v <= value)
    assert set(slab) == world.where(lambda s: compare(getattr(s, axis)))


def test_points_exactly_on_both_window_ends_are_included(world):
    start = world.states[10].timestamp_ms
    end = world.states[20].timestamp_ms
    assert set(world.check(window=(start, end))) == set(world.ids[10:21])
    assert set(world.check(window=(start + 1, end - 1))) == set(world.ids[11:20])
    assert world.check(window=(start, start)) == [world.ids[10]]
    assert world.check(window=(start + 1, start + 2)) == []
    # Single-epoch windows also narrow the Hilbert cover in t.
    assert set(world.check(window=(start, start + 700), bounds={})) == set(world.ids[10:12])


def test_window_ends_on_epoch_boundaries(world):
    boundary = 135_000  # start of epoch 27; state 50 sits exactly on it
    assert world.states[50].timestamp_ms == boundary
    whole = {"x_min": 0.0, "x_max": 1.0}
    assert world.ids[50] in world.check(window=(boundary, boundary), bounds=whole)
    assert world.ids[50] in world.check(window=(boundary - W_EPOCH, boundary), bounds=whole)
    assert world.ids[50] not in world.check(window=(boundary - W_EPOCH, boundary - 1), bounds=whole)
    epoch = world.check(window=(boundary, boundary + W_EPOCH - 1), bounds=whole)
    assert set(epoch) == world.where(lambda s: s.timestamp_ms // W_EPOCH == 27)


def test_zero_volume_box_on_a_point_returns_the_points_there(world):
    point = {"x_min": 0.4, "x_max": 0.4, "y_min": 0.6, "y_max": 0.6, "z_min": 0.5, "z_max": 0.5}
    assert set(world.check(bounds=point)) == {world.id(f"dup{i}") for i in range(3)}
    assert len(world.check(bounds=point, limit=2)) == 2
    for corner, value in (("origin", 0.0), ("far", 1.0)):
        box = {f"{axis}_{side}": value for axis in "xyz" for side in ("min", "max")}
        assert world.check(bounds=box) == [world.id(corner)]


def test_identical_positions_are_all_returned_and_ranked(world):
    point = {"x_min": 0.4, "x_max": 0.4, "y_min": 0.6, "y_max": 0.6, "z_min": 0.5, "z_max": 0.5}
    hits = world.harness.query_scored(_Query(_TARGET, bounds=point, limit=3))
    scores = [hit.score for hit in hits]
    assert all(a >= b or _scores_close(a, b) for a, b in zip(scores, scores[1:], strict=False))
    assert {(hit.state.x, hit.state.y, hit.state.z) for hit in hits} == {(0.4, 0.6, 0.5)}
    assert len({hit.state.id for hit in hits}) == 3


def test_box_that_contains_nothing_returns_nothing(world):
    empty = {
        "x_min": 0.01,
        "x_max": 0.02,
        "y_min": 0.97,
        "y_max": 0.98,
        "z_min": 0.01,
        "z_max": 0.02,
    }
    assert world.check(bounds=empty) == []
    assert world.check(bounds=empty, window=(W_BASE, W_BASE + 100), min_confidence=0.5) == []


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_inverted_box_returns_nothing_without_raising(world, axis):
    inverted = dict(_BOX)
    inverted[f"{axis}_min"], inverted[f"{axis}_max"] = 0.75, 0.25
    assert world.check(bounds=inverted) == []
    assert world.check(bounds={f"{axis}_min": 0.6, f"{axis}_max": 0.4}) == []
    assert world.check(bounds=inverted, window=(W_BASE, W_BASE + 1000), limit=3) == []


def test_inverted_window_returns_nothing_without_raising(world):
    assert world.check(window=(W_BASE + 5000, W_BASE)) == []
    assert world.check(window=(W_BASE + 5000, W_BASE), bounds=_BOX) == []
    assert world.check(window=(W_BASE + 1, W_BASE)) == []


@pytest.mark.parametrize(
    "bounds",
    [
        {},
        {"x_min": 0.5},
        {"y_max": 0.3},
        {"z_min": 0.5, "z_max": 0.5},
        {"x_max": 0.25, "z_min": 0.25},
        {"x_min": 0.9, "y_max": 0.2, "z_min": 0.9},
    ],
    ids=lambda b: ",".join(b) or "empty-dict",
)
def test_missing_bound_keys_default_to_the_unit_cube(world, bounds):
    returned = set(world.check(bounds=bounds))

    def inside(state: WorldState) -> bool:
        return all(
            bounds.get(f"{axis}_min", 0.0) <= getattr(state, axis) <= bounds.get(f"{axis}_max", 1.0)
            for axis in "xyz"
        )

    assert returned == world.where(inside)
    if not bounds:
        assert returned == set(world.ids)


@pytest.mark.parametrize(
    ("threshold", "kept"),
    [
        (0.0, {0.0, 0.25, 0.5, 0.75, 1.0}),
        (0.5, {0.5, 0.75, 1.0}),  # a confidence equal to the threshold is kept
        (0.5000001, {0.75, 1.0}),
        (1.0, {1.0}),
        (1.0000001, set()),
        (1.5, set()),  # out of range: nothing, and no exception
    ],
)
def test_min_confidence_boundaries(world, threshold, kept):
    expected = world.where(lambda s: s.confidence in kept)
    assert set(world.check(min_confidence=threshold)) == expected
    boxed = world.check(min_confidence=threshold, bounds=_BOX)
    assert set(boxed) == expected & set(world.check(bounds=_BOX))


@pytest.mark.parametrize(
    ("extra", "predicate"),
    [
        ({"scene_id": "kitchen"}, lambda s: s.scene_id == "kitchen"),
        ({"scene_id": ""}, lambda s: s.scene_id == ""),
        ({"scene_id": "nowhere"}, lambda s: False),
        ({"scene_id": ["kitchen", "lab"]}, lambda s: s.scene_id in ("kitchen", "lab")),
        ({"scene_id": ("hall",)}, lambda s: s.scene_id == "hall"),
        ({"scene_id": {"hall", "nowhere"}}, lambda s: s.scene_id == "hall"),
        ({"scale_level": "frame"}, lambda s: s.scale_level == "frame"),
        ({"scale_level": ["patch", "sequence"]}, lambda s: s.scale_level != "frame"),
        (
            {"scene_id": ["kitchen", "hall"], "scale_level": "patch"},
            lambda s: s.scene_id in ("kitchen", "hall") and s.scale_level == "patch",
        ),
    ],
    ids=lambda value: repr(value) if isinstance(value, dict) else "",
)
def test_label_filters(world, extra, predicate):
    assert set(world.check(extra=extra)) == world.where(predicate)
    boxed = world.check(extra=extra, bounds=_BOX, min_confidence=0.25)
    assert set(boxed) == world.where(
        lambda s: (
            predicate(s)
            and s.confidence >= 0.25
            and all(0.25 <= getattr(s, axis) <= 0.75 for axis in "xyz")
        )
    )


def test_extra_predicate_on_a_ranged_key_narrows_the_range(world):
    ts = world.states[12].timestamp_ms
    window = (world.states[10].timestamp_ms, world.states[20].timestamp_ms)
    assert world.check(window=window, extra={"timestamp_ms": ts}) == [world.ids[12]]
    outside = world.states[30].timestamp_ms
    assert world.check(window=window, extra={"timestamp_ms": outside}) == []
    both = world.check(window=window, extra={"timestamp_ms": [ts, outside]})
    assert both == [world.ids[12]]


def test_same_key_extra_predicate_narrows_before_top_k(world):
    """With limit=1 and only a window there is no overfetch, so the window
    must reach the backend together with the same-key predicate: a better
    match listed in the predicate but outside the window must not win."""
    window = (world.states[10].timestamp_ms, world.states[20].timestamp_ms)

    def score(i: int) -> float:
        return _ref_score("cosine", _TARGET, world.states[i].vector)

    inside = min(range(10, 21), key=score)
    outside = [
        i
        for i in range(len(world.states))
        if not 10 <= i <= 20 and score(i) > score(inside) + _score_slack(score(i), score(inside))
    ]
    assert outside
    extra = {"timestamp_ms": [world.states[i].timestamp_ms for i in [inside, *outside]]}
    assert world.check(window=window, extra=extra, limit=1) == [world.ids[inside]]


# The cover's overlap padding only ever adds candidate cells, so it must not
# change any result (None: the client's default of 1.2).
_OVERLAPS = [None, 1.0, 3.0]


@pytest.mark.parametrize("overlap", _OVERLAPS)
def test_many_points_in_one_hilbert_cell(world, overlap):
    dense = {world.id(f"dense{i}") for i in range(30)}
    cell = {"x_min": 0.9, "x_max": 0.93, "y_min": 0.1, "y_max": 0.11, "z_min": 0.9, "z_max": 0.9}
    assert set(world.check(bounds=cell, overlap_factor=overlap)) == dense
    # Half of the cell: the cover holds more false positives than the
    # overfetch budget, yet the exact top-k must come back.
    half = dict(cell, x_max=0.9145)
    expected = {world.id(f"dense{i}") for i in range(15)}
    assert set(world.check(bounds=half, overlap_factor=overlap)) == expected
    for limit in (1, 2, 4):
        assert set(world.check(bounds=half, limit=limit, overlap_factor=overlap)) <= expected
    sliver = dict(cell, x_min=0.9289, x_max=0.9291)
    assert world.check(bounds=sliver, limit=1, overlap_factor=overlap) == [world.id("dense29")]


@pytest.mark.parametrize("overlap", _OVERLAPS)
def test_multi_epoch_window_with_a_box(world, overlap):
    # Epochs 21..26 (six epochs); the box takes the dense cell out.
    window = (21 * W_EPOCH + 1, 27 * W_EPOCH - 1)
    wide = {"x_min": 0.0, "x_max": 0.89}
    expected = world.where(lambda s: window[0] <= s.timestamp_ms <= window[1] and s.x <= 0.89)
    assert expected
    assert set(world.check(window=window, bounds=wide, overlap_factor=overlap)) == expected
    assert len(world.check(window=window, bounds=wide, limit=5, overlap_factor=overlap)) == 5
    assert set(world.check(window=window, overlap_factor=overlap)) == world.where(
        lambda s: window[0] <= s.timestamp_ms <= window[1]
    )
    # The same box in a single-epoch window (the cover is narrowed in t).
    one = (24 * W_EPOCH, 25 * W_EPOCH - 1)
    assert set(world.check(window=one, bounds=wide, overlap_factor=overlap)) == world.where(
        lambda s: one[0] <= s.timestamp_ms <= one[1] and s.x <= 0.89
    )


def test_epoch_ids_on_the_world(world):
    assert world.check(epoch_ids=set()) == []
    assert world.check(epoch_ids=set(), bounds=_BOX, window=(W_BASE, W_BASE + 9000)) == []
    for epochs in ({20}, {22, 23}, {20, 21, 22, 23, 24, 25, 26, 27, 28, 29}, {21, 25, 28}, {3}):
        returned = world.check(epoch_ids=epochs)
        assert set(returned) == world.where(
            lambda s, wanted=epochs: s.timestamp_ms // W_EPOCH in wanted
        )
        for limit in (1, 3):
            world.check(epoch_ids=epochs, limit=limit)
            world.check(epoch_ids=epochs, limit=limit, bounds={"x_max": 0.89})


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("distance", DISTANCES)
def test_queries_before_any_insert_return_nothing(kind, distance):
    with _harness(kind, vector_size=3, distance=distance) as harness:
        target = [1.0, 0.0, 0.5]
        for query in (
            _Query(target),
            _Query(target, bounds=_BOX),
            _Query(target, window=(0, 10_000)),
            _Query(target, bounds=_BOX, window=(0, 10_000), min_confidence=0.5),
            _Query(target, extra={"scene_id": "a"}),
            _Query(target, epoch_ids={0, 1}),
            _Query(target, epoch_ids=set()),
        ):
            assert harness.query_scored(query) == []
            assert harness.query(query) == []
        assert harness.stored() == []


# ---------------------------------------------------------------------------
# A.3  adaptive=True must not change results
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_adaptive_resolution_does_not_change_results(kind):
    rng = np.random.default_rng(21)
    # Sixty states in one cell of the order-2 grid (hot: the threshold is 50)
    # and thirty scattered ones.
    hot = [(0.30 + 0.001 * i, 0.33 + 0.0005 * i, 0.36 - 0.001 * (i % 7)) for i in range(60)]
    cold = [tuple(round(float(v), 3) for v in rng.uniform(0, 1, size=3)) for _ in range(30)]
    states = [
        WorldState(
            x=x,
            y=y,
            z=z,
            timestamp_ms=1000 + 150 * i,
            vector=[round(float(v), 3) for v in rng.uniform(-1, 1, size=4)],
            scene_id="ab"[i % 2],
            confidence=[0.2, 0.6, 1.0][i % 3],
        )
        for i, (x, y, z) in enumerate([*hot, *cold])
    ]
    target = [0.1, 0.9, -0.4, 0.2]
    queries = [
        _Query(target, bounds={"x_min": 0.3, "x_max": 0.33, "y_min": 0.3, "y_max": 0.4}, limit=200),
        _Query(target, bounds={"x_min": 0.3, "x_max": 0.33, "y_min": 0.3, "y_max": 0.4}, limit=5),
        _Query(
            target,
            bounds={"x_min": 0.25, "x_max": 0.4, "y_min": 0.3, "y_max": 0.37, "z_min": 0.3},
            window=(1000, 4999),
            limit=200,
        ),
        _Query(
            target,
            bounds={"x_min": 0.31, "x_max": 0.35, "y_min": 0.33, "y_max": 0.36},
            window=(5000, 12_000),
            min_confidence=0.6,
            limit=7,
        ),
        _Query(target, bounds={"x_min": 0.0, "x_max": 1.0}, limit=200),
        _Query(target, bounds={"x_min": 0.5}, extra={"scene_id": "a"}, limit=200),
        _Query(
            target, bounds={"x_min": 0.33, "x_max": 0.33, "y_min": 0.345, "y_max": 0.345}, limit=9
        ),
        _Query(target, limit=12),
    ]
    with (
        _harness(kind, vector_size=4, resolutions=[2, 4], adaptive=True) as adaptive,
        _harness(kind, vector_size=4, resolutions=[2, 4], adaptive=False) as plain,
    ):
        adaptive.insert_batch(states[:45])
        for state in states[45:]:
            adaptive.insert(state)
        plain.insert_batch(states)
        assert adaptive.client.density_stats.hot_cells >= 1
        for query in queries:
            got = [adaptive.order.index(i) for i in _check(adaptive, query)]
            want = [plain.order.index(i) for i in _check(plain, query)]
            assert got == want
        assert len(_check(adaptive, queries[0])) == 31


# ---------------------------------------------------------------------------
# A.4  insert vs insert_batch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@settings(max_examples=15, deadline=None, print_blob=True)
@given(data=st.data())
def test_insert_and_insert_batch_give_the_same_query_results(kind, data):
    states = data.draw(_states())
    distance = data.draw(st.sampled_from(DISTANCES))
    queries = []
    for _ in range(3):
        query = _Query(vector=data.draw(_vector), limit=len(states) + 2)
        if data.draw(st.booleans()):
            query.bounds = data.draw(_boxes(states))
        if data.draw(st.booleans()):
            query.window = data.draw(_windows(states))
        if data.draw(st.booleans()):
            query.extra = data.draw(_labels())
        queries.append(query)
    options = {
        "vector_size": DIM,
        "distance": distance,
        "epoch_size_ms": EPOCH_MS,
        "resolutions": [2],
    }
    with _harness(kind, **options) as single, _harness(kind, **options) as batch:
        for state in states:
            single.insert(state)
        batch.insert_batch(states)
        for query in queries:
            one = single.query_scored(query)
            many = batch.query_scored(query)
            _check(single, query)
            _check(batch, query)
            assert {single.order.index(_nid(h.state.id)) for h in one} == {
                batch.order.index(_nid(h.state.id)) for h in many
            }
            assert [h.score for h in one] == _approx_score([h.score for h in many])
            # Top-k too: the same scores come back for a smaller limit.
            small = _Query(**{**query.__dict__, "limit": 2})
            assert [h.score for h in single.query_scored(small)] == _approx_score(
                [h.score for h in batch.query_scored(small)]
            )


def test_one_by_one_inserts_match_the_batch_world(world):
    """Deterministic twin of the property above on the default configuration:
    the fixed world inserted state by state answers every query like the
    batch-inserted one, causal links included."""
    queries = [
        _Query(_TARGET, limit=7),
        _Query(_TARGET, bounds=_BOX, limit=100),
        _Query(_TARGET, bounds=_BOX, limit=3),
        _Query(_TARGET, window=(W_BASE + 7000, W_BASE + 7000 + W_EPOCH - 1 - 2000), bounds={}),
        _Query(_TARGET, window=(24 * W_EPOCH, 25 * W_EPOCH - 1), bounds={"x_max": 0.89}, limit=4),
        _Query(_TARGET, window=(21 * W_EPOCH + 1, 27 * W_EPOCH - 1), bounds=_BOX, limit=100),
        _Query(_TARGET, min_confidence=0.75, extra={"scene_id": ["kitchen", "lab"]}, limit=100),
        _Query(_TARGET, epoch_ids={21, 25, 28}, limit=3),
        _Query(_TARGET, epoch_ids={22, 23}, bounds={"y_min": 0.2}, limit=100),
    ]
    batch = world.harness
    with _harness(batch.kind, vector_size=4, epoch_size_ms=W_EPOCH) as single:
        for state in world.states:
            single.insert(state)
        _assert_stored_is_what_was_inserted(single)

        def links(harness: _Harness, query: _Query) -> list[tuple]:
            position = {point_id: i for i, point_id in enumerate(harness.order)}
            position[None] = None
            return [
                (
                    position[_nid(hit.state.id)],
                    position[_link(hit.state.prev_state_id)],
                    position[_link(hit.state.next_state_id)],
                )
                for hit in harness.query_scored(query)
            ]

        for query in queries:
            got = [single.order.index(i) for i in _check(single, query)]
            want = [batch.order.index(i) for i in _check(batch, query)]
            assert got == want
            assert links(single, query) == links(batch, query)
