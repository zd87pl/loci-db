"""LocalLociClient — full Loci with zero external dependencies.

Uses the in-memory backend instead of Qdrant.  Identical API surface
to :class:`LociClient`, so code that works with LocalLociClient
works with the real client by swapping the constructor.

Storage layout (bounded collection set): raw points live in one
``{prefix}loci_data`` collection and consolidated summaries in one
``{prefix}loci_summary`` collection.  Epochs are a purely logical
concept — the unit of consolidation granularity and of Hilbert
t-normalisation — never a collection.

Use cases:
- Tests without Docker
- Benchmarks that isolate Loci's indexing overhead
- Demos and prototyping
- CI environments
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loci.backends.memory import MemoryStore
from loci.payload_filters import extra_filter_to_memory
from loci.retrieval.predict import PredictRetrieveResult
from loci.schema import ScoredWorldState, WorldState
from loci.spatial.adaptive import AdaptiveResolution
from loci.spatial.filtering import exact_payload_match, exact_payload_ranges
from loci.spatial.hilbert import HilbertIndex, SpatialBounds
from loci.spatial.query_plan import bounds_for_epoch, choose_query_resolution
from loci.temporal.anchors import (
    AnchorMemory,
    AnchorPolicy,
    ConsolidationReport,
    NoveltyResult,
)
from loci.temporal.consolidation import (
    ConsolidationPolicy,
    coarse_id,
    coarse_time_range,
    consolidate_states,
    data_collection_name,
    fold_cutoff_ms,
    summary_collection_name,
)
from loci.temporal.decay import DEFAULT_DECAY_LAMBDA, apply_decay
from loci.temporal.diff import (
    ReduceMode,
    SpatialDiffResult,
    TimeSpec,
    WindowBatch,
    compute_spatial_diff,
    concat_window_batches,
    normalize_region,
    normalize_time_window,
    validate_diff_params,
)
from loci.temporal.retention import RetentionManager, RetentionPolicy
from loci.temporal.sharding import epoch_id

if TYPE_CHECKING:
    from loci.sync.merkle import ConflictKeyMode, HilbertMerkleTree, SyncDelta, SyncDirection

logger = logging.getLogger(__name__)

_EXACT_FILTER_OVERFETCH = 3
# Payload fields that receive exact range conditions before backend top-k
# selection (indexed on both collections, mirroring the Qdrant clients).
_EXACT_RANGE_FIELDS = ("x", "y", "z", "confidence")


@dataclass
class QueryStats:
    """Statistics from a single query execution.

    Attributes:
        shards_searched: Number of collections searched (data and/or summary).
        total_candidates: Points that passed payload filters before ANN.
        hilbert_ids_in_filter: Size of the Hilbert MatchAny set (0 if no spatial filter).
        decay_applied: Whether temporal decay re-ranking was applied.
        elapsed_ms: Wall-clock time for the query in milliseconds.
    """

    shards_searched: int = 0
    total_candidates: int = 0
    hilbert_ids_in_filter: int = 0
    decay_applied: bool = False
    elapsed_ms: float = 0.0


class LocalLociClient:
    """Full Loci client backed by an in-memory store.

    API-compatible with :class:`LociClient`.  No Qdrant required.

    Args:
        epoch_size_ms: Width of each logical temporal epoch in milliseconds.
        spatial_resolution: Hilbert curve resolution order used as the
            default (coarsest) query resolution. Ignored when an explicit
            ``resolutions`` list is provided — ``resolutions`` wins.
        vector_size: Dimensionality of embedding vectors.
        decay_lambda: Temporal decay rate (per ms; defaults to a one-hour
            half-life).
        distance: Distance metric — ``"cosine"``, ``"dot"``, or ``"euclidean"``.
        retention_policy: Optional policy that purges expired raw points
            from the data collection (cutoff-based; never touches the
            summary collection).
        consolidation_policy: Optional policy that summarises raw epochs
            leaving the raw window into the ``loci_summary`` collection,
            then deletes their raw points (episodic-to-semantic memory
            aging).  Works standalone or combined with ``retention_policy``;
            when both are set, consolidation runs first on each maintenance
            pass and retention's purge applies to whatever raw points
            remain.  Summaries are never purged or re-consolidated by
            retention.  Note: a retention policy tighter than the raw
            window (fewer than ``raw_window_epochs + 1`` epochs retained)
            purges raw points before consolidation can fold them.
        anchor_policy: Optional policy enabling an online two-tier
            :class:`~loci.temporal.anchors.AnchorMemory` alongside the raw
            store.  When configured, ``insert()`` and ``insert_batch()``
            observe inserted states (in ascending ``timestamp_ms`` order for
            batches); raw store, retention, and epoch-consolidation behaviour
            are unchanged.
    """

    def __init__(
        self,
        epoch_size_ms: int = 5000,
        spatial_resolution: int = 4,
        vector_size: int = 512,
        decay_lambda: float = DEFAULT_DECAY_LAMBDA,
        distance: str = "cosine",
        adaptive: bool = False,
        resolutions: list[int] | None = None,
        retention_policy: RetentionPolicy | None = None,
        consolidation_policy: ConsolidationPolicy | None = None,
        collection_prefix: str = "",
        anchor_policy: AnchorPolicy | None = None,
    ) -> None:
        if epoch_size_ms <= 0:
            raise ValueError(f"epoch_size_ms must be positive, got {epoch_size_ms}")
        if distance not in {"cosine", "dot", "euclidean"}:
            raise ValueError("distance must be one of ['cosine', 'dot', 'euclidean']")
        self._store = MemoryStore()
        self._epoch_size_ms = epoch_size_ms
        self._spatial_resolution = spatial_resolution
        self._vector_size = vector_size
        self._decay_lambda = decay_lambda
        self._distance = distance
        self._collection_prefix = collection_prefix
        self._data_collection = data_collection_name(collection_prefix)
        self._summary_collection = summary_collection_name(collection_prefix)
        self._data_ready = False
        self._summary_ready = False
        self._last_query_stats: QueryStats | None = None
        # Frontier of time this store has seen; maintenance clocks off
        # max(wall clock, frontier) so future-dated streams still age out.
        self._newest_timestamp_ms = 0
        # Explicit resolutions win; otherwise spatial_resolution becomes the
        # coarsest (default) query resolution alongside the finer defaults.
        self._hilbert = HilbertIndex(
            resolutions=resolutions
            if resolutions is not None
            else sorted({spatial_resolution, 8, 12})
        )
        self._adaptive = (
            AdaptiveResolution(
                base_order=self._hilbert.resolutions[0],
                max_order=max(self._hilbert.resolutions),
                density_threshold=50,
            )
            if adaptive
            else None
        )
        self._retention_policy = retention_policy
        self._retention = (
            RetentionManager(policy=retention_policy, epoch_size_ms=self._epoch_size_ms)
            if retention_policy is not None
            else None
        )
        self._consolidation_policy = consolidation_policy
        self._consolidation_lock = threading.Lock()
        self._consolidation_checked_cutoff = 0
        self._min_inserted_since_check = float("inf")
        self._anchor_policy = anchor_policy
        self._anchors = AnchorMemory(anchor_policy) if anchor_policy is not None else None

    @property
    def anchor_memory(self) -> AnchorMemory | None:
        """Return the online spatial anchor memory, or None if not configured."""
        return self._anchors

    @property
    def density_stats(self):
        """Return adaptive resolution density stats, or None if not enabled."""
        return self._adaptive.stats() if self._adaptive is not None else None

    @property
    def last_query_stats(self) -> QueryStats | None:
        """Statistics from the most recent query() call."""
        return self._last_query_stats

    @property
    def store(self) -> MemoryStore:
        """Direct access to the underlying memory store (for introspection)."""
        return self._store

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def _ensure_data_collection(self) -> None:
        if self._data_ready:
            return
        self._create_collection(self._data_collection, hilbert_indices=True)
        self._data_ready = True

    def _ensure_summary_collection(self) -> None:
        if self._summary_ready:
            return
        # Summaries carry no Hilbert payload; spatial queries reach them
        # via the exact x/y/z range conditions (plus the final post-check).
        self._create_collection(self._summary_collection, hilbert_indices=False)
        self._summary_ready = True

    def _create_collection(self, name: str, *, hilbert_indices: bool) -> None:
        self._store.create_collection(name, self._vector_size, self._distance)
        if hilbert_indices:
            for r in self._hilbert.resolutions:
                self._store.create_payload_index(name, f"hilbert_r{r}")
        self._store.create_payload_index(name, "timestamp_ms")
        self._store.create_payload_index(name, "scale_level")
        self._store.create_payload_index(name, "scene_id")
        for field in _EXACT_RANGE_FIELDS:
            self._store.create_payload_index(name, field)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def insert(self, state: WorldState) -> str:
        """Insert a single WorldState. Input is not mutated."""
        self._validate_vector(state.vector)
        point_id = str(uuid.uuid4())

        ep = epoch_id(state.timestamp_ms, self._epoch_size_ms)
        self._ensure_data_collection()

        t_norm = self._normalise_time(state.timestamp_ms, ep)
        hilbert_ids = self._hilbert.encode(state.x, state.y, state.z, t_norm)

        if self._adaptive is not None:
            self._adaptive.record(state.x, state.y, state.z, t_norm)

        payload = _state_to_payload(state, hilbert_ids)

        # Causal linking
        predecessor = self._find_latest_predecessor(state.scene_id, state.timestamp_ms)
        if predecessor is not None:
            payload["prev_state_id"] = predecessor
            self._store.set_payload(self._data_collection, predecessor, {"next_state_id": point_id})

        self._store.upsert(
            self._data_collection,
            [{"id": point_id, "vector": state.vector, "payload": payload}],
        )
        self._newest_timestamp_ms = max(self._newest_timestamp_ms, state.timestamp_ms)
        if state.timestamp_ms < self._min_inserted_since_check:
            self._min_inserted_since_check = state.timestamp_ms
        self._maybe_purge()
        if self._anchors is not None:
            self._anchors.observe(state)
        return point_id

    def insert_batch(self, states: list[WorldState]) -> list[str]:
        """Insert a batch with intra-batch causal linking. Input is not mutated."""
        for state in states:
            self._validate_vector(state.vector)
        self._ensure_data_collection()

        id_by_index: dict[int, str] = {}
        scene_chains: dict[str, str] = {}
        points: list[dict] = []

        indexed = sorted(enumerate(states), key=lambda it: (it[1].scene_id, it[1].timestamp_ms))

        for orig_idx, state in indexed:
            point_id = str(uuid.uuid4())
            id_by_index[orig_idx] = point_id

            ep = epoch_id(state.timestamp_ms, self._epoch_size_ms)
            t_norm = self._normalise_time(state.timestamp_ms, ep)
            hilbert_ids = self._hilbert.encode(state.x, state.y, state.z, t_norm)
            if self._adaptive is not None:
                self._adaptive.record(state.x, state.y, state.z, t_norm)

            payload = _state_to_payload(state, hilbert_ids)

            # Causal link within the batch; the first state per scene links to
            # the latest predecessor already in the store (matching the
            # sequential-insert behaviour).
            if state.scene_id:
                if state.scene_id in scene_chains:
                    prev_id: str | None = scene_chains[state.scene_id]
                else:
                    prev_id = self._find_latest_predecessor(state.scene_id, state.timestamp_ms)
                if prev_id is not None:
                    payload["prev_state_id"] = prev_id
                scene_chains[state.scene_id] = point_id

            points.append({"id": point_id, "vector": state.vector, "payload": payload})

        # Intra-batch predecessors get next_state_id in the upsert payload.
        # Only a predecessor already in the store needs a later patch.
        by_id = {point["id"]: point for point in points}
        external_links: list[tuple[str, str]] = []
        for point in points:
            prev_id = point["payload"].get("prev_state_id")
            if not prev_id:
                continue
            target = by_id.get(prev_id)
            if target is not None:
                target["payload"]["next_state_id"] = point["id"]
            else:
                external_links.append((prev_id, point["id"]))

        self._store.upsert(self._data_collection, points)

        for prev_id, next_id in external_links:
            self._store.set_payload(self._data_collection, prev_id, {"next_state_id": next_id})

        if states:
            self._newest_timestamp_ms = max(
                self._newest_timestamp_ms, max(s.timestamp_ms for s in states)
            )
            oldest = min(s.timestamp_ms for s in states)
            if oldest < self._min_inserted_since_check:
                self._min_inserted_since_check = oldest
        self._maybe_purge()
        if self._anchors is not None:
            for state in sorted(states, key=lambda s: s.timestamp_ms):
                self._anchors.observe(state)
        return [id_by_index[i] for i in range(len(states))]

    def consolidate_anchors(self, *, now_ms: int | None = None) -> ConsolidationReport:
        """Run a full two-tier consolidation cycle on :attr:`anchor_memory`.

        Raises:
            ValueError: If ``anchor_policy`` is not configured on this client.
        """
        if self._anchors is None:
            raise ValueError("anchor_policy is not configured on this LocalLociClient")
        return self._anchors.consolidate(now_ms=now_ms)

    def anchor_novelty(self, state: WorldState, *, now_ms: int | None = None) -> NoveltyResult:
        """Score *state* for novelty against live anchors without mutating state.

        Raises:
            ValueError: If ``anchor_policy`` is not configured on this client.
        """
        if self._anchors is None:
            raise ValueError("anchor_policy is not configured on this LocalLociClient")
        return self._anchors.novelty(state, now_ms=now_ms)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def query(
        self,
        vector: list[float],
        spatial_bounds: dict | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
        *,
        _extra_payload_filter: dict | None = None,
        _epoch_ids: set[int] | None = None,
        overlap_factor: float = 1.2,
        min_confidence: float | None = None,
    ) -> list[WorldState]:
        """Search with Hilbert pre-filtering, timestamp filtering, and decay.

        After each call, inspect :attr:`last_query_stats` for diagnostics.
        """
        return [
            candidate.state
            for candidate in self.query_scored(
                vector,
                spatial_bounds,
                time_window_ms,
                limit,
                _extra_payload_filter=_extra_payload_filter,
                _epoch_ids=_epoch_ids,
                overlap_factor=overlap_factor,
                min_confidence=min_confidence,
            )
        ]

    def query_scored(
        self,
        vector: list[float],
        spatial_bounds: dict | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
        *,
        _extra_payload_filter: dict | None = None,
        _epoch_ids: set[int] | None = None,
        overlap_factor: float = 1.2,
        min_confidence: float | None = None,
    ) -> list[ScoredWorldState]:
        """Search and return scored results for downstream reranking.

        Runs ONE search over the ``loci_data`` collection with
        must-conditions [timestamp Range (when a window or epoch
        restriction is given), Hilbert MatchAny (when spatial bounds are
        given), exact x/y/z range (when spatial bounds are given),
        confidence range (when ``min_confidence`` is given)], PLUS one
        search over ``loci_summary`` (the same conditions minus the Hilbert
        MatchAny — summaries carry no Hilbert payload), then merges both
        result sets before the exact post-check and decay re-rank.
        Summaries are always searched with the same filter; when no
        summaries exist the extra search is a cheap in-process no-op.

        The exact ranges are part of the backend filter *before* top-k
        selection so a Hilbert cover holding more out-of-box points than
        the overfetch budget cannot starve the result of qualifying points.
        Store failures propagate (nothing is swallowed on the query path).

        Hilbert bucket selection: when the time window maps to a SINGLE
        epoch, the cover uses that epoch's normalised t-bounds (full
        4D selectivity).  When the window spans multiple epochs, or there
        is no window, the cover is computed with the full t range [0, 1]
        — spatial-only selectivity.  This is deliberate: Hilbert
        t-encoding is epoch-relative, so a multi-epoch t-cover is
        meaningless, and the timestamp Range condition carries the
        t-dimension instead.

        Scores follow the higher-is-better convention for every distance
        metric (the memory backend negates euclidean distances), so decay
        re-ranking, merging, and truncation behave identically across
        metrics and backends.
        """
        t_start = time.perf_counter()
        stats = QueryStats()

        # Exact x/y/z/confidence Range conditions for the backend filter.
        # The timestamp range is handled separately below because it is also
        # intersected with the epoch restriction's envelope.
        exact_ranges = exact_payload_ranges(spatial_bounds, time_window_ms, min_confidence)
        exact_ranges.pop("timestamp_ms", None)

        if _epoch_ids is not None and not _epoch_ids:
            # Explicit empty epoch restriction (funnel dead-end): no results.
            stats.elapsed_ms = (time.perf_counter() - t_start) * 1000
            self._last_query_stats = stats
            return []

        # Timestamp Range: intersection of the query window and the epoch
        # restriction's envelope (funnel narrowing).
        ts_lo, ts_hi = self._timestamp_range(time_window_ms, _epoch_ids)

        # Over-fetch whenever post-search filtering (spatial exact match,
        # min_confidence, epoch membership) or decay re-ranking can
        # reorder/drop hits, else truncation could evict the top-k.
        # MemoryStore.search is exact over the x/y/z/timestamp/confidence
        # ranges already in the filter, so those predicates cannot drop a
        # hit after top-k.  Decay reorders, and an epoch restriction is
        # stricter than the timestamp envelope, so those still over-fetch.
        needs_overfetch = _epoch_ids is not None or self._decay_lambda > 0
        fetch_limit = limit * _EXACT_FILTER_OVERFETCH if needs_overfetch else limit

        base_filter: dict = {}
        if ts_lo is not None:
            base_filter["timestamp_ms"] = {"gte": ts_lo, "lte": ts_hi}
        # Exact ranges and extra predicates are conjoined per key: a
        # same-key extra predicate narrows the range, never replaces it.
        for key, bounds in exact_ranges.items():
            _conjoin_filter(base_filter, key, bounds)
        for key, condition in extra_filter_to_memory(_extra_payload_filter).items():
            _conjoin_filter(base_filter, key, condition)

        all_results: list[dict] = []

        # --- Raw data search (Hilbert pre-filter + timestamp Range) ---
        data_filter = dict(base_filter)
        skip_data = False
        if spatial_bounds is not None and self._hilbert_cover_is_empty(
            spatial_bounds, time_window_ms, overlap_factor
        ):
            skip_data = True  # no bucket overlaps the requested region
        if not skip_data and self._store.collection_exists(self._data_collection):
            stats.shards_searched += 1
            hits = self._store.search(
                collection=self._data_collection,
                query_vector=vector,
                limit=fetch_limit,
                payload_filter=data_filter if data_filter else None,
            )
            stats.total_candidates += len(hits)
            all_results.extend(_hit_to_result(hit, summary=False) for hit in hits)

        # --- Summary search (no Hilbert condition) ---
        if self._store.collection_exists(self._summary_collection):
            stats.shards_searched += 1
            hits = self._store.search(
                collection=self._summary_collection,
                query_vector=vector,
                limit=fetch_limit,
                payload_filter=base_filter if base_filter else None,
            )
            stats.total_candidates += len(hits)
            all_results.extend(_hit_to_result(hit, summary=True) for hit in hits)

        if spatial_bounds is not None or time_window_ms is not None or min_confidence is not None:
            # Parse the box once, not once per hit.
            exact_bounds = (
                spatial_bounds
                if spatial_bounds is None or isinstance(spatial_bounds, SpatialBounds)
                else SpatialBounds.from_dict(spatial_bounds)
            )
            all_results = [
                r
                for r in all_results
                if exact_payload_match(
                    r["payload"],
                    spatial_bounds=exact_bounds,
                    time_window_ms=time_window_ms,
                    min_confidence=min_confidence,
                )
            ]
        if _epoch_ids is not None:
            allowed_coarse = self._allowed_coarse(_epoch_ids)
            all_results = [
                r for r in all_results if self._epoch_restriction_ok(r, _epoch_ids, allowed_coarse)
            ]

        # Decay and re-rank
        now_ms = int(time.time() * 1000)
        apply_decay(all_results, now_ms, self._decay_lambda, distance=self._distance)
        stats.decay_applied = self._decay_lambda > 0
        all_results = all_results[:limit]

        stats.elapsed_ms = (time.perf_counter() - t_start) * 1000
        self._last_query_stats = stats

        return [
            ScoredWorldState(
                state=_payload_to_state(r["payload"], r["id"], r["vector"]),
                score=float(r["score"]),
                decayed_score=float(r.get("decayed_score", r["score"])),
            )
            for r in all_results
        ]

    def predict_and_retrieve(
        self,
        context_vector: list[float],
        predictor_fn: Callable[[list[float]], list[float]],
        future_horizon_ms: int = 1000,
        limit: int = 5,
        current_position: tuple[float, float, float] | None = None,
        current_timestamp_ms: int | None = None,
        spatial_search_radius: float = 0.3,
        alpha: float = 0.7,
        return_prediction: bool = False,
        *,
        calibrator: Any = None,
        search_time_window_ms: tuple[int, int] | None = None,
    ) -> list[WorldState] | PredictRetrieveResult:
        """Predict-then-retrieve using the local backend.

        When ``current_position`` is provided, returns a full
        :class:`PredictRetrieveResult` with novelty scoring.  By default,
        retrieval searches stored history for analogs; pass
        ``search_time_window_ms`` to restrict it to an absolute timestamp range.
        """
        if current_position is not None or return_prediction:
            from loci.retrieval.predict import PredictThenRetrieve

            ptr = PredictThenRetrieve(self, calibrator=calibrator)
            return ptr.retrieve(
                context_vector=context_vector,
                predictor_fn=predictor_fn,
                future_horizon_ms=future_horizon_ms,
                current_position=current_position,
                current_timestamp_ms=current_timestamp_ms,
                spatial_search_radius=spatial_search_radius,
                limit=limit,
                alpha=alpha,
                return_prediction=return_prediction,
                search_time_window_ms=search_time_window_ms,
            )
        predicted = predictor_fn(context_vector)
        return self.query(
            vector=predicted,
            time_window_ms=search_time_window_ms,
            limit=limit,
        )

    def funnel_query(
        self,
        vector: list[float],
        spatial_bounds: dict | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
    ) -> list[WorldState]:
        """Multi-scale coarse-to-fine search across scale levels.

        Cascades from sequence → frame → patch, returning results at the
        finest scale that produced hits.

        Args:
            vector: Query embedding vector.
            spatial_bounds: Optional spatial bounding box.
            time_window_ms: Optional ``(start_ms, end_ms)`` time window.
            limit: Maximum number of results.

        Returns:
            List of :class:`WorldState` at the finest available scale.
        """
        from loci.retrieval.funnel import funnel_search

        return funnel_search(self, vector, spatial_bounds, time_window_ms, limit)

    def get_trajectory(
        self,
        state_id: str,
        steps_back: int = 10,
        steps_forward: int = 10,
    ) -> list[WorldState]:
        """Reconstruct a trajectory using scroll with scene_id filter.

        Scans the raw data collection only — summaries are naturally
        excluded by collection.
        """
        anchor = self._get_state_by_id(state_id)
        if anchor is None:
            return []
        if not anchor.scene_id:
            return [anchor]

        hits = self._scroll_all(
            collection=self._data_collection,
            payload_filter={"scene_id": anchor.scene_id},
            order_by="timestamp_ms",
        )
        all_states = [_payload_to_state(hit["payload"], hit["id"], hit["vector"]) for hit in hits]

        anchor_idx = None
        target = _normalize_id(state_id)
        for i, s in enumerate(all_states):
            if _normalize_id(s.id) == target:
                anchor_idx = i
                break

        if anchor_idx is None:
            return [anchor]

        start = max(0, anchor_idx - steps_back)
        end = min(len(all_states), anchor_idx + steps_forward + 1)
        return all_states[start:end]

    def get_causal_context(
        self,
        state_id: str,
        window_ms: int = 5000,
    ) -> list[WorldState]:
        """Return all states within ±window_ms of the given state in the same scene.

        Scans the raw data collection only — summaries are naturally
        excluded by collection.
        """
        anchor = self._get_state_by_id(state_id)
        if anchor is None or not anchor.scene_id:
            return []

        t_min = anchor.timestamp_ms - window_ms
        t_max = anchor.timestamp_ms + window_ms

        hits = self._scroll_all(
            collection=self._data_collection,
            payload_filter={
                "scene_id": anchor.scene_id,
                "timestamp_ms": {"gte": t_min, "lte": t_max},
            },
            order_by="timestamp_ms",
        )
        return [_payload_to_state(hit["payload"], hit["id"], hit["vector"]) for hit in hits]

    def diff(
        self,
        t1: TimeSpec,
        t2: TimeSpec,
        threshold: float = 0.1,
        radius: float = 0.0,
        region: SpatialBounds | dict | None = None,
        *,
        resolution: int | None = None,
        reduce: ReduceMode = "mean",
        distance: str | None = None,
        scene_id: str | None = None,
        min_confidence: float | None = None,
        include_summaries: bool = True,
    ) -> SpatialDiffResult:
        """Compare 3D Hilbert cells between two time windows (``t1`` vs ``t2``).

        Returns only cells that changed (drift strictly greater than
        ``threshold``), appeared, or disappeared.
        """
        t_start = time.perf_counter()
        t1_win = normalize_time_window(t1, name="t1")
        t2_win = normalize_time_window(t2, name="t2")
        bounds = normalize_region(region)
        res = self._spatial_resolution if resolution is None else resolution
        dist = self._distance if distance is None else distance
        validate_diff_params(
            resolution=res,
            threshold=threshold,
            radius=radius,
            distance=dist,
            reduce=reduce,
            min_confidence=min_confidence,
        )
        t1_batch = self._fetch_window_batch(
            t1_win,
            bounds=bounds,
            scene_id=scene_id,
            min_confidence=min_confidence,
            include_summaries=include_summaries,
        )
        t2_batch = self._fetch_window_batch(
            t2_win,
            bounds=bounds,
            scene_id=scene_id,
            min_confidence=min_confidence,
            include_summaries=include_summaries,
        )
        return compute_spatial_diff(
            t1_batch,
            t2_batch,
            t1=t1_win,
            t2=t2_win,
            resolution=res,
            threshold=threshold,
            radius=radius,
            distance=dist,
            reduce=reduce,
            region=bounds,
            started_at=t_start,
        )

    def _fetch_window_batch(
        self,
        window: tuple[int, int],
        *,
        bounds: SpatialBounds | None,
        scene_id: str | None,
        min_confidence: float | None,
        include_summaries: bool,
    ) -> WindowBatch:
        payload_filter: dict[str, Any] = exact_payload_ranges(bounds, window, min_confidence)
        if scene_id is not None:
            payload_filter["scene_id"] = scene_id
        batches: list[WindowBatch] = []
        collections = (
            (self._data_collection, self._summary_collection)
            if include_summaries
            else (self._data_collection,)
        )
        for name in collections:
            data = self._store.fetch_window_columnar(name, payload_filter)
            if data is not None and data["ids"]:
                batches.append(
                    WindowBatch(
                        x=data["x"],
                        y=data["y"],
                        z=data["z"],
                        timestamp_ms=data["timestamp_ms"],
                        vectors=data["vectors"],
                        ids=data["ids"],
                        payloads=data["payloads"],
                    )
                )
        return concat_window_batches(batches, default_dim=self._vector_size)

    # ------------------------------------------------------------------
    # Sync
    # ------------------------------------------------------------------

    def merkle_tree(
        self,
        *,
        branching_factor: int | None = None,
        leaf_bucket_size: int | None = None,
        resolution_order: int | None = None,
    ) -> HilbertMerkleTree:
        """Build a canonical :class:`HilbertMerkleTree` over raw states in this client."""
        from loci.sync.merkle import (
            DEFAULT_BRANCHING_FACTOR,
            DEFAULT_LEAF_BUCKET_SIZE,
            DEFAULT_RESOLUTION_ORDER,
            HilbertMerkleTree,
        )

        return HilbertMerkleTree.from_client(
            self,
            branching_factor=(
                DEFAULT_BRANCHING_FACTOR if branching_factor is None else branching_factor
            ),
            leaf_bucket_size=(
                DEFAULT_LEAF_BUCKET_SIZE if leaf_bucket_size is None else leaf_bucket_size
            ),
            resolution_order=(
                DEFAULT_RESOLUTION_ORDER if resolution_order is None else resolution_order
            ),
        )

    def sync_diff(
        self,
        other: LocalLociClient | HilbertMerkleTree,
        *,
        direction: SyncDirection = "local_to_remote",
        include_removals: bool = False,
        branching_factor: int | None = None,
        leaf_bucket_size: int | None = None,
        resolution_order: int | None = None,
    ) -> SyncDelta:
        """Compute a :class:`SyncDelta` between this client and *other*.

        *other* may be another :class:`LocalLociClient` or a pre-built
        :class:`HilbertMerkleTree`.
        """
        from loci.sync.merkle import HilbertMerkleTree
        from loci.sync.merkle import sync_diff as _sync_diff

        if isinstance(other, HilbertMerkleTree):
            bf = other.branching_factor if branching_factor is None else branching_factor
            lbs = other.leaf_bucket_size if leaf_bucket_size is None else leaf_bucket_size
            ro = other.resolution_order if resolution_order is None else resolution_order
            local_tree = self.merkle_tree(
                branching_factor=bf,
                leaf_bucket_size=lbs,
                resolution_order=ro,
            )
            remote_tree = other
        else:
            local_tree = self.merkle_tree(
                branching_factor=branching_factor,
                leaf_bucket_size=leaf_bucket_size,
                resolution_order=resolution_order,
            )
            remote_tree = other.merkle_tree(
                branching_factor=branching_factor,
                leaf_bucket_size=leaf_bucket_size,
                resolution_order=resolution_order,
            )
        return _sync_diff(
            local_tree,
            remote_tree,
            direction=direction,
            include_removals=include_removals,
        )

    def apply_delta(
        self,
        delta: SyncDelta,
        *,
        conflict_key: ConflictKeyMode = "id",
        resolution_order: int | None = None,
        key_fn: Callable[[WorldState], Hashable] | None = None,
    ) -> int:
        """Apply a :class:`SyncDelta` to this client idempotently."""
        from loci.sync.merkle import DEFAULT_RESOLUTION_ORDER
        from loci.sync.merkle import apply_delta as _apply_delta

        return _apply_delta(
            self,
            delta,
            conflict_key=conflict_key,
            resolution_order=(
                DEFAULT_RESOLUTION_ORDER if resolution_order is None else resolution_order
            ),
            epoch_size_ms=self._epoch_size_ms,
            key_fn=key_fn,
        )

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def _timestamp_range(
        self,
        time_window_ms: tuple[int, int] | None,
        epoch_ids: set[int] | None,
    ) -> tuple[int | None, int | None]:
        """Inclusive timestamp Range for the search must-conditions.

        Intersects the explicit query window with the envelope of an
        internal epoch restriction (funnel narrowing).  The epoch envelope
        is widened to whole coarse groups so summaries representing a
        requested epoch stay reachable; exact membership is enforced by
        :meth:`_epoch_restriction_ok` afterwards.
        """
        lo: int | None = None
        hi: int | None = None
        if time_window_ms is not None:
            lo, hi = time_window_ms
        if epoch_ids:
            e_lo = min(epoch_ids) * self._epoch_size_ms
            e_hi = (max(epoch_ids) + 1) * self._epoch_size_ms - 1
            policy = self._consolidation_policy
            if policy is not None:
                first = coarse_id(min(epoch_ids), policy)
                last = coarse_id(max(epoch_ids), policy)
                e_lo = min(e_lo, coarse_time_range(first, policy, self._epoch_size_ms)[0])
                e_hi = max(e_hi, coarse_time_range(last, policy, self._epoch_size_ms)[1])
            lo = e_lo if lo is None else max(lo, e_lo)
            hi = e_hi if hi is None else min(hi, e_hi)
        return lo, hi

    def _hilbert_cover(
        self,
        spatial_bounds: dict,
        time_window_ms: tuple[int, int] | None,
        overlap_factor: float,
    ) -> tuple[list[int], str]:
        """Hilbert bucket cover and payload field for a spatial query.

        Single-epoch windows use that epoch's normalised t-bounds; anything
        else covers the full t range [0, 1] (see :meth:`query_scored`).
        """
        single_epoch = time_window_ms is not None and epoch_id(
            time_window_ms[0], self._epoch_size_ms
        ) == epoch_id(time_window_ms[1], self._epoch_size_ms)
        if single_epoch:
            assert time_window_ms is not None
            ep = epoch_id(time_window_ms[0], self._epoch_size_ms)
            window: tuple[int, int] | None = time_window_ms
        else:
            ep = 0
            window = None  # bounds_for_epoch then yields t in [0, 1]
        resolution = choose_query_resolution(
            self._hilbert,
            self._adaptive,
            spatial_bounds,
            window,
            ep,
            self._epoch_size_ms,
            overlap_factor,
        )
        hids = self._hilbert.query_buckets(
            bounds_for_epoch(spatial_bounds, window, ep, self._epoch_size_ms),
            resolution=resolution,
            overlap_factor=overlap_factor,
        )
        return hids, self._hilbert.payload_field(resolution)

    def _hilbert_cover_is_empty(
        self,
        spatial_bounds: dict,
        time_window_ms: tuple[int, int] | None,
        overlap_factor: float,
    ) -> bool:
        """True when no Hilbert bucket overlaps the box, without enumerating ids."""
        single_epoch = time_window_ms is not None and epoch_id(
            time_window_ms[0], self._epoch_size_ms
        ) == epoch_id(time_window_ms[1], self._epoch_size_ms)
        if single_epoch:
            assert time_window_ms is not None
            ep = epoch_id(time_window_ms[0], self._epoch_size_ms)
            window: tuple[int, int] | None = time_window_ms
        else:
            ep = 0
            window = None
        resolution = choose_query_resolution(
            self._hilbert,
            self._adaptive,
            spatial_bounds,
            window,
            ep,
            self._epoch_size_ms,
            overlap_factor,
        )
        return self._hilbert.cover_is_empty(
            bounds_for_epoch(spatial_bounds, window, ep, self._epoch_size_ms),
            resolution=resolution,
            overlap_factor=overlap_factor,
        )

    def _epoch_restriction_ok(
        self, result: dict, epoch_ids: set[int], allowed_coarse: set[int] | None = None
    ) -> bool:
        """Exact epoch-membership post-filter for an internal restriction.

        Raw points must lie in a requested epoch.  Summaries represent a
        whole coarse group, so they pass when their coarse group covers any
        requested epoch (matching the old per-collection pruning).
        """
        ts = result["payload"].get("timestamp_ms", 0)
        ep = epoch_id(ts, self._epoch_size_ms)
        if not result["summary"]:
            return ep in epoch_ids
        policy = self._consolidation_policy
        if policy is None:
            return False
        if allowed_coarse is None:
            allowed_coarse = {coarse_id(e, policy) for e in epoch_ids}
        return coarse_id(ep, policy) in allowed_coarse

    def _allowed_coarse(self, epoch_ids: set[int]) -> set[int] | None:
        policy = self._consolidation_policy
        if policy is None:
            return None
        return {coarse_id(e, policy) for e in epoch_ids}

    # ------------------------------------------------------------------
    # Maintenance (consolidation first, then retention)
    # ------------------------------------------------------------------

    def _maybe_purge(self) -> None:
        """Run maintenance: consolidation first, then retention purge."""
        now_ms = self._maintenance_now_ms()
        self._maybe_consolidate(now_ms)
        if self._retention is None:
            return
        try:
            self._retention.maybe_purge(now_ms, self._delete_raw_before)
        except Exception as exc:
            logger.warning("Retention purge failed: %s", exc)

    def _maintenance_now_ms(self) -> int:
        """Maintenance clock: max(wall clock, newest inserted timestamp).

        Future-dated streams (simulations, replays) advance the clock so
        their old points still leave the raw/retention windows.
        """
        return max(int(time.time() * 1000), self._newest_timestamp_ms)

    def _delete_raw_before(self, cutoff_ms: int) -> int:
        """Retention deleter: purge raw points below the cutoff.

        Never touches the summary collection.
        """
        return self._store.delete_points_in_time_range(self._data_collection, 0, cutoff_ms)

    def _consolidation_throttled(self, cutoff_ms: int) -> bool:
        return (
            cutoff_ms <= self._consolidation_checked_cutoff
            and self._min_inserted_since_check >= cutoff_ms
        )

    def _maybe_consolidate(self, now_ms: int) -> None:
        """Fold raw epochs that left the raw window into the summary collection."""
        policy = self._consolidation_policy
        if policy is None:
            return
        cutoff_ms = fold_cutoff_ms(now_ms, self._epoch_size_ms, policy)
        if cutoff_ms <= 0 or self._consolidation_throttled(cutoff_ms):
            return
        with self._consolidation_lock:
            if self._consolidation_throttled(cutoff_ms):
                return
            stale_filter = {"timestamp_ms": {"lt": cutoff_ms}}
            # Cheap staleness probe (limit-1) before the full scan.
            if not self._store.scroll(self._data_collection, stale_filter, limit=1):
                self._consolidation_checked_cutoff = cutoff_ms
                self._min_inserted_since_check = float("inf")
                return
            stale = self._scroll_all(collection=self._data_collection, payload_filter=stale_filter)
            by_coarse: dict[int, list[dict]] = {}
            for hit in stale:
                ep = epoch_id(hit["payload"]["timestamp_ms"], self._epoch_size_ms)
                by_coarse.setdefault(coarse_id(ep, policy), []).append(hit)
            failed = False
            for coarse in sorted(by_coarse):
                try:
                    self._consolidate_coarse(coarse, by_coarse[coarse], policy)
                except Exception:
                    failed = True
                    logger.warning(
                        "Consolidation failed for coarse group %d", coarse, exc_info=True
                    )
            if not failed:
                self._consolidation_checked_cutoff = cutoff_ms
                self._min_inserted_since_check = float("inf")

    def _consolidate_coarse(
        self, coarse: int, raw_hits: list[dict], policy: ConsolidationPolicy
    ) -> None:
        """Fold every stale raw point of one coarse group into its summaries.

        New summaries are written before the old summary ids and the scanned
        raw ids are deleted, so a failed upsert leaves the previous summaries
        in place.  Only the ids read by this pass are deleted.
        """
        t_min, t_max = coarse_time_range(coarse, policy, self._epoch_size_ms)
        existing = self._scroll_all(
            collection=self._summary_collection,
            payload_filter={"timestamp_ms": {"gte": t_min, "lte": t_max}},
        )
        combined = [
            _payload_to_state(hit["payload"], hit["id"], hit["vector"])
            for hit in [*existing, *raw_hits]
        ]
        seed = min(
            epoch_id(hit["payload"]["timestamp_ms"], self._epoch_size_ms) for hit in raw_hits
        )
        summaries = consolidate_states(combined, policy, seed=seed)
        if summaries:
            self._ensure_summary_collection()
            points = [
                {
                    "id": str(uuid.uuid4()),
                    "vector": s.vector,
                    "payload": _state_to_payload(s, {}),
                }
                for s in summaries
            ]
            self._store.upsert(self._summary_collection, points)
        if existing:
            self._store.delete_points(self._summary_collection, [hit["id"] for hit in existing])
        self._store.delete_points(self._data_collection, [hit["id"] for hit in raw_hits])
        logger.info("Consolidated coarse group %d into %s", coarse, self._summary_collection)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_vector(self, vector: list[float]) -> None:
        if len(vector) != self._vector_size:
            raise ValueError(f"vector has dimension {len(vector)}, expected {self._vector_size}")

    def _normalise_time(self, timestamp_ms: int, ep: int) -> float:
        epoch_start = ep * self._epoch_size_ms
        offset = timestamp_ms - epoch_start
        return min(1.0, max(0.0, offset / self._epoch_size_ms))

    def _get_state_by_id(self, state_id: str) -> WorldState | None:
        for col in (self._data_collection, self._summary_collection):
            results = self._store.retrieve(col, [state_id])
            if results:
                r = results[0]
                return _payload_to_state(r["payload"], r["id"], r["vector"])
        return None

    def _find_latest_predecessor(self, scene_id: str, before_ms: int) -> str | None:
        """Latest raw point in *scene_id* strictly before *before_ms*.

        The last point of the scene's ascending timestamp-ordered scroll
        (ties go to the most recently inserted point), looked up without
        materialising the scroll.  Only the data collection is consulted —
        summaries are naturally excluded and never become predecessors.
        """
        if not scene_id:
            return None
        latest = self._store.latest_point_id(
            self._data_collection,
            {"scene_id": scene_id, "timestamp_ms": {"lt": before_ms}},
            order_by="timestamp_ms",
        )
        return None if latest is None else str(latest)

    def _scroll_all(
        self,
        *,
        collection: str,
        payload_filter: dict | None = None,
        order_by: str | None = None,
    ) -> list[dict]:
        """Return the full ordered scroll result for a collection."""
        limit = self._store.collection_count(collection)
        if limit <= 0:
            return []
        return self._store.scroll(
            collection=collection,
            payload_filter=payload_filter,
            limit=limit,
            order_by=order_by,
        )

    def observe_image(
        self,
        xyz: tuple[float, float, float] | list[float],
        image: Any,
        t: int | float | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        encoder: Any,
        scene_id: str = "",
        confidence: float = 1.0,
    ) -> str:
        """Encode *image* with *encoder* and :meth:`insert` the resulting state."""
        from loci.encoders.memory import world_state_from_image

        state = world_state_from_image(
            encoder,
            xyz,
            image,
            t=t,
            metadata=metadata,
            scene_id=scene_id,
            confidence=confidence,
        )
        return self.insert(state)

    def recall_text(
        self,
        query: str,
        *,
        encoder: Any,
        spatial_bounds: dict | None = None,
        time_window_ms: tuple[int, int] | None = None,
        limit: int = 10,
        scene_id: str | None = None,
    ) -> list[WorldState]:
        """Embed *query* with an open-vocabulary *encoder* and :meth:`query`."""
        from loci.encoders.memory import encode_text_query

        vector = encode_text_query(encoder, query)
        extra = {"scene_id": scene_id} if scene_id is not None else None
        return [
            item.state
            for item in self.query_scored(
                vector=vector,
                spatial_bounds=spatial_bounds,
                time_window_ms=time_window_ms,
                limit=limit,
                _extra_payload_filter=extra,
            )
        ]


# ------------------------------------------------------------------
# Shared payload helpers
# ------------------------------------------------------------------


def _conjoin_filter(payload_filter: dict, key: str, condition: Any) -> None:
    """AND *condition* into ``payload_filter[key]`` without dropping what is there.

    MemoryStore filters hold one condition per key, so a range and another
    predicate on the same key (an exact value, an ``any`` list, or another
    range) are merged into a single dict that ``_matches`` evaluates
    conjunctively: ``any`` lists are intersected and overlapping bounds
    keep the tighter limit.
    """
    if key not in payload_filter:
        payload_filter[key] = condition
        return
    existing = payload_filter[key]
    left = existing if isinstance(existing, dict) else {"any": [existing]}
    right = condition if isinstance(condition, dict) else {"any": [condition]}
    merged = {**left, **right}
    if "any" in left and "any" in right:
        merged["any"] = [v for v in left["any"] if v in right["any"]]
    for op in ("gte", "gt"):
        if op in left and op in right:
            merged[op] = max(left[op], right[op])
    for op in ("lte", "lt"):
        if op in left and op in right:
            merged[op] = min(left[op], right[op])
    payload_filter[key] = merged


def _normalize_id(point_id: object) -> str:
    """Normalise a point ID for comparison (lowercase, hyphens stripped)."""
    return str(point_id).lower().replace("-", "")


def _hit_to_result(hit: dict, *, summary: bool) -> dict:
    return {
        "score": hit["score"],
        "timestamp_ms": hit["payload"].get("timestamp_ms", 0),
        "payload": hit["payload"],
        "vector": hit["vector"],
        "id": hit["id"],
        "summary": summary,
    }


def _state_to_payload(state: WorldState, hilbert_ids: dict[str, int]) -> dict:
    payload = {
        "x": state.x,
        "y": state.y,
        "z": state.z,
        "timestamp_ms": state.timestamp_ms,
        "scene_id": state.scene_id,
        "scale_level": state.scale_level,
        "confidence": state.confidence,
        "prev_state_id": state.prev_state_id,
        "next_state_id": state.next_state_id,
        "metadata": state.metadata,
    }
    payload.update(hilbert_ids)
    return payload


def _payload_to_state(
    payload: dict, point_id: str, vector: list[float] | None = None
) -> WorldState:
    return WorldState(
        x=payload["x"],
        y=payload["y"],
        z=payload["z"],
        timestamp_ms=payload["timestamp_ms"],
        vector=vector if vector is not None else [],
        scene_id=payload.get("scene_id", ""),
        scale_level=payload.get("scale_level", "patch"),
        confidence=payload.get("confidence", 1.0),
        prev_state_id=payload.get("prev_state_id"),
        next_state_id=payload.get("next_state_id"),
        metadata=payload.get("metadata") or {},
        id=str(point_id),
    )
