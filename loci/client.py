"""Main LociClient class — primary API surface for the Loci database.

Storage layout (bounded collection set): raw points live in one
``{prefix}loci_data`` collection and consolidated summaries in one
``{prefix}loci_summary`` collection.  Epochs are a purely logical
concept — the unit of consolidation granularity and of Hilbert
t-normalisation — never a collection.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any, cast

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)

from loci import _insert_links as _links
from loci import _query_plan as _plan
from loci._qdrant_transport import build_for_child_process, qdrant_client_kwargs
from loci.cloud_transport import CloudTransport, _cloud_filters
from loci.payload_filters import extra_filter_to_conditions
from loci.retrieval.predict import PredictRetrieveResult, PredictThenRetrieve
from loci.retrieval.predict import predict_and_retrieve as _predict_and_retrieve
from loci.retry import _is_transient, with_retry
from loci.schema import ScoredWorldState, WorldState
from loci.spatial.adaptive import AdaptiveResolution
from loci.spatial.filtering import exact_payload_match, exact_payload_ranges
from loci.spatial.hilbert import HilbertIndex, SpatialBounds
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
    empty_window_batch,
    normalize_region,
    normalize_time_window,
    validate_diff_params,
)
from loci.temporal.retention import RetentionManager, RetentionPolicy
from loci.temporal.sharding import epoch_id

logger = logging.getLogger(__name__)


def _normalize_id(point_id: object) -> str:
    """Normalise a point ID for comparison.

    Real Qdrant servers canonicalise UUID point IDs into lowercase hyphenated
    form, while historic Loci clients generated hyphen-less ``uuid4().hex``
    IDs. Comparing normalised forms keeps both representations matching.
    """
    return str(point_id).lower().replace("-", "")


def _is_already_exists_error(exc: Exception) -> bool:
    """Return True for Qdrant 'collection already exists' create conflicts."""
    if getattr(exc, "status_code", None) == 409:
        return True
    return "already exists" in str(exc).lower()


def _is_missing_collection_error(exc: Exception) -> bool:
    """Return True when *exc* means the collection does not exist.

    The HTTP server answers 404; qdrant-client's embedded (":memory:"/path)
    engine raises ``ValueError("Collection <name> not found")`` instead.  The
    match is anchored on that message because the same engine reports a
    missing point or named vector with a similar ``... not found`` ValueError
    that must propagate as a real error.
    """
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code == 404
    if not isinstance(exc, ValueError):
        return False
    message = str(exc).strip().lower()
    return message.startswith("collection ") and message.endswith(" not found")


def _point_timestamp(point: Any) -> int:
    """Timestamp of a scrolled Qdrant point (0 when payload is missing)."""
    payload = getattr(point, "payload", None) or {}
    return int(payload.get("timestamp_ms", 0))


def _point_vector(point: Any) -> list[float]:
    """Plain vector of a Qdrant point (unwraps single-entry named-vector dicts)."""
    vec = point.vector
    if isinstance(vec, dict):
        vec = list(vec.values())[0] if vec else []
    return vec if vec is not None else []


_EXACT_FILTER_OVERFETCH = 3
_SCROLL_PAGE_SIZE = 1024
# Payload fields that receive exact Range conditions before backend top-k
# selection (FLOAT-indexed on both collections).
_EXACT_RANGE_FIELDS = ("x", "y", "z", "confidence")

# Map public distance names to Qdrant enum values
_DISTANCE_MAP: dict[str, Distance] = {
    "cosine": Distance.COSINE,
    "dot": Distance.DOT,
    "euclidean": Distance.EUCLID,
}
_DISTANCE_NAME: dict[Distance, str] = {v: k for k, v in _DISTANCE_MAP.items()}


class LociClient:
    """High-level client for inserting, querying, and navigating WorldStates.

    Wraps a Qdrant instance and adds Hilbert-curve spatial bucketing,
    logical temporal epochs, and predict-then-retrieve on top.  Raw points
    live in the single ``{prefix}loci_data`` collection; consolidated
    summaries live in ``{prefix}loci_summary``.

    Args:
        qdrant_url: URL of the Qdrant instance (e.g. ``"http://localhost:6333"``).
        epoch_size_ms: Width of each logical temporal epoch in milliseconds.
        spatial_resolution: Hilbert curve resolution order (bits per dimension)
            used as the default (coarsest) query resolution. Ignored when an
            explicit ``resolutions`` list is provided — ``resolutions`` wins.
        vector_size: Dimensionality of the embedding vectors.
        decay_lambda: Temporal decay rate for recency weighting (per ms;
            defaults to a one-hour half-life).
        distance: Distance metric — ``"cosine"``, ``"dot"``, or ``"euclidean"``.
        max_retries: Maximum number of retry attempts for transient Qdrant failures.
        retry_backoff: Base delay in seconds for exponential backoff between retries.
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
    """

    def __init__(
        self,
        qdrant_url: str | None = None,
        epoch_size_ms: int = 5000,
        spatial_resolution: int = 4,
        vector_size: int = 512,
        decay_lambda: float = DEFAULT_DECAY_LAMBDA,
        distance: str = "cosine",
        adaptive: bool = False,
        max_retries: int = 3,
        retry_backoff: float = 0.5,
        resolutions: list[int] | None = None,
        api_key: str | None = None,
        collection_prefix: str = "",
        base_url: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        consolidation_policy: ConsolidationPolicy | None = None,
    ) -> None:
        if epoch_size_ms <= 0:
            raise ValueError(f"epoch_size_ms must be positive, got {epoch_size_ms}")
        if distance not in _DISTANCE_MAP:
            raise ValueError(f"distance must be one of {list(_DISTANCE_MAP)}, got {distance!r}")

        # Cloud mode: both base_url and api_key provided → talk to LOCI Cloud API.
        # Local mode (default): qdrant_url is required and points at a Qdrant cluster.
        if base_url is not None:
            if api_key is None:
                raise ValueError("cloud mode requires api_key")
            self._cloud: CloudTransport | None = CloudTransport(base_url, api_key)
            # _qdrant is unused in cloud mode; keep type as QdrantClient so the
            # local-mode code paths type-check without pervasive None checks.
            self._qdrant = cast(QdrantClient, None)
        else:
            if qdrant_url is None:
                raise ValueError("qdrant_url is required unless base_url is provided")
            self._cloud = None
            self._qdrant = QdrantClient(
                url=qdrant_url, api_key=api_key, **qdrant_client_kwargs(qdrant_url)
            )
            # A forked child must not talk over the parent's kept-alive
            # connections: it builds its own client on first use.
            self._qdrant_rebuild = lambda: build_for_child_process(
                QdrantClient, url=qdrant_url, api_key=api_key, **qdrant_client_kwargs(qdrant_url)
            )
        self._epoch_size_ms = epoch_size_ms
        self._spatial_resolution = spatial_resolution
        self._vector_size = vector_size
        self._decay_lambda = decay_lambda
        self._distance = _DISTANCE_MAP[distance]
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._collection_prefix = collection_prefix
        self._data_collection = data_collection_name(collection_prefix)
        self._summary_collection = summary_collection_name(collection_prefix)
        # Per-collection readiness cache and create locks — exactly two real
        # collections, so exactly two locks (serialising the check-then-create).
        self._collection_ready: dict[str, bool] = {}
        # Negative cache: a collection that was just missing is not probed
        # again until this monotonic deadline.  Cleared when we create it.
        self._collection_absent: dict[str, float] = {}
        self._collection_locks: dict[str, threading.Lock] = {
            self._data_collection: threading.Lock(),
            self._summary_collection: threading.Lock(),
        }
        self._consolidation_lock = threading.Lock()
        # Consolidation probe throttle: skip the staleness scroll while the
        # cutoff has not advanced and nothing inserted since is already stale.
        self._consolidation_checked_cutoff = 0
        self._min_inserted_since_check = float("inf")
        self._point_count_gen: dict[str, int] = {}
        self._point_count_lock = threading.Lock()
        self._qdrant_lock = threading.Lock()
        self._qdrant_inherited_all: list[QdrantClient] = []
        with contextlib.suppress(AttributeError, RuntimeError):
            os.register_at_fork(after_in_child=self._replace_qdrant_lock)
        # Frontier of time this client has inserted; maintenance clocks off
        # max(wall clock, frontier) so future-dated streams still age out.
        self._newest_timestamp_ms = 0
        # Point count per collection with its expiry (monotonic seconds); it
        # feeds the exact-search estimate of box queries.
        self._point_counts: dict[str, tuple[int | None, float]] = {}
        # Per collection: which payload indexes a box query can use (see
        # _query_plan.box_index_state), with the answer's expiry.
        self._box_index: dict[str, tuple[str, float]] = {}
        # The predecessor lookup asks Qdrant for the newest point of a scene
        # (ordered scroll); switched off for good once the backend rejects it.
        self._ordered_predecessor_lookup = _links.ORDERED_SCROLL_AVAILABLE
        # insert_batch looks up the predecessors of all its scenes in one
        # request (query API); switched off likewise.
        self._batched_predecessor_lookup = _links.BATCHED_LOOKUP_AVAILABLE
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
        self._retention = (
            RetentionManager(policy=retention_policy, epoch_size_ms=self._epoch_size_ms)
            if retention_policy is not None
            else None
        )
        self._consolidation_policy = consolidation_policy
        # Cloud mode ages memory on the server; the policies go there before the first write.
        self._retention_policy = retention_policy
        self._cloud_policy_sent = False

    # The Qdrant client, per process.  ``_qdrant_rebuild`` is set only for a
    # client this object built itself; one assigned from outside is used as is.
    _qdrant_rebuild: Callable[[], QdrantClient] | None = None
    _qdrant_pid: int = -1

    @property
    def _qdrant(self) -> QdrantClient:
        if self._qdrant_pid != os.getpid():
            self._adopt_process()
        return self._qdrant_here

    @_qdrant.setter
    def _qdrant(self, client: QdrantClient) -> None:
        self._qdrant_here = client
        self._qdrant_rebuild = None
        self._qdrant_pid = os.getpid()

    def _replace_qdrant_lock(self) -> None:
        """Give a forked child a fresh lock so a parent thread cannot deadlock it."""
        self._qdrant_lock = threading.Lock()

    def _adopt_process(self) -> None:
        """First use in a forked child: stop using the connections of the parent.

        The inherited client shares its kept-alive sockets with the parent
        (two processes on one socket read each other's answers), so the
        child gets a client of its own.  The inherited one is kept, unused
        and unclosed.  Concurrent first uses in the child share one rebuild.
        """
        with self._qdrant_lock:
            if self._qdrant_pid == os.getpid():
                return
            rebuild = self._qdrant_rebuild
            if rebuild is not None:
                inherited = self._qdrant_here
                self._qdrant_here = rebuild()
                if inherited is not None:
                    self._qdrant_inherited_all.append(inherited)
                self._qdrant_inherited = inherited
            self._qdrant_pid = os.getpid()

    def _retry(self, fn, *args, **kwargs):
        """Execute fn with retry logic."""
        wrapped = with_retry(self._max_retries, self._retry_backoff)(fn)
        return wrapped(*args, **kwargs)

    @property
    def density_stats(self):
        """Return adaptive resolution density stats, or None if not enabled."""
        return self._adaptive.stats() if self._adaptive is not None else None

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def _ensure_data_collection(self) -> None:
        self._ensure_collection(self._data_collection, hilbert_indices=True)

    def _ensure_summary_collection(self) -> None:
        # Summaries carry no Hilbert payload; spatial queries reach them
        # via the exact x/y/z Range conditions (plus the final post-check).
        self._ensure_collection(self._summary_collection, hilbert_indices=False)

    def _ensure_collection(self, name: str, *, hilbert_indices: bool) -> None:
        """Create a Qdrant collection if it does not already exist.

        Idempotent and thread-safe: the collection's lock serialises the
        check-then-create within this process, and a create conflict from a
        concurrent external writer is treated as success (the race winner
        also creates the payload indexes).
        """
        self._collection_absent.pop(name, None)
        if self._collection_ready.get(name):
            return
        with self._collection_locks[name]:
            if self._collection_ready.get(name):
                return
            if not self._collection_exists(name):
                self._create_collection(name, hilbert_indices=hilbert_indices)
            self._collection_ready[name] = True
            self._collection_absent.pop(name, None)

    def _create_collection(self, name: str, *, hilbert_indices: bool) -> None:
        try:
            self._qdrant.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=self._vector_size,
                    distance=self._distance,
                ),
            )
        except Exception as exc:
            # A concurrent writer won the create race; treat as success
            # (the winner also creates the payload indexes).
            if not _is_already_exists_error(exc):
                raise
            return
        if hilbert_indices:
            for r in self._hilbert.resolutions:
                self._qdrant.create_payload_index(
                    collection_name=name,
                    field_name=f"hilbert_r{r}",
                    field_schema=PayloadSchemaType.INTEGER,
                )
        self._qdrant.create_payload_index(
            collection_name=name,
            field_name="timestamp_ms",
            field_schema=PayloadSchemaType.INTEGER,
        )
        self._qdrant.create_payload_index(
            collection_name=name,
            field_name="scale_level",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        self._qdrant.create_payload_index(
            collection_name=name,
            field_name="scene_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        # Exact x/y/z/confidence Range conditions ride in the search filter
        # before top-k (see query_scored); index them so they are cheap.
        for field in _EXACT_RANGE_FIELDS:
            self._qdrant.create_payload_index(
                collection_name=name,
                field_name=field,
                field_schema=PayloadSchemaType.FLOAT,
            )
        self._box_index[name] = (_plan.BOX_INDEXED, float("inf"))

    def _collection_exists(self, name: str) -> bool:
        """Probe Qdrant for a collection using the HTTP server's 404 contract.

        The probe goes through the retry policy like every other backend
        call: a transient outage is retried and only propagates once the
        budget is exhausted.  "Not found" (HTTP 404, or the embedded
        engine's ValueError) is a definitive answer and returns False at
        once.
        """
        try:
            info = self._retry(self._qdrant.get_collection, name)
        except Exception as exc:
            if _is_missing_collection_error(exc):
                return False
            raise
        self._note_payload_indexes(name, info)
        return True

    def _note_payload_indexes(self, name: str, collection_info: object) -> str:
        """Remember which payload indexes box queries on *name* can use."""
        state = _plan.box_index_state(_plan.indexed_fields(collection_info))
        # "Not indexed" is asked again after a while: the indexes can be
        # added while this client runs.
        indexed = state == _plan.BOX_INDEXED
        expiry = float("inf") if indexed else time.monotonic() + _plan.LEGACY_INDEX_TTL_S
        self._box_index[name] = (state, expiry)
        return state

    def _box_index_state(self, name: str) -> str:
        """Which payload indexes a box query on *name* can use.

        A collection without FLOAT indexes on x / y / z predates them; its
        box queries keep the request they always had.  The answer comes
        from the collection probe every client makes; it is fetched here
        only when that probe did not happen (create race) or the answer has
        expired.  A failed fetch never fails the query.
        """
        known = self._box_index.get(name)
        if known is not None and time.monotonic() < known[1]:
            return known[0]
        try:
            info = self._qdrant.get_collection(name)
        except Exception:
            logger.debug("Payload schema of %s unavailable", name, exc_info=True)
            return known[0] if known is not None else _plan.BOX_INDEXED
        return self._note_payload_indexes(name, info)

    def _searchable(self, name: str) -> bool:
        """True when a query/scan should touch *name*.

        Cached once a collection is known to exist (created by us or found
        by a probe — another writer may have created it).  Only "not found"
        is tolerated (the collection may appear later); any other probe
        failure propagates so an unavailable backend never looks like an
        empty database.
        """
        if self._collection_ready.get(name):
            return True
        absent_until = self._collection_absent.get(name)
        if absent_until is not None and time.monotonic() < absent_until:
            return False
        exists = self._collection_exists(name)
        if exists:
            self._collection_ready[name] = True
            self._collection_absent.pop(name, None)
        else:
            self._collection_absent[name] = time.monotonic() + _plan.POINT_COUNT_TTL_S
        return exists

    def _validate_vector(self, vector: list[float]) -> None:
        if len(vector) != self._vector_size:
            raise ValueError(f"vector has dimension {len(vector)}, expected {self._vector_size}")

    def close(self) -> None:
        """Close the underlying Qdrant connection (no-op in cloud mode)."""
        if self._cloud is None:
            if self._qdrant_rebuild is not None and self._qdrant_pid != os.getpid():
                return  # a forked child that never used the client has none to close
            self._qdrant.close()

    def __enter__(self) -> LociClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def _send_cloud_policy(self) -> None:
        """Send this client's ageing policies to the cloud space, once, before its first write.

        The project's ``default`` space then consolidates and expires states as
        this client would locally; its epoch size must match ``epoch_size_ms``.
        """
        if self._cloud is None or self._cloud_policy_sent:
            return
        if self._consolidation_policy is not None or self._retention_policy is not None:
            self._cloud.set_policy(
                self._epoch_size_ms, self._consolidation_policy, self._retention_policy
            )
        self._cloud_policy_sent = True

    def insert(self, state: WorldState) -> str:
        """Insert a single WorldState into the store.

        The input *state* is not mutated.

        Args:
            state: The world state to persist.

        Returns:
            The unique ID assigned to this state.
        """
        if self._cloud is not None:
            self._send_cloud_policy()
            return self._cloud.insert(state)

        self._validate_vector(state.vector)
        point_id = str(uuid.uuid4())

        ep = epoch_id(state.timestamp_ms, self._epoch_size_ms)
        self._ensure_data_collection()

        t_norm = self._normalise_time(state.timestamp_ms, ep)
        hilbert_ids = self._hilbert.encode(state.x, state.y, state.z, t_norm)

        if self._adaptive is not None:
            self._adaptive.record(state.x, state.y, state.z, t_norm)

        payload = self._state_to_payload(state, hilbert_ids)

        # Causal linking
        predecessor = self._find_latest_predecessor(state.scene_id, state.timestamp_ms)
        if predecessor is not None:
            payload["prev_state_id"] = predecessor
            self._patch_next_link(predecessor, point_id)

        self._retry(
            self._qdrant.upsert,
            collection_name=self._data_collection,
            points=[PointStruct(id=point_id, vector=state.vector, payload=payload)],
        )
        self._note_inserted(1)
        self._newest_timestamp_ms = max(self._newest_timestamp_ms, state.timestamp_ms)
        self._note_insert_timestamp(state.timestamp_ms)
        self._maybe_purge()
        return point_id

    def insert_batch(self, states: list[WorldState]) -> list[str]:
        """Insert a batch of WorldStates efficiently.

        All points are upserted into the data collection in a single Qdrant
        call.  Within a batch, states in the same scene are causally linked
        in timestamp order.  Input states are not mutated.

        Args:
            states: List of world states.

        Returns:
            List of assigned IDs (same order as *states*).
        """
        if self._cloud is not None:
            self._send_cloud_policy()
            return self._cloud.insert_batch(states)
        for state in states:
            self._validate_vector(state.vector)
        self._ensure_data_collection()

        id_by_index: dict[int, str] = {}
        scene_chains: dict[str, str] = {}  # scene_id → latest point_id in the batch
        points: list[PointStruct] = []

        # Sort by (scene_id, timestamp) to build correct causal chains
        indexed = sorted(enumerate(states), key=lambda it: (it[1].scene_id, it[1].timestamp_ms))

        # The first state of each scene follows the latest predecessor already
        # in the store (matching the sequential-insert behaviour); nothing is
        # written before the upsert, so all scenes are looked up together.
        stored_predecessors = self._find_latest_predecessors(
            _links.first_per_scene([state for _, state in indexed])
        )

        for orig_idx, state in indexed:
            point_id = str(uuid.uuid4())
            id_by_index[orig_idx] = point_id

            ep = epoch_id(state.timestamp_ms, self._epoch_size_ms)
            t_norm = self._normalise_time(state.timestamp_ms, ep)
            hilbert_ids = self._hilbert.encode(state.x, state.y, state.z, t_norm)
            if self._adaptive is not None:
                self._adaptive.record(state.x, state.y, state.z, t_norm)

            payload = self._state_to_payload(state, hilbert_ids)

            # Causal link within the batch; the first state per scene links to
            # the latest predecessor already in the store.
            if state.scene_id:
                if state.scene_id in scene_chains:
                    prev_id: str | None = scene_chains[state.scene_id]
                else:
                    prev_id = stored_predecessors.get(state.scene_id)
                if prev_id is not None:
                    payload["prev_state_id"] = prev_id
                scene_chains[state.scene_id] = point_id

            points.append(PointStruct(id=point_id, vector=state.vector, payload=payload))

        # Links ride in the upsert only when the request, estimated from the
        # actual payloads, stays under Qdrant's 32 MiB body limit.  A batch
        # that does not fit is split into chunks; links that cross a chunk
        # are patched afterwards, once every point exists.
        stored_links: list[tuple[str, str]] = []
        for chunk in _links.chunk_points_for_request(
            points, extra_per_point=_links._FOLDED_LINK_BYTES
        ):
            folded: list = []
            links = _links.fold_batch_links(chunk, undo=folded)
            if folded and not _links.request_fits(chunk, extra_per_point=_links._FOLDED_LINK_BYTES):
                links = _links.unfold_batch_links(chunk, folded)
                folded = []
            try:
                self._retry(
                    self._qdrant.upsert, collection_name=self._data_collection, points=chunk
                )
            except Exception as exc:
                if not folded or not _links.is_request_too_large(exc):
                    raise
                # The folded links made the request a little larger and the
                # server refused it for its size: send the points without
                # them and patch every link afterwards.
                links = _links.unfold_batch_links(chunk, folded)
                self._retry(
                    self._qdrant.upsert, collection_name=self._data_collection, points=chunk
                )
            stored_links.extend(links)

        self._patch_next_links(stored_links)
        self._note_inserted(len(points))

        if states:
            self._newest_timestamp_ms = max(
                self._newest_timestamp_ms, max(s.timestamp_ms for s in states)
            )
            self._note_insert_timestamp(min(s.timestamp_ms for s in states))
        self._maybe_purge()
        return [id_by_index[i] for i in range(len(states))]

    # ------------------------------------------------------------------
    # Read — standard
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
        """Search for nearest neighbours with spatial and temporal filtering.

        Args:
            vector: Query embedding vector.
            spatial_bounds: Optional dict with keys ``x_min``, ``x_max``,
                ``y_min``, ``y_max``, ``z_min``, ``z_max``.
            time_window_ms: Optional ``(start_ms, end_ms)`` window.
            limit: Maximum number of results.
            overlap_factor: Expand spatial query by this factor to catch
                boundary points (default 1.2 = 20% expansion).

        Returns:
            List of :class:`WorldState` results sorted by decay-weighted similarity.
        """
        if self._cloud is not None:
            return self._cloud.query(
                vector=vector,
                spatial_bounds=spatial_bounds,
                time_window_ms=time_window_ms,
                limit=limit,
                overlap_factor=overlap_factor,
                min_confidence=min_confidence,
                filters=_cloud_filters(_extra_payload_filter, _epoch_ids, self._epoch_size_ms),
            )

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
        restriction is given), exact x/y/z Range (when spatial bounds are
        given), confidence Range (when ``min_confidence`` is given)], PLUS
        one search over ``loci_summary`` with the same conditions, then merges both
        result sets before the exact post-check and decay re-rank.

        The exact ranges are part of the backend filter *before* top-k
        selection, so the backend only ever ranks points inside the box.
        The Hilbert bucket cover is not part of the filter (every point in
        the box is also in the cover, and the id list only slowed the
        search down); a box expected to hold few points is searched exact
        (see :mod:`loci._query_plan`).  Backend failures propagate after
        the retry budget is exhausted; a collection deleted out from under
        this client yields no hits and resets its readiness cache.

        Scores follow the higher-is-better convention for every distance
        metric: raw Qdrant euclidean distances (smaller-is-better) are
        negated at the boundary so decay re-ranking, merging, and
        truncation behave identically across metrics and backends.
        """
        if self._cloud is not None:
            return self._cloud.query_scored(
                vector=vector,
                spatial_bounds=spatial_bounds,
                time_window_ms=time_window_ms,
                limit=limit,
                overlap_factor=overlap_factor,
                min_confidence=min_confidence,
                filters=_cloud_filters(_extra_payload_filter, _epoch_ids, self._epoch_size_ms),
            )

        # Exact x/y/z/confidence Range conditions for the backend filter.
        # The timestamp range is handled separately below because it is also
        # intersected with the epoch restriction's envelope.
        exact_ranges = exact_payload_ranges(spatial_bounds, time_window_ms, min_confidence)
        exact_ranges.pop("timestamp_ms", None)

        if _epoch_ids is not None and not _epoch_ids:
            # Explicit empty epoch restriction (funnel dead-end): no results.
            return []

        # Timestamp Range: intersection of the query window and the epoch
        # restriction's envelope (funnel narrowing).
        ts_lo, ts_hi = self._timestamp_range(time_window_ms, _epoch_ids)

        # Over-fetch whenever post-search filtering (spatial exact match,
        # min_confidence, epoch membership) or decay re-ranking can
        # reorder/drop hits, else truncation could evict the top-k.
        needs_overfetch = (
            spatial_bounds is not None
            or min_confidence is not None
            or _epoch_ids is not None
            or self._decay_lambda > 0
        )
        fetch_limit = limit * _EXACT_FILTER_OVERFETCH if needs_overfetch else limit

        base_conditions: list[FieldCondition] = []
        if ts_lo is not None:
            base_conditions.append(
                FieldCondition(key="timestamp_ms", range=Range(gte=ts_lo, lte=ts_hi))
            )
        base_conditions.extend(
            FieldCondition(key=key, range=Range(**bounds)) for key, bounds in exact_ranges.items()
        )
        base_conditions.extend(extra_filter_to_conditions(_extra_payload_filter))

        exact_spatial = None
        if spatial_bounds is not None:
            exact_spatial = (
                spatial_bounds
                if isinstance(spatial_bounds, SpatialBounds)
                else SpatialBounds.from_dict(spatial_bounds)
            )

        # Both collections are probed before either is searched.  An absent
        # summary collection is remembered for a short while, not probed again
        # on every query.  The data collection is probed first so a failed
        # probe surfaces before the summary probe.
        search_data = self._searchable(self._data_collection)
        search_summary = self._searchable(self._summary_collection)

        all_results: list[dict] = []
        if search_data:
            data_conditions = base_conditions
            exact_bounds = spatial_bounds
            skip_data = False
            if spatial_bounds is not None:
                if self._box_index_state(self._data_collection) == _plan.BOX_HILBERT:
                    # No FLOAT indexes on x / y / z: the Hilbert bucket list is
                    # the indexed spatial condition, as it always was there.
                    prefilter = _plan.hilbert_prefilter(
                        self._hilbert,
                        self._adaptive,
                        spatial_bounds,
                        time_window_ms,
                        self._epoch_size_ms,
                        overlap_factor,
                    )
                    if prefilter is None:
                        skip_data = True
                    else:
                        data_conditions = [*base_conditions, prefilter]
                        exact_bounds = None
                else:
                    # The raw search is skipped when no Hilbert bucket overlaps the box.
                    skip_data = _plan.hilbert_cover_is_empty(
                        self._hilbert,
                        self._adaptive,
                        spatial_bounds,
                        time_window_ms,
                        self._epoch_size_ms,
                        overlap_factor,
                    )
            if not skip_data:
                all_results = self._search_collection(
                    self._data_collection,
                    vector,
                    data_conditions,
                    fetch_limit,
                    summary=False,
                    spatial_bounds=exact_bounds,
                )
        if search_summary:
            all_results.extend(
                self._search_collection(
                    self._summary_collection,
                    vector,
                    base_conditions,
                    fetch_limit,
                    summary=True,
                    spatial_bounds=spatial_bounds,
                )
            )

        if spatial_bounds is not None or time_window_ms is not None or min_confidence is not None:
            all_results = [
                r
                for r in all_results
                if exact_payload_match(
                    r["payload"],
                    spatial_bounds=exact_spatial,
                    time_window_ms=time_window_ms,
                    min_confidence=min_confidence,
                )
            ]
        if _epoch_ids is not None:
            allowed_coarse = self._allowed_coarse(_epoch_ids)
            all_results = [
                r for r in all_results if self._epoch_restriction_ok(r, _epoch_ids, allowed_coarse)
            ]

        now_ms = int(time.time() * 1000)
        apply_decay(
            all_results,
            now_ms,
            self._decay_lambda,
            distance="euclidean" if self._distance == Distance.EUCLID else "cosine",
        )
        all_results = all_results[:limit]

        return [
            ScoredWorldState(
                state=self._payload_to_state(r["payload"], r["id"], r["vector"]),
                score=float(r["score"]),
                decayed_score=float(r.get("decayed_score", r["score"])),
            )
            for r in all_results
        ]

    # ------------------------------------------------------------------
    # Read — novel primitive
    # ------------------------------------------------------------------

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
        """Predict a future state then retrieve nearest neighbours to it.

        When ``current_position`` is provided, returns a full
        :class:`PredictRetrieveResult` with novelty scoring and timing.
        Otherwise falls back to the legacy API returning a plain list.
        By default the retrieval step searches stored history for analogs;
        pass ``search_time_window_ms`` to restrict it to an absolute time range.

        Args:
            context_vector: Current-state embedding.
            predictor_fn: User-supplied world model.
            future_horizon_ms: How far ahead to search (milliseconds).
            limit: Maximum number of results.
            current_position: Optional (x, y, z) for spatial + novelty scoring.
            current_timestamp_ms: Current time in ms for novelty scoring
                (defaults to wall-clock now).
            spatial_search_radius: Search radius around current_position.
            alpha: Weight for vector_sim vs temporal_proximity (default 0.7).
            return_prediction: Include predicted vector in result.
            search_time_window_ms: Optional explicit timestamp range to search.

        Returns:
            :class:`PredictRetrieveResult` when current_position is set,
            otherwise a plain list of :class:`WorldState`.

        In cloud mode the prediction, re-ranking, novelty and calibrator run
        here in the SDK, on candidates from the cloud's ``query_scored``, so
        novelty is computed exactly as it is locally.
        """
        if current_position is not None or return_prediction:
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
        return _predict_and_retrieve(
            self,
            context_vector,
            predictor_fn,
            future_horizon_ms=future_horizon_ms,
            limit=limit,
            search_time_window_ms=search_time_window_ms,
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

    # ------------------------------------------------------------------
    # Temporal navigation
    # ------------------------------------------------------------------

    def get_trajectory(
        self,
        state_id: str,
        steps_back: int = 10,
        steps_forward: int = 10,
    ) -> list[WorldState]:
        """Reconstruct a trajectory using the scroll API with a scene_id filter.

        Scans the raw data collection only — summaries are naturally
        excluded by collection.

        Args:
            state_id: ID of the anchor state.
            steps_back: Number of predecessors to include.
            steps_forward: Number of successors to include.

        Returns:
            Ordered list of states from oldest to newest.
        """
        if self._cloud is not None:
            return self._cloud.get_trajectory(state_id, steps_back, steps_forward)
        anchor = self._get_state_by_id(state_id)
        if anchor is None:
            return []
        if not anchor.scene_id:
            return [anchor]

        bounded = self._trajectory_bounded(anchor, state_id, steps_back, steps_forward)
        if bounded is not None:
            return bounded

        try:
            points = self._scroll_all(
                collection=self._data_collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="scene_id",
                            match=MatchValue(value=anchor.scene_id),
                        ),
                    ]
                ),
                with_vectors=True,
            )
        except Exception as exc:
            logger.warning("Trajectory scroll failed on %s: %s", self._data_collection, exc)
            return [anchor]
        all_states = [self._payload_to_state(pt.payload, pt.id, _point_vector(pt)) for pt in points]

        # Sort by timestamp and find anchor position
        all_states.sort(key=lambda s: s.timestamp_ms)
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

    def _ordered_scene_points(
        self, scene_id: str, timestamp_range: Range, *, descending: bool, limit: int
    ) -> list:
        """One ordered scroll of a scene.  Raises when the backend cannot order."""
        result = self._retry(
            self._qdrant.scroll,
            collection_name=self._data_collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="scene_id", match=MatchValue(value=scene_id)),
                    FieldCondition(key="timestamp_ms", range=timestamp_range),
                ]
            ),
            limit=limit,
            order_by=_links.timestamp_order(descending=descending),
            with_payload=True,
            with_vectors=True,
        )
        return _links.scroll_points(result)

    def _timestamp_unique(self, scene_id: str, timestamp_ms: int) -> bool:
        """True when at most one raw point of *scene_id* has *timestamp_ms*."""
        result = self._retry(
            self._qdrant.scroll,
            collection_name=self._data_collection,
            scroll_filter=_links.tied_predecessor_filter(scene_id, timestamp_ms),
            limit=2,
            with_payload=False,
            with_vectors=False,
        )
        return len(_links.scroll_points(result)) <= 1

    def _trajectory_bounded(
        self, anchor: WorldState, state_id: str, steps_back: int, steps_forward: int
    ) -> list[WorldState] | None:
        """Trajectory window from two ordered scrolls, or None to use the full scan.

        The bounded window matches the full scan only when the timestamps at
        the window edges are unique.  A tie, a missing anchor, or a backend
        without ``order_by`` returns None and the caller scans the scene.
        """
        if not _links.ORDERED_SCROLL_AVAILABLE or steps_back < 0 or steps_forward < 0:
            return None
        back_limit = steps_back + 1
        try:
            back = self._ordered_scene_points(
                anchor.scene_id,
                Range(lte=anchor.timestamp_ms),
                descending=True,
                limit=back_limit,
            )
            forward = (
                self._ordered_scene_points(
                    anchor.scene_id,
                    Range(gt=anchor.timestamp_ms),
                    descending=False,
                    limit=steps_forward,
                )
                if steps_forward
                else []
            )
            target = _normalize_id(state_id)
            if not any(_normalize_id(point.id) == target for point in back):
                return None
            if len(back) == back_limit:
                edge = min(_point_timestamp(point) for point in back)
                if not self._timestamp_unique(anchor.scene_id, edge):
                    return None
            if steps_forward and len(forward) == steps_forward:
                edge = max(_point_timestamp(point) for point in forward)
                if not self._timestamp_unique(anchor.scene_id, edge):
                    return None
        except Exception:
            logger.debug("Bounded trajectory scroll unavailable", exc_info=True)
            return None
        # A backend that ignores the range can repeat the anchor on both
        # sides; keep one copy and drop points the range should have excluded.
        seen: set[str] = set()
        states = []
        for point in back:
            if _point_timestamp(point) > anchor.timestamp_ms:
                continue
            key = _normalize_id(point.id)
            if key not in seen:
                seen.add(key)
                states.append(self._payload_to_state(point.payload, point.id, _point_vector(point)))
        for point in forward:
            if _point_timestamp(point) <= anchor.timestamp_ms:
                continue
            key = _normalize_id(point.id)
            if key not in seen:
                seen.add(key)
                states.append(self._payload_to_state(point.payload, point.id, _point_vector(point)))
        states.sort(key=lambda state: state.timestamp_ms)
        return states

    def get_causal_context(
        self,
        state_id: str,
        window_ms: int = 5000,
    ) -> list[WorldState]:
        """Return all states within ±window_ms of the given state's timestamp
        in the same scene_id — the 'episodic context window'.

        A single Qdrant scroll over the raw data collection with a
        scene_id + timestamp range filter; summaries are naturally
        excluded by collection.

        Args:
            state_id: ID of the anchor state.
            window_ms: Time window radius in milliseconds.

        Returns:
            List of :class:`WorldState` sorted by timestamp.
        """
        if self._cloud is not None:
            return self._cloud.get_causal_context(state_id, window_ms)
        anchor = self._get_state_by_id(state_id)
        if anchor is None or not anchor.scene_id:
            return []

        t_min = anchor.timestamp_ms - window_ms
        t_max = anchor.timestamp_ms + window_ms

        try:
            points = self._scroll_all(
                collection=self._data_collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="scene_id",
                            match=MatchValue(value=anchor.scene_id),
                        ),
                        FieldCondition(
                            key="timestamp_ms",
                            range=Range(gte=t_min, lte=t_max),
                        ),
                    ]
                ),
                with_vectors=True,
            )
        except Exception as exc:
            logger.warning("Causal-context scroll failed on %s: %s", self._data_collection, exc)
            return []
        context = [self._payload_to_state(pt.payload, pt.id, _point_vector(pt)) for pt in points]

        context.sort(key=lambda s: s.timestamp_ms)
        return context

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

        Cloud mode is not yet supported and raises :class:`NotImplementedError`.
        """
        if self._cloud is not None:
            raise NotImplementedError("Spatial diff is not yet supported in cloud mode.")
        t_start = time.perf_counter()
        t1_win = normalize_time_window(t1, name="t1")
        t2_win = normalize_time_window(t2, name="t2")
        bounds = normalize_region(region)
        res = self._spatial_resolution if resolution is None else resolution
        dist = _DISTANCE_NAME[self._distance] if distance is None else distance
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
        import numpy as np

        ranges = exact_payload_ranges(bounds, window, min_confidence)
        conditions: list[FieldCondition] = [
            FieldCondition(key=key, range=Range(**spec)) for key, spec in ranges.items()
        ]
        if scene_id is not None:
            conditions.append(FieldCondition(key="scene_id", match=MatchValue(value=scene_id)))
        scroll_filter = Filter(must=list(conditions))
        collections = (
            (self._data_collection, self._summary_collection)
            if include_summaries
            else (self._data_collection,)
        )
        batches: list[WindowBatch] = []
        for name in collections:
            if not self._searchable(name):
                continue
            try:
                points = self._scroll_all(
                    collection=name,
                    scroll_filter=scroll_filter,
                    with_vectors=True,
                )
            except Exception as exc:
                if _is_missing_collection_error(exc):
                    self._collection_ready.pop(name, None)
                    self._collection_absent[name] = time.monotonic() + _plan.POINT_COUNT_TTL_S
                    self._box_index.pop(name, None)
                    self._invalidate_point_count(name)
                    continue
                raise
            if not points:
                batches.append(empty_window_batch(self._vector_size))
                continue
            payloads = [pt.payload or {} for pt in points]
            ids = [pt.id for pt in points]
            xs = np.array(
                [float("nan") if p.get("x") is None else float(p["x"]) for p in payloads],
                dtype=np.float64,
            )
            ys = np.array(
                [float("nan") if p.get("y") is None else float(p["y"]) for p in payloads],
                dtype=np.float64,
            )
            zs = np.array(
                [float("nan") if p.get("z") is None else float(p["z"]) for p in payloads],
                dtype=np.float64,
            )
            ts = np.array(
                [0 if p.get("timestamp_ms") is None else int(p["timestamp_ms"]) for p in payloads],
                dtype=np.int64,
            )
            vecs = np.array([_point_vector(pt) for pt in points], dtype=np.float64)
            batches.append(
                WindowBatch(
                    x=xs,
                    y=ys,
                    z=zs,
                    timestamp_ms=ts,
                    vectors=vecs,
                    ids=ids,
                    payloads=payloads,
                )
            )
        return concat_window_batches(batches, default_dim=self._vector_size)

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
        """Coarse groups that a summary may belong to for this epoch restriction."""
        policy = self._consolidation_policy
        if policy is None:
            return None
        return {coarse_id(e, policy) for e in epoch_ids}

    def _search_collection(
        self,
        name: str,
        vector: list[float],
        conditions: list[FieldCondition],
        limit: int,
        *,
        summary: bool,
        spatial_bounds: dict | None = None,
    ) -> list[dict]:
        """Run one vector search and return hit dicts.

        A box (*spatial_bounds*) expected to hold few of the collection's
        points is searched exact when x / y / z are indexed there;
        everything else (also a box query that carries the Hilbert bucket
        list, which passes no bounds here) runs with the backend's defaults.

        Backend failures propagate once the retry budget is exhausted so a
        broken backend never masquerades as an empty or partial result.
        The one tolerated failure is a missing collection (deleted by
        another writer or by an operator after this client cached it as
        ready): that yields no hits and drops the readiness cache entry so
        the next query re-probes.
        """
        query_filter = Filter(must=list(conditions)) if conditions else None
        extra: dict[str, Any] = {}
        if (
            spatial_bounds is not None
            and self._box_index_state(name) == _plan.BOX_INDEXED
            and _plan.use_exact_search(spatial_bounds, self._points_count(name), self._vector_size)
        ):
            extra["search_params"] = _plan.EXACT_SEARCH
        try:
            resp = self._retry(
                self._qdrant.query_points,
                collection_name=name,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                with_vectors=True,
                **extra,
            )
        except Exception as exc:
            if _is_missing_collection_error(exc):
                logger.debug("Collection %s vanished during search; treating as empty", name)
                self._collection_ready.pop(name, None)
                self._collection_absent[name] = time.monotonic() + _plan.POINT_COUNT_TTL_S
                self._box_index.pop(name, None)
                self._invalidate_point_count(name)
                return []
            raise
        return [self._hit_to_result(hit, summary=summary) for hit in resp.points]

    def _points_count(self, name: str) -> int | None:
        """Approximate point count of *name*, reused for a short while.

        None when the backend cannot say (the search then runs with its
        defaults); a failure here never fails the query.
        """
        now = time.monotonic()
        with self._point_count_lock:
            cached = self._point_counts.get(name)
            if cached is not None and now < cached[1]:
                return cached[0]
            generation = self._point_count_gen.get(name, 0)
        try:
            answer = self._qdrant.count(collection_name=name, exact=False)
        except Exception:
            logger.debug("Point count of %s unavailable; searching with defaults", name)
            # Not asked again for a moment, so a backend that cannot count
            # does not cost every box query a failed request.
            with self._point_count_lock:
                if self._point_count_gen.get(name, 0) == generation:
                    self._point_counts[name] = (None, now + _plan.POINT_COUNT_RETRY_S)
            return None
        count = _plan.as_point_count(getattr(answer, "count", None))
        ttl = _plan.POINT_COUNT_TTL_S if count is not None else _plan.POINT_COUNT_RETRY_S
        with self._point_count_lock:
            # A write that landed while count() was in flight makes this
            # answer stale; keep whatever the write recorded instead.
            if self._point_count_gen.get(name, 0) != generation:
                cached = self._point_counts.get(name)
                return cached[0] if cached is not None else count
            self._point_counts[name] = (count, now + ttl)
            return count

    def _note_inserted(self, added: int) -> None:
        """Add this client's own inserts to the cached point count of the data collection.

        The count feeds the exact-search estimate and is asked for only
        every so often; without this a client that loads many points would
        keep planning with the count from before its load.
        """
        name = self._data_collection
        with self._point_count_lock:
            self._point_count_gen[name] = self._point_count_gen.get(name, 0) + 1
            cached = self._point_counts.get(name)
            if cached is not None and cached[0] is not None:
                self._point_counts[name] = (cached[0] + added, cached[1])

    def _invalidate_point_count(self, name: str) -> None:
        """Drop a cached count after a delete or a summary rewrite."""
        with self._point_count_lock:
            self._point_count_gen[name] = self._point_count_gen.get(name, 0) + 1
            self._point_counts.pop(name, None)

    def _note_insert_timestamp(self, timestamp_ms: int) -> None:
        """Remember that a point this old was written since the last consolidation check."""
        if timestamp_ms < self._min_inserted_since_check:
            self._min_inserted_since_check = timestamp_ms

    def _hit_to_result(self, hit: Any, *, summary: bool) -> dict:
        score = float(hit.score)
        if self._distance == Distance.EUCLID:
            # Qdrant returns raw euclidean distances (smaller is better);
            # negate so all downstream code sees higher-is-better scores.
            score = -score
        payload = hit.payload or {}
        return {
            "score": score,
            "timestamp_ms": payload.get("timestamp_ms", 0),
            "payload": payload,
            "vector": hit.vector,
            "id": hit.id,
            "summary": summary,
        }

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

    def _delete_raw_before(self, cutoff_ms: int) -> None:
        """Retention deleter: purge raw points below the cutoff.

        Never touches the summary collection.  Qdrant deletes do not report
        a count, so this returns None (the manager tolerates that).
        """
        self._delete_time_range(self._data_collection, 0, cutoff_ms)

    def _delete_time_range(self, collection: str, t_min_ms: int, t_max_ms: int) -> None:
        """Delete points with ``t_min_ms <= timestamp_ms < t_max_ms``."""
        self._retry(
            self._qdrant.delete,
            collection_name=collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="timestamp_ms",
                            range=Range(gte=t_min_ms, lt=t_max_ms),
                        )
                    ]
                )
            ),
        )
        self._invalidate_point_count(collection)

    def _delete_point_ids(self, collection: str, ids: list[Any]) -> None:
        """Delete the named points.  A missing id is not an error."""
        if not ids:
            return
        for start in range(0, len(ids), 256):
            chunk = [str(point_id) for point_id in ids[start : start + 256]]
            self._retry(self._qdrant.delete, collection_name=collection, points_selector=chunk)
        self._invalidate_point_count(collection)

    def _consolidation_throttled(self, cutoff_ms: int) -> bool:
        """True when a fresh staleness probe cannot find anything new."""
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
            stale_filter = Filter(
                must=[FieldCondition(key="timestamp_ms", range=Range(lt=cutoff_ms))]
            )
            try:
                # Cheap staleness probe (limit-1) before the full scan.
                hits = self._qdrant.scroll(
                    collection_name=self._data_collection,
                    scroll_filter=stale_filter,
                    limit=1,
                )
                probe = hits[0] if isinstance(hits, tuple) else hits
                if not probe:
                    self._consolidation_checked_cutoff = cutoff_ms
                    self._min_inserted_since_check = float("inf")
                    return
                stale = self._scroll_all(
                    collection=self._data_collection,
                    scroll_filter=stale_filter,
                    with_vectors=True,
                )
            except Exception:
                logger.warning(
                    "Consolidation scan failed on %s", self._data_collection, exc_info=True
                )
                return
            by_coarse: dict[int, list[Any]] = {}
            for pt in stale:
                ep = epoch_id(_point_timestamp(pt), self._epoch_size_ms)
                by_coarse.setdefault(coarse_id(ep, policy), []).append(pt)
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
        self, coarse: int, raw_points: list[Any], policy: ConsolidationPolicy
    ) -> None:
        """Fold every stale raw point of one coarse group into its summaries.

        New summaries are written before the old summary ids and the scanned
        raw ids are deleted, so a failed upsert leaves the previous summaries
        in place.  Only the ids read by this pass are deleted: a point that
        arrives after the scan stays raw and is folded on the next pass.
        """
        t_min, t_max = coarse_time_range(coarse, policy, self._epoch_size_ms)
        summary_exists = self._searchable(self._summary_collection)
        existing: list[Any] = []
        if summary_exists:
            existing = self._scroll_all(
                collection=self._summary_collection,
                scroll_filter=Filter(
                    must=[FieldCondition(key="timestamp_ms", range=Range(gte=t_min, lte=t_max))]
                ),
                with_vectors=True,
            )
        combined = [
            self._payload_to_state(pt.payload, pt.id, _point_vector(pt))
            for pt in [*existing, *raw_points]
        ]
        seed = min(epoch_id(_point_timestamp(pt), self._epoch_size_ms) for pt in raw_points)
        summaries = consolidate_states(combined, policy, seed=seed)
        if summaries:
            self._ensure_summary_collection()
            # Summaries carry no Hilbert payload; spatial queries reach them
            # via the exact x/y/z Range conditions (plus the final post-check).
            points = [
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=s.vector,
                    payload=self._state_to_payload(s, {}),
                )
                for s in summaries
            ]
            self._retry(
                self._qdrant.upsert, collection_name=self._summary_collection, points=points
            )
            self._invalidate_point_count(self._summary_collection)
        if existing:
            self._delete_point_ids(self._summary_collection, [pt.id for pt in existing])
        self._delete_point_ids(self._data_collection, [pt.id for pt in raw_points])
        logger.info("Consolidated coarse group %d into %s", coarse, self._summary_collection)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _normalise_time(self, timestamp_ms: int, ep: int) -> float:
        """Map a timestamp to [0, 1] within its epoch."""
        epoch_start = ep * self._epoch_size_ms
        offset = timestamp_ms - epoch_start
        return min(1.0, max(0.0, offset / self._epoch_size_ms))

    @staticmethod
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

    @staticmethod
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

    def _get_state_by_id(self, state_id: str) -> WorldState | None:
        """Retrieve a single state by ID (data collection first, then summaries)."""
        for col in (self._data_collection, self._summary_collection):
            try:
                results = self._retry(
                    self._qdrant.retrieve,
                    collection_name=col,
                    ids=[state_id],
                    with_payload=True,
                    with_vectors=True,
                )
            except Exception:  # noqa: S112  # missing collection or transient failure
                continue
            if results:
                return self._payload_to_state(
                    results[0].payload, results[0].id, _point_vector(results[0])
                )
        return None

    def _find_latest_predecessor(self, scene_id: str, before_ms: int) -> str | None:
        """Latest raw point in *scene_id* strictly before *before_ms*.

        Looks in the data collection only: summaries are naturally excluded
        by collection and never become predecessors.  Asks Qdrant for the
        newest matching point (ordered scroll over the ``timestamp_ms``
        index); when the backend cannot do that, scans the whole scene
        unordered and picks the max-timestamp point client-side.  Both give
        the same point, also when several share the newest timestamp.
        """
        if not scene_id:
            return None
        if self._ordered_predecessor_lookup:
            try:
                return self._find_latest_predecessor_ordered(scene_id, before_ms)
            except Exception as exc:
                logger.debug(
                    "Ordered predecessor lookup failed in %s", self._data_collection, exc_info=True
                )
                if _is_transient(exc):
                    # Retries are used up.  Links are best-effort: do not
                    # follow a transient failure with a full scene scan.
                    return None
                if _links.lookup_unsupported(exc):
                    # No timestamp_ms range index, or a Qdrant without
                    # order_by: scan instead, now and from here on.
                    self._ordered_predecessor_lookup = False
                    logger.warning(
                        "Ordered predecessor lookup is not supported by %s (%s); "
                        "inserts scan the scene instead from now on",
                        self._data_collection,
                        exc,
                    )
                # Any other failure says nothing about what the backend can
                # do: scan for this one lookup only.
        try:
            points = self._scroll_all(
                collection=self._data_collection,
                scroll_filter=_links.predecessor_filter(scene_id, before_ms),
            )
        except Exception:
            logger.debug("Failed to find predecessor in %s", self._data_collection, exc_info=True)
            return None
        if points:
            return str(max(points, key=_point_timestamp).id)
        return None

    def _find_latest_predecessor_ordered(self, scene_id: str, before_ms: int) -> str | None:
        """One ordered scroll for the newest predecessor (raises when unsupported)."""
        result = self._retry(
            self._qdrant.scroll,
            collection_name=self._data_collection,
            scroll_filter=_links.predecessor_filter(scene_id, before_ms),
            limit=_links.ORDERED_PREDECESSOR_LIMIT,
            order_by=_links.latest_first(),
            with_payload=["timestamp_ms"],
            with_vectors=False,
        )
        point_id, tied_at = _links.unique_latest(_links.scroll_points(result))
        if tied_at is None:
            return point_id
        # Several points share the newest timestamp: take the first of them
        # in plain scroll order, as the full scan does.
        tied = self._scroll_all(
            collection=self._data_collection,
            scroll_filter=_links.tied_predecessor_filter(scene_id, tied_at),
        )
        return str(tied[0].id) if tied else None

    def _find_latest_predecessors(self, firsts: list[tuple[str, int]]) -> dict[str, str | None]:
        """Latest stored predecessor for each ``(scene_id, before_ms)`` pair.

        The same answers as one :meth:`_find_latest_predecessor` call per
        scene; several scenes are asked for in one batched request when the
        backend has the query API.  A batched request that fails costs only
        its own scenes the shortcut: they are looked up one by one, each
        with its own retry budget, and answers from other requests are kept.
        """
        found: dict[str, str | None] = {}
        one_by_one: list[tuple[str, int]] = []
        for start in range(0, len(firsts), _links.PREDECESSOR_LOOKUP_CHUNK):
            chunk = firsts[start : start + _links.PREDECESSOR_LOOKUP_CHUNK]
            if len(firsts) < 2 or not self._batched_predecessor_lookup:
                one_by_one.extend(chunk)
                continue
            try:
                found.update(self._find_latest_predecessors_batched(chunk))
            except Exception as exc:
                logger.debug(
                    "Batched predecessor lookup failed in %s", self._data_collection, exc_info=True
                )
                if _is_transient(exc):
                    # Retries are used up.  Cascading into one lookup per
                    # scene would multiply the outage; links are best-effort.
                    for scene_id, _before_ms in chunk:
                        found[scene_id] = None
                    continue
                if _links.lookup_unsupported(exc, route_may_be_missing=True):
                    # No query API or no timestamp_ms range index: one
                    # lookup per scene, now and from here on.
                    self._batched_predecessor_lookup = False
                    logger.warning(
                        "Batched predecessor lookup is not supported by %s (%s); "
                        "insert_batch looks scenes up one by one from now on",
                        self._data_collection,
                        exc,
                    )
                one_by_one.extend(chunk)
        for scene_id, before_ms in one_by_one:
            found[scene_id] = self._find_latest_predecessor(scene_id, before_ms)
        return found

    def _find_latest_predecessors_batched(
        self, chunk: list[tuple[str, int]]
    ) -> dict[str, str | None]:
        """Newest-first queries for up to one request's worth of scenes (raises on failure)."""
        responses = list(
            self._retry(
                self._qdrant.query_batch_points,
                collection_name=self._data_collection,
                requests=_links.predecessor_queries(chunk),
            )
        )
        if len(responses) != len(chunk):
            raise _links.UnusableAnswer(
                "batched predecessor lookup returned a wrong number of answers"
            )
        resolved = [_links.unique_latest(list(response.points)) for response in responses]
        found: dict[str, str | None] = {}
        for (scene_id, before_ms), (point_id, tied_at) in zip(chunk, resolved, strict=True):
            if tied_at is not None:
                # Several points share the newest timestamp: take the first
                # of them in plain scroll order, as the scan does.  A failure
                # here concerns this scene alone.
                try:
                    tied = self._scroll_all(
                        collection=self._data_collection,
                        scroll_filter=_links.tied_predecessor_filter(scene_id, tied_at),
                    )
                    point_id = str(tied[0].id) if tied else None
                except Exception:
                    logger.debug(
                        "Tie-break scroll failed in %s", self._data_collection, exc_info=True
                    )
                    point_id = self._find_latest_predecessor(scene_id, before_ms)
            found[scene_id] = point_id
        return found

    def _patch_next_link(self, prev_id: str, next_id: str) -> None:
        """Update the predecessor's next_state_id payload field (best effort)."""
        try:
            self._retry(
                self._qdrant.set_payload,
                collection_name=self._data_collection,
                payload={"next_state_id": next_id},
                points=[prev_id],
            )
        except Exception:
            logger.debug("Failed to patch next link %s→%s", prev_id, next_id, exc_info=True)

    def _patch_next_links(self, links: list[tuple[str, str]]) -> None:
        """Set ``next_state_id`` on stored predecessors (best effort).

        *links* are ``(predecessor_id, next_id)`` pairs with distinct
        predecessors.  One link goes out as a plain ``set_payload``; more
        are sent together with ``batch_update_points``.  A failed batched
        request never costs the other links theirs: when it named a point
        that does not exist it is split in two and sent again (so one bad
        id costs a handful of requests), after any other failure its links
        are patched one by one.
        """
        if len(links) == 1:
            self._patch_next_link(*links[0])
            return
        pending = [
            links[start : start + _links.LINK_PATCH_CHUNK]
            for start in range(0, len(links), _links.LINK_PATCH_CHUNK)
        ]
        pending.reverse()
        while pending:
            chunk = pending.pop()
            if len(chunk) == 1:
                self._patch_next_link(*chunk[0])
                continue
            try:
                self._retry(
                    self._qdrant.batch_update_points,
                    collection_name=self._data_collection,
                    update_operations=_links.next_link_operations(chunk),
                )
            except Exception as exc:
                logger.debug(
                    "Batched next-link patch failed in %s", self._data_collection, exc_info=True
                )
                if _links.is_missing_point_error(exc):
                    half = len(chunk) // 2
                    pending.append(chunk[half:])
                    pending.append(chunk[:half])
                    continue
                for prev_id, next_id in chunk:
                    self._patch_next_link(prev_id, next_id)

    def _scroll_all(
        self,
        *,
        collection: str,
        scroll_filter: Filter | None = None,
        with_vectors: bool = False,
        retries: bool = True,
    ) -> list:
        """Return the full scroll result for a collection.

        With ``retries=False`` every page gets a single attempt.

        Scrolls unordered: Qdrant returns ``next_page_offset=None`` whenever
        ``order_by`` is set (and rejects ``offset`` + ``order_by``), which
        silently truncated ordered scrolls to a single page. Callers sort
        client-side by ``timestamp_ms`` instead.
        """
        offset: object | None = None
        all_points: list = []
        while True:
            page: dict[str, Any] = {
                "collection_name": collection,
                "scroll_filter": scroll_filter,
                "limit": _SCROLL_PAGE_SIZE,
                "with_vectors": with_vectors,
                "offset": offset,
            }
            if retries:
                hits = self._retry(self._qdrant.scroll, **page)
            else:
                hits = self._qdrant.scroll(**page)
            points, next_offset = hits if isinstance(hits, tuple) else (hits, None)
            all_points.extend(points)
            if not points or next_offset is None:
                break
            offset = next_offset
        return all_points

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
