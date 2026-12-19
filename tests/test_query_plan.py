"""Query planning shared by LociClient and AsyncLociClient (Qdrant path)."""

from __future__ import annotations

import random
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from qdrant_client.http.exceptions import UnexpectedResponse

from loci import _query_plan as plan
from loci.async_client import AsyncLociClient
from loci.client import LociClient
from loci.spatial.adaptive import AdaptiveResolution
from loci.spatial.hilbert import HilbertIndex
from loci.spatial.query_plan import bounds_for_epoch, choose_query_resolution
from loci.temporal.sharding import epoch_id

BOX = {"x_min": 0.4, "x_max": 0.5, "y_min": 0.4, "y_max": 0.5, "z_min": 0.0, "z_max": 1.0}
VEC = [1.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_box_fraction_clips_to_the_unit_cube():
    assert plan.box_fraction(BOX) == pytest.approx(0.01)
    assert plan.box_fraction({"x_min": 0.5}) == pytest.approx(0.5)
    assert plan.box_fraction({"x_min": -1.0, "x_max": 3.0}) == 1.0
    assert plan.box_fraction({"x_min": 0.6, "x_max": 0.4}) == 0.0
    assert plan.box_fraction({"x_min": 1.2, "x_max": 1.5}) == 0.0


def test_exact_search_needs_a_box_and_a_point_count():
    assert not plan.use_exact_search(None, 1000, 128)
    assert not plan.use_exact_search(BOX, None, 128)
    assert plan.use_exact_search(BOX, 1000, 128)


def test_exact_search_is_bounded_by_points_and_by_floats():
    everything = {"x_min": 0.0, "x_max": 1.0}
    assert plan.use_exact_search(everything, plan.EXACT_SCAN_MAX_POINTS, 128)
    assert not plan.use_exact_search(everything, plan.EXACT_SCAN_MAX_POINTS + 1, 128)
    by_floats = plan.EXACT_SCAN_MAX_FLOATS // 512
    assert plan.use_exact_search(everything, by_floats, 512)
    assert not plan.use_exact_search(everything, by_floats + 1, 512)
    # One million points: a 1% box is searched exact, the whole site is not.
    assert plan.use_exact_search(BOX, 1_000_000, 512)
    assert not plan.use_exact_search(everything, 1_000_000, 128)


def test_point_count_must_be_a_plain_non_negative_int():
    assert plan.as_point_count(12) == 12
    assert plan.as_point_count(0) == 0
    for value in (None, True, -1, 3.0, "7", MagicMock()):
        assert plan.as_point_count(value) is None


@pytest.mark.parametrize("adaptive", [False, True])
def test_cover_is_empty_agrees_with_the_bucket_cover(adaptive):
    """Same answer as enumerating the cover the Hilbert pre-filter used to send."""
    rng = random.Random(7)
    hilbert = HilbertIndex([4, 8, 12])
    density = (
        AdaptiveResolution(base_order=4, max_order=12, density_threshold=3) if adaptive else None
    )
    if density is not None:
        for _ in range(20):
            density.record(0.5, 0.5, 0.5, 0.5)
    epoch_ms = 5000
    empty = 0
    for _ in range(400):
        lo = [rng.random() for _ in range(3)]
        width = [rng.choice([0.001, 0.02, 0.2, -0.01, -0.3]) for _ in range(3)]
        if rng.random() < 0.3:
            lo = [0.5 + rng.uniform(-0.01, 0.01) for _ in range(3)]
        bounds = {}
        for axis, a, w in zip("xyz", lo, width, strict=True):
            bounds[f"{axis}_min"], bounds[f"{axis}_max"] = a, a + w
        start = rng.randrange(0, 50_000)
        window = rng.choice([None, (start, start + 100), (start, start + 20_000)])
        overlap = rng.choice([1.2, 1.0, 2.0, 0.5])

        single = window is not None and epoch_id(window[0], epoch_ms) == epoch_id(
            window[1], epoch_ms
        )
        ep = epoch_id(window[0], epoch_ms) if single else 0
        cover_window = window if single else None
        resolution = choose_query_resolution(
            hilbert, density, bounds, cover_window, ep, epoch_ms, overlap
        )
        cover_bounds = bounds_for_epoch(bounds, cover_window, ep, epoch_ms)
        if hilbert.estimated_bucket_count(cover_bounds, resolution, overlap) > 200_000:
            continue  # too many buckets to enumerate here
        cover = hilbert.query_buckets(cover_bounds, resolution=resolution, overlap_factor=overlap)

        got = plan.hilbert_cover_is_empty(hilbert, density, bounds, window, epoch_ms, overlap)
        assert got == (not cover)
        empty += got
    assert empty > 0


def test_non_finite_bounds_behave_as_the_bucket_cover_did():
    hilbert = HilbertIndex([4, 8, 12])
    nan, inf = float("nan"), float("inf")
    raised = 0
    for bounds in ({"x_min": nan}, {"x_max": nan}, {"x_max": inf}, {"x_min": -inf}, {"x_min": inf}):
        try:
            expected: object = not hilbert.query_buckets(bounds, resolution=4, overlap_factor=1.2)
        except (ValueError, OverflowError) as exc:
            expected = type(exc)
            raised += 1
        try:
            got: object = plan.hilbert_cover_is_empty(hilbert, None, bounds, None, 5000, 1.2)
        except (ValueError, OverflowError) as exc:
            got = type(exc)
        assert got == expected
    # NaN bounds are an empty cover rather than a full-cube expansion.
    assert raised == 0


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------


def _not_found() -> UnexpectedResponse:
    return UnexpectedResponse(
        status_code=404, reason_phrase="Not Found", content=b"", headers=httpx.Headers()
    )


def _empty_response() -> MagicMock:
    response = MagicMock()
    response.points = []
    return response


@pytest.fixture()
def qdrant():
    with patch("loci.client.QdrantClient") as cls:
        instance = cls.return_value
        instance.query_points.return_value = _empty_response()
        instance.count.return_value = MagicMock(count=1000)
        yield instance


@pytest.fixture()
def async_qdrant():
    with patch("loci.async_client.AsyncQdrantClient") as cls:
        instance = cls.return_value
        instance.get_collection = AsyncMock()
        instance.query_points = AsyncMock(return_value=_empty_response())
        instance.count = AsyncMock(return_value=MagicMock(count=1000))
        yield instance


def _sync_client(**kwargs) -> LociClient:
    return LociClient(qdrant_url="http://fake:6333", vector_size=4, decay_lambda=0.0, **kwargs)


def _async_client(**kwargs) -> AsyncLociClient:
    return AsyncLociClient(qdrant_url="http://fake:6333", vector_size=4, decay_lambda=0.0, **kwargs)


def _searches(mock) -> dict[str, dict]:
    return {
        call.kwargs["collection_name"]: call.kwargs for call in mock.query_points.call_args_list
    }


class TestSyncClient:
    def test_small_box_is_searched_exact_in_both_collections(self, qdrant):
        _sync_client().query(VEC, spatial_bounds=BOX, limit=5)
        searches = _searches(qdrant)
        assert set(searches) == {"loci_data", "loci_summary"}
        for kwargs in searches.values():
            assert kwargs["search_params"].exact is True
            assert kwargs["limit"] == 15
            assert kwargs["with_vectors"] is True
            assert {c.key for c in kwargs["query_filter"].must} == {"x", "y", "z"}

    def test_no_box_means_default_search_and_no_count(self, qdrant):
        _sync_client().query(VEC, time_window_ms=(0, 9_999), limit=5)
        for kwargs in _searches(qdrant).values():
            assert "search_params" not in kwargs
        qdrant.count.assert_not_called()

    def test_large_collection_keeps_the_default_search(self, qdrant):
        qdrant.count.return_value = MagicMock(count=50_000_000)
        _sync_client().query(VEC, spatial_bounds=BOX, limit=5)
        for kwargs in _searches(qdrant).values():
            assert "search_params" not in kwargs

    def test_point_count_is_reused(self, qdrant):
        client = _sync_client()
        for _ in range(3):
            client.query(VEC, spatial_bounds=BOX, limit=5)
        assert qdrant.count.call_count == 2  # once per collection
        assert all(call.kwargs["exact"] is False for call in qdrant.count.call_args_list)

    def test_failing_count_falls_back_to_the_default_search(self, qdrant):
        qdrant.count.side_effect = RuntimeError("count unavailable")
        assert _sync_client().query(VEC, spatial_bounds=BOX, limit=5) == []
        for kwargs in _searches(qdrant).values():
            assert "search_params" not in kwargs

    def test_unusable_count_answer_falls_back_to_the_default_search(self, qdrant):
        qdrant.count.return_value = MagicMock()
        _sync_client().query(VEC, spatial_bounds=BOX, limit=5)
        for kwargs in _searches(qdrant).values():
            assert "search_params" not in kwargs

    def test_box_without_buckets_skips_the_raw_search(self, qdrant):
        inverted = {"x_min": 0.9, "x_max": 0.1}
        _sync_client().query(VEC, spatial_bounds=inverted, limit=5)
        assert set(_searches(qdrant)) == {"loci_summary"}

    def test_missing_summary_is_probed_before_the_raw_search_on_the_calling_thread(self, qdrant):
        events: list[tuple[str, str]] = []

        def get_collection(name):
            events.append(("probe", threading.current_thread().name))
            if name == "loci_summary":
                raise _not_found()

        def query_points(**kwargs):
            events.append((kwargs["collection_name"], threading.current_thread().name))
            return _empty_response()

        qdrant.get_collection.side_effect = get_collection
        qdrant.query_points.side_effect = query_points
        client = _sync_client()
        client._collection_ready["loci_data"] = True

        assert client.query(VEC, limit=5) == []
        here = threading.current_thread().name
        assert events == [("probe", here), ("loci_data", here)]
        # The miss is cached briefly, so the next query does not probe again.
        client.query(VEC, limit=5)
        assert [kind for kind, _ in events] == ["probe", "loci_data", "loci_data"]

    def test_known_summary_is_searched_after_the_raw_data_without_a_probe(self, qdrant):
        client = _sync_client()
        client._collection_ready["loci_data"] = True
        client._collection_ready["loci_summary"] = True
        client.query(VEC, limit=5)
        assert [c.kwargs["collection_name"] for c in qdrant.query_points.call_args_list] == [
            "loci_data",
            "loci_summary",
        ]
        qdrant.get_collection.assert_not_called()

    def test_failed_probe_is_raised_before_a_failed_search(self, qdrant):
        def get_collection(name):
            if name == "loci_summary":
                raise RuntimeError("probe failed")

        qdrant.get_collection.side_effect = get_collection
        qdrant.query_points.side_effect = RuntimeError("search failed")
        client = _sync_client(max_retries=0)
        client._collection_ready["loci_data"] = True
        with pytest.raises(RuntimeError, match="probe failed"):
            client.query(VEC, limit=5)

    def test_failed_search_is_raised_when_the_probe_succeeds(self, qdrant):
        qdrant.query_points.side_effect = RuntimeError("search failed")
        client = _sync_client(max_retries=0)
        client._collection_ready["loci_data"] = True
        with pytest.raises(RuntimeError, match="search failed"):
            client.query(VEC, limit=5)


class TestAsyncClient:
    @pytest.mark.asyncio
    async def test_small_box_is_searched_exact_in_both_collections(self, async_qdrant):
        await _async_client().query(VEC, spatial_bounds=BOX, limit=5)
        searches = _searches(async_qdrant)
        assert set(searches) == {"loci_data", "loci_summary"}
        for kwargs in searches.values():
            assert kwargs["search_params"].exact is True
            assert kwargs["limit"] == 15
            assert kwargs["with_vectors"] is True
            assert {c.key for c in kwargs["query_filter"].must} == {"x", "y", "z"}

    @pytest.mark.asyncio
    async def test_no_box_means_default_search_and_no_count(self, async_qdrant):
        await _async_client().query(VEC, time_window_ms=(0, 9_999), limit=5)
        for kwargs in _searches(async_qdrant).values():
            assert "search_params" not in kwargs
        async_qdrant.count.assert_not_called()

    @pytest.mark.asyncio
    async def test_large_collection_keeps_the_default_search(self, async_qdrant):
        async_qdrant.count = AsyncMock(return_value=MagicMock(count=50_000_000))
        await _async_client().query(VEC, spatial_bounds=BOX, limit=5)
        for kwargs in _searches(async_qdrant).values():
            assert "search_params" not in kwargs

    @pytest.mark.asyncio
    async def test_point_count_is_reused(self, async_qdrant):
        client = _async_client()
        for _ in range(3):
            await client.query(VEC, spatial_bounds=BOX, limit=5)
        assert async_qdrant.count.call_count == 2

    @pytest.mark.asyncio
    async def test_failing_count_falls_back_to_the_default_search(self, async_qdrant):
        async_qdrant.count = AsyncMock(side_effect=RuntimeError("count unavailable"))
        assert await _async_client().query(VEC, spatial_bounds=BOX, limit=5) == []
        for kwargs in _searches(async_qdrant).values():
            assert "search_params" not in kwargs

    @pytest.mark.asyncio
    async def test_box_without_buckets_skips_the_raw_search(self, async_qdrant):
        inverted = {"x_min": 0.9, "x_max": 0.1}
        await _async_client().query(VEC, spatial_bounds=inverted, limit=5)
        assert set(_searches(async_qdrant)) == {"loci_summary"}

    @pytest.mark.asyncio
    async def test_missing_summary_is_probed_once_then_cached(self, async_qdrant):
        async def get_collection(name):
            if name == "loci_summary":
                raise _not_found()

        async_qdrant.get_collection = AsyncMock(side_effect=get_collection)
        client = _async_client()
        for _ in range(2):
            assert await client.query(VEC, limit=5) == []
        assert set(_searches(async_qdrant)) == {"loci_data"}
        probes = [
            c for c in async_qdrant.get_collection.call_args_list if c.args == ("loci_summary",)
        ]
        assert len(probes) == 1

    @pytest.mark.asyncio
    async def test_failed_probe_is_raised_before_a_failed_search(self, async_qdrant):
        async def get_collection(name):
            if name == "loci_summary":
                raise RuntimeError("probe failed")

        async_qdrant.get_collection = AsyncMock(side_effect=get_collection)
        async_qdrant.query_points = AsyncMock(side_effect=RuntimeError("search failed"))
        client = _async_client(max_retries=0)
        with pytest.raises(RuntimeError, match="probe failed"):
            await client.query(VEC, limit=5)

    @pytest.mark.asyncio
    async def test_failed_search_is_raised_when_the_probe_succeeds(self, async_qdrant):
        async_qdrant.query_points = AsyncMock(side_effect=RuntimeError("search failed"))
        client = _async_client(max_retries=0)
        with pytest.raises(RuntimeError, match="search failed"):
            await client.query(VEC, limit=5)
