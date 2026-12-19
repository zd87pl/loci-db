"""Tests for adaptive Hilbert resolution integration in clients."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from loci.local_client import LocalLociClient
from loci.schema import WorldState
from loci.spatial.adaptive import DensityStats

VEC_SIZE = 4


def _make_state(
    x: float = 0.5,
    y: float = 0.5,
    z: float = 0.5,
    ts: int = 1000,
    vector: list[float] | None = None,
) -> WorldState:
    return WorldState(
        x=x,
        y=y,
        z=z,
        timestamp_ms=ts,
        vector=vector or [1.0, 0.0, 0.0, 0.0],
    )


class TestAdaptiveDisabled:
    def test_density_stats_none_when_disabled(self):
        c = LocalLociClient(vector_size=VEC_SIZE, decay_lambda=0)
        assert c.density_stats is None

    def test_works_normally_without_adaptive(self):
        c = LocalLociClient(vector_size=VEC_SIZE, decay_lambda=0)
        sid = c.insert(_make_state())
        assert isinstance(sid, str)
        results = c.query(vector=[1, 0, 0, 0])
        assert len(results) == 1


class TestAdaptiveEnabled:
    @pytest.fixture()
    def client(self):
        return LocalLociClient(
            vector_size=VEC_SIZE,
            decay_lambda=0,
            adaptive=True,
        )

    def test_density_stats_available(self, client):
        stats = client.density_stats
        assert isinstance(stats, DensityStats)
        assert stats.total_points == 0

    def test_density_tracks_inserts(self, client):
        for _ in range(5):
            client.insert(_make_state())
        stats = client.density_stats
        assert stats.total_points == 5

    def test_density_tracks_batch_inserts(self, client):
        states = [_make_state(ts=100 * i) for i in range(10)]
        client.insert_batch(states)
        stats = client.density_stats
        assert stats.total_points == 10

    def test_query_still_works_with_adaptive(self, client):
        client.insert(_make_state(vector=[1, 0, 0, 0]))
        results = client.query(vector=[1, 0, 0, 0])
        assert len(results) == 1

    def test_spatial_query_with_adaptive(self, client):
        client.insert(_make_state(x=0.1, y=0.1, z=0.1, vector=[1, 0, 0, 0]))
        client.insert(_make_state(x=0.9, y=0.9, z=0.9, vector=[0, 1, 0, 0]))
        results = client.query(
            vector=[1, 0, 0, 0],
            spatial_bounds={
                "x_min": 0.0,
                "x_max": 0.3,
                "y_min": 0.0,
                "y_max": 0.3,
                "z_min": 0.0,
                "z_max": 0.3,
            },
        )
        assert len(results) == 1
        assert results[0].x == 0.1

    def test_hot_cells_detected(self):
        # Use a low density threshold so we can trigger hot cells easily
        from loci.spatial.adaptive import AdaptiveResolution

        c = LocalLociClient(
            vector_size=VEC_SIZE,
            decay_lambda=0,
            adaptive=True,
        )
        # Override the adaptive resolution with a lower threshold
        c._adaptive = AdaptiveResolution(base_order=4, max_order=6, density_threshold=3)
        # Insert many points into same spatial cell
        for i in range(10):
            c.insert(_make_state(ts=i * 100))
        stats = c.density_stats
        assert stats.hot_cells >= 1

    def test_hot_cell_detected_across_time_bins(self):
        """Density is per spatial cell: inserts spread across the whole epoch
        (every point in a distinct epoch-relative time bin) still aggregate
        into one hot cell instead of being diluted across time bins."""
        from loci.spatial.adaptive import AdaptiveResolution

        c = LocalLociClient(
            vector_size=VEC_SIZE,
            decay_lambda=0,
            adaptive=True,
        )
        c._adaptive = AdaptiveResolution(base_order=4, max_order=6, density_threshold=3)
        # epoch_size_ms=5000: spread timestamps across the epoch so each
        # insert lands in a different t bin at p=4.
        for i in range(8):
            c.insert(_make_state(ts=i * 625))
        stats = c.density_stats
        assert stats.hot_cells == 1
        assert stats.max_density == 8

    def test_query_uses_finer_hilbert_field_in_hot_region(self):
        from loci.spatial.adaptive import AdaptiveResolution

        c = LocalLociClient(
            vector_size=VEC_SIZE,
            decay_lambda=0,
            adaptive=True,
        )
        c._adaptive = AdaptiveResolution(base_order=4, max_order=12, density_threshold=3)

        for i in range(10):
            c.insert(_make_state(x=0.5, y=0.5, z=0.5, ts=1000 + i * 10))

        with patch.object(c.store, "search", wraps=c.store.search) as search_mock:
            c.query(
                vector=[1, 0, 0, 0],
                spatial_bounds={
                    "x_min": 0.49,
                    "x_max": 0.51,
                    "y_min": 0.49,
                    "y_max": 0.51,
                    "z_min": 0.49,
                    "z_max": 0.51,
                },
                time_window_ms=(1000, 1100),
                limit=5,
            )

        payload_filter = search_mock.call_args.kwargs["payload_filter"]
        # The in-process box filter is the exact range; Hilbert ids are not enumerated.
        assert not any(str(key).startswith("hilbert_r") for key in payload_filter)
        assert payload_filter["x"] == {"gte": 0.49, "lte": 0.51}
