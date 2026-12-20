"""Tests for the ergonomic Loci SDK (observe / novelty / recall)."""

from __future__ import annotations

import statistics
import time
from datetime import UTC, datetime

import numpy as np
import pytest

import loci
from loci import (
    DEFAULT_NOVELTY_THRESHOLD,
    DEFAULT_RADIUS,
    LocalLociClient,
    Loci,
    NoveltyResult,
    WorldState,
    is_novel,
)

DIM = 8
T0 = 1_700_000_000_000


def _basis(index: int, dim: int = DIM) -> list[float]:
    vector = [0.0] * dim
    vector[index] = 1.0
    return vector


@pytest.fixture()
def memory() -> Loci:
    return Loci(vector_size=DIM, radius=0.08)


class TestPublicExports:
    def test_top_level_sdk_exports(self) -> None:
        assert loci.Loci is Loci
        assert loci.NoveltyResult is NoveltyResult
        assert loci.is_novel is is_novel
        assert "Loci" in loci.__all__
        assert "NoveltyResult" in loci.__all__
        assert DEFAULT_RADIUS == 0.08
        assert DEFAULT_NOVELTY_THRESHOLD == 0.5

    def test_backward_compatible_imports(self) -> None:
        from loci import LocalLociClient as LocalClient
        from loci import WorldState as State

        client = LocalClient(vector_size=4, decay_lambda=0.0)
        state_id = client.insert(
            State(x=0.5, y=0.5, z=0.5, timestamp_ms=T0, vector=[1.0, 0.0, 0.0, 0.0])
        )
        assert isinstance(state_id, str)
        hits = client.query(vector=[1.0, 0.0, 0.0, 0.0], limit=1)
        assert len(hits) == 1


class TestObserve:
    def test_observe_returns_id_and_stores_state(self, memory: Loci) -> None:
        state_id = memory.observe(
            (0.2, 0.3, 0.4), t=T0, embedding=_basis(0), metadata={"label": "a"}
        )
        assert isinstance(state_id, str) and state_id
        hits = memory.recall((0.2, 0.3, 0.4), radius=0.05, limit=1)
        assert len(hits) == 1
        assert hits[0].metadata["label"] == "a"
        assert hits[0].timestamp_ms == T0

    def test_observe_accepts_numpy_and_defaults_time(self, memory: Loci) -> None:
        before = int(time.time() * 1000)
        memory.observe((0.5, 0.5, 0.5), embedding=np.asarray(_basis(1), dtype=np.float32))
        after = int(time.time() * 1000)
        hits = memory.recall((0.5, 0.5, 0.5), limit=1)
        assert before - 5 <= hits[0].timestamp_ms <= after + 5

    def test_observe_accepts_datetime(self, memory: Loci) -> None:
        stamp = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
        memory.observe((0.1, 0.1, 0.1), t=stamp, embedding=_basis(2))
        hits = memory.recall((0.1, 0.1, 0.1), limit=1)
        assert hits[0].timestamp_ms == int(stamp.timestamp() * 1000)

    def test_observe_requires_embedding(self, memory: Loci) -> None:
        with pytest.raises(ValueError, match="embedding is required"):
            memory.observe((0.2, 0.2, 0.2))

    def test_observe_rejects_bad_xyz(self, memory: Loci) -> None:
        with pytest.raises(ValueError, match="xyz must have length 3"):
            memory.observe((0.2, 0.2), t=T0, embedding=_basis(0))

    def test_observe_rejects_out_of_unit_cube_without_bounds(self, memory: Loci) -> None:
        with pytest.raises(ValueError, match="x must be in"):
            memory.observe((1.5, 0.2, 0.2), t=T0, embedding=_basis(0))

    def test_dimension_mismatch(self, memory: Loci) -> None:
        memory.observe((0.2, 0.2, 0.2), t=T0, embedding=_basis(0))
        with pytest.raises(ValueError, match="embedding dimension"):
            memory.observe((0.3, 0.3, 0.3), t=T0, embedding=[1.0, 0.0])

    def test_infers_vector_size(self) -> None:
        memory = Loci()
        memory.observe((0.4, 0.4, 0.4), t=T0, embedding=_basis(0, dim=5))
        assert memory.vector_size == 5


class TestNovelty:
    def test_empty_memory_is_maximally_novel(self, memory: Loci) -> None:
        result = memory.novelty((0.5, 0.5, 0.5), t=T0, embedding=_basis(0))
        assert isinstance(result, NoveltyResult)
        assert result.score == pytest.approx(1.0)
        assert result.is_novel is True
        assert result.nearest is None
        assert result.latency_ms >= 0.0

    def test_familiar_observation_scores_near_zero(self, memory: Loci) -> None:
        memory.observe((0.30, 0.30, 0.30), t=T0, embedding=_basis(0))
        result = memory.novelty((0.30, 0.30, 0.30), t=T0 + 10, embedding=_basis(0))
        assert result.score == pytest.approx(0.0, abs=1e-6)
        assert result.is_novel is False
        assert result.nearest is not None
        assert result.best_cosine == pytest.approx(1.0, abs=1e-6)

    def test_moved_object_is_novel_at_new_station(self, memory: Loci) -> None:
        memory.observe((0.20, 0.20, 0.20), t=T0, embedding=_basis(3), metadata={"label": "mug"})
        memory.observe((0.80, 0.80, 0.80), t=T0, embedding=_basis(1), metadata={"label": "shelf"})
        moved = memory.novelty((0.80, 0.80, 0.80), t=T0 + 5_000, embedding=_basis(3), radius=0.08)
        assert moved.score == pytest.approx(1.0, abs=1e-6)
        assert moved.is_novel is True

    def test_neighboring_stations_do_not_bleed(self, memory: Loci) -> None:
        memory.observe((0.20, 0.20, 0.20), t=T0, embedding=_basis(0))
        # 0.20 away is outside the default 0.08 room radius.
        result = memory.novelty((0.40, 0.20, 0.20), t=T0 + 1, embedding=_basis(0), radius=0.08)
        assert result.score == pytest.approx(1.0)
        wide = memory.novelty((0.40, 0.20, 0.20), t=T0 + 1, embedding=_basis(0), radius=0.25)
        assert wide.score == pytest.approx(0.0, abs=1e-6)

    def test_novelty_threshold_helper(self, memory: Loci) -> None:
        assert is_novel(0.51) is True
        assert is_novel(0.49) is False
        assert memory.is_novel(0.2, threshold=0.1) is True
        result = memory.novelty((0.5, 0.5, 0.5), t=T0, embedding=_basis(0), threshold=0.99)
        assert result.is_novel is True
        memory.observe((0.5, 0.5, 0.5), t=T0, embedding=_basis(0))
        familiar = memory.novelty((0.5, 0.5, 0.5), t=T0 + 1, embedding=_basis(0), threshold=0.99)
        assert familiar.is_novel is False

    def test_novelty_requires_embedding(self, memory: Loci) -> None:
        with pytest.raises(ValueError, match="embedding is required"):
            memory.novelty((0.1, 0.1, 0.1))

    def test_novelty_rejects_non_positive_radius(self, memory: Loci) -> None:
        with pytest.raises(ValueError, match="radius must be positive"):
            memory.novelty((0.1, 0.1, 0.1), embedding=_basis(0), radius=0.0)


class TestRecall:
    def test_recall_near_region(self, memory: Loci) -> None:
        memory.observe((0.20, 0.20, 0.20), t=T0, embedding=_basis(0), metadata={"label": "near"})
        memory.observe((0.80, 0.80, 0.80), t=T0, embedding=_basis(1), metadata={"label": "far"})
        hits = memory.recall((0.20, 0.20, 0.20), radius=0.08, limit=5)
        labels = [hit.metadata["label"] for hit in hits]
        assert labels == ["near"]

    def test_recall_time_window(self, memory: Loci) -> None:
        memory.observe((0.4, 0.4, 0.4), t=T0, embedding=_basis(0), metadata={"label": "old"})
        memory.observe(
            (0.4, 0.4, 0.4), t=T0 + 20_000, embedding=_basis(1), metadata={"label": "new"}
        )
        hits = memory.recall(
            (0.4, 0.4, 0.4),
            radius=0.08,
            time_window=(T0 + 10_000, T0 + 30_000),
            limit=5,
        )
        assert [hit.metadata["label"] for hit in hits] == ["new"]

    def test_recall_by_embedding_without_xyz(self, memory: Loci) -> None:
        memory.observe((0.1, 0.1, 0.1), t=T0, embedding=_basis(0), metadata={"label": "mug"})
        memory.observe((0.9, 0.9, 0.9), t=T0, embedding=_basis(1), metadata={"label": "box"})
        hits = memory.recall(embedding=_basis(0), limit=1)
        assert hits[0].metadata["label"] == "mug"

    def test_recall_limit(self, memory: Loci) -> None:
        for i in range(5):
            memory.observe((0.5, 0.5, 0.5), t=T0 + i, embedding=_basis(0))
        hits = memory.recall((0.5, 0.5, 0.5), radius=0.08, limit=2)
        assert len(hits) == 2

    def test_recall_rejects_bad_limit(self, memory: Loci) -> None:
        with pytest.raises(ValueError, match="limit must be positive"):
            memory.recall((0.5, 0.5, 0.5), limit=0)


class TestWorldBounds:
    def test_metric_coordinates_round_trip(self) -> None:
        room = ((0.0, 5.0), (0.0, 4.0), (0.0, 2.5))
        memory = Loci(vector_size=DIM, world_bounds=room, radius=0.4)
        memory.observe((2.2, 0.9, 0.85), t=T0, embedding=_basis(3), metadata={"label": "mug"})
        hits = memory.recall((2.2, 0.9, 0.85), radius=0.4, limit=1)
        assert hits[0].metadata["xyz_world"] == [2.2, 0.9, 0.85]
        familiar = memory.novelty((2.2, 0.9, 0.85), t=T0 + 10, embedding=_basis(3))
        assert familiar.score == pytest.approx(0.0, abs=1e-6)
        moved = memory.novelty((3.7, 3.1, 1.35), t=T0 + 10, embedding=_basis(3))
        assert moved.score == pytest.approx(1.0)

    def test_out_of_bounds_metric_pose_raises(self) -> None:
        memory = Loci(vector_size=DIM, world_bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
        with pytest.raises(ValueError, match="outside world_bounds"):
            memory.observe((1.2, 0.5, 0.5), t=T0, embedding=_basis(0))


class TestClientInterop:
    def test_wraps_existing_local_client(self) -> None:
        client = LocalLociClient(vector_size=DIM, decay_lambda=0.0, spatial_resolution=8)
        memory = Loci(client=client, vector_size=DIM)
        memory.observe((0.25, 0.25, 0.25), t=T0, embedding=_basis(0))
        assert client.store.total_points == 1
        hits = client.query(vector=_basis(0), limit=1)
        assert len(hits) == 1
        assert isinstance(hits[0], WorldState)

    def test_default_client_is_local_and_in_process(self, memory: Loci) -> None:
        memory.observe((0.5, 0.5, 0.5), t=T0, embedding=_basis(0))
        assert isinstance(memory.client, LocalLociClient)


class TestPerformance:
    def test_novelty_median_latency_sub_millisecond(self, memory: Loci) -> None:
        rng = np.random.default_rng(0)
        for i in range(64):
            vector = rng.normal(size=DIM)
            vector = (vector / np.linalg.norm(vector)).tolist()
            memory.observe(
                (0.1 + 0.01 * (i % 8), 0.2, 0.3),
                t=T0 + i,
                embedding=vector,
            )
        query = _basis(0)
        for _ in range(10):
            memory.novelty((0.15, 0.2, 0.3), t=T0 + 100, embedding=query)
        samples: list[float] = []
        for _ in range(40):
            started = time.perf_counter()
            memory.novelty((0.15, 0.2, 0.3), t=T0 + 100, embedding=query)
            samples.append((time.perf_counter() - started) * 1000.0)
        median_ms = statistics.median(samples)
        # Sanity check for the in-process path. GitHub-hosted runners are
        # slower than a laptop, so the bound is 1 ms median with a little
        # slack rather than a microbenchmark assertion.
        assert median_ms < 1.0, f"novelty median latency {median_ms:.3f} ms exceeds 1 ms"
