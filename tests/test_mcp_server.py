"""Tests for the Loci MCP server tools (loci/mcp/server.py).

The tool implementations are plain functions, so they are exercised directly
against a local in-memory client — no MCP transport involved.  The MCP SDK is
only required for the ``build_server`` registration tests, which importorskip.
"""

from __future__ import annotations

import builtins
import statistics
import sys
import time

import pytest

from loci.mcp import server as mcp_server

VEC_SIZE = 4

V_A = [1.0, 0.0, 0.0, 0.0]
V_B = [0.0, 1.0, 0.0, 0.0]
V_C = [0.0, 0.0, 1.0, 0.0]
V_ORTHO = [0.0, 0.0, 0.0, 1.0]


@pytest.fixture()
def local_env(monkeypatch: pytest.MonkeyPatch):
    """Fresh local-mode server with a tiny vector size, torn down after."""
    monkeypatch.setenv("LOCI_MCP_MODE", "local")
    monkeypatch.setenv("LOCI_VECTOR_SIZE", str(VEC_SIZE))
    monkeypatch.setenv("LOCI_EPOCH_SIZE_MS", "1000")
    monkeypatch.delenv("LOCI_SCENE_ID", raising=False)
    monkeypatch.delenv("LOCI_DISTANCE", raising=False)
    mcp_server.reset_client()
    yield
    mcp_server.reset_client()


def _seed_three(scene: str = "default") -> list[dict]:
    """Remember three orthogonal observations at distinct places/times."""
    return [
        mcp_server.remember(
            V_A, 0.1, 0.1, 0.1, timestamp_ms=1_000, scene_id=scene, metadata={"label": "a"}
        ),
        mcp_server.remember(V_B, 0.9, 0.9, 0.9, timestamp_ms=2_000, scene_id=scene),
        mcp_server.remember(V_C, 0.5, 0.5, 0.5, timestamp_ms=3_000, scene_id=scene),
    ]


# ---------------------------------------------------------------------------
# Configuration & client lifecycle
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "LOCI_MCP_MODE",
            "LOCI_VECTOR_SIZE",
            "LOCI_EPOCH_SIZE_MS",
            "LOCI_DISTANCE",
            "LOCI_SCENE_ID",
        ):
            monkeypatch.delenv(var, raising=False)
        config = mcp_server.load_config()
        assert config.mode == "local"
        assert config.vector_size == 512
        assert config.epoch_size_ms == 5000
        assert config.distance == "cosine"
        assert config.default_scene_id == "default"

    def test_invalid_mode_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOCI_MCP_MODE", "sqlite")
        with pytest.raises(RuntimeError, match="LOCI_MCP_MODE"):
            mcp_server.load_config()

    def test_invalid_vector_size_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOCI_VECTOR_SIZE", "zero")
        with pytest.raises(RuntimeError, match="LOCI_VECTOR_SIZE"):
            mcp_server.load_config()

    def test_cloud_mode_requires_url_and_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOCI_MCP_MODE", "cloud")
        monkeypatch.delenv("LOCI_CLOUD_URL", raising=False)
        monkeypatch.delenv("LOCI_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="LOCI_CLOUD_URL"):
            mcp_server.load_config()

    def test_reset_client_rereads_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOCI_MCP_MODE", "local")
        monkeypatch.setenv("LOCI_VECTOR_SIZE", "4")
        mcp_server.reset_client()
        first = mcp_server.get_client()
        assert mcp_server.get_config().vector_size == 4
        monkeypatch.setenv("LOCI_VECTOR_SIZE", "8")
        mcp_server.reset_client()
        assert mcp_server.get_client() is not first
        assert mcp_server.get_config().vector_size == 8
        mcp_server.reset_client()

    def test_get_client_is_cached(self, local_env: None) -> None:
        assert mcp_server.get_client() is mcp_server.get_client()


# ---------------------------------------------------------------------------
# remember / recall round-trip
# ---------------------------------------------------------------------------


class TestRememberRecall:
    def test_round_trip_by_similarity(self, local_env: None) -> None:
        remembered = _seed_three()
        for entry in remembered:
            assert set(entry) == {"id", "epoch"}

        results = mcp_server.recall(vector=V_A, limit=2)
        assert isinstance(results, list)
        assert results[0]["id"] == remembered[0]["id"]
        assert results[0]["score"] == pytest.approx(1.0)
        assert results[0]["metadata"] == {"label": "a"}
        assert results[0]["score"] >= results[1]["score"]

    def test_epoch_matches_timestamp_shard(self, local_env: None) -> None:
        entry = mcp_server.remember(V_A, 0.1, 0.1, 0.1, timestamp_ms=2_500)
        assert entry["epoch"] == 2  # 2500 // LOCI_EPOCH_SIZE_MS(1000)

    def test_default_timestamp_is_now(self, local_env: None) -> None:
        before = int(time.time() * 1000)
        entry = mcp_server.remember(V_A, 0.1, 0.1, 0.1)
        after = int(time.time() * 1000)
        results = mcp_server.recall(vector=V_A, limit=1)
        assert isinstance(results, list)
        assert results[0]["id"] == entry["id"]
        assert before <= results[0]["timestamp_ms"] <= after

    def test_place_only_recall(self, local_env: None) -> None:
        remembered = _seed_three()
        results = mcp_server.recall(x=0.1, y=0.1, z=0.1, radius=0.05)
        assert isinstance(results, list)
        assert [r["id"] for r in results] == [remembered[0]["id"]]
        # No query vector -> no similarity score, ordered by recency.
        assert results[0]["score"] is None

    def test_place_only_recall_orders_by_recency(self, local_env: None) -> None:
        _seed_three()
        results = mcp_server.recall(x=0.5, y=0.5, z=0.5, radius=1.0)
        assert isinstance(results, list)
        timestamps = [r["timestamp_ms"] for r in results]
        assert timestamps == sorted(timestamps, reverse=True)
        assert all(r["score"] is None for r in results)

    def test_time_window_recall(self, local_env: None) -> None:
        remembered = _seed_three()
        results = mcp_server.recall(time_start_ms=1_500, time_end_ms=2_500)
        assert isinstance(results, list)
        assert [r["id"] for r in results] == [remembered[1]["id"]]

    def test_open_ended_time_window(self, local_env: None) -> None:
        remembered = _seed_three()
        results = mcp_server.recall(time_start_ms=2_500)  # end defaults to now
        assert isinstance(results, list)
        assert [r["id"] for r in results] == [remembered[2]["id"]]

    def test_scene_filter(self, local_env: None) -> None:
        mcp_server.remember(V_A, 0.1, 0.1, 0.1, timestamp_ms=1_000, scene_id="kitchen")
        mcp_server.remember(V_A, 0.2, 0.2, 0.2, timestamp_ms=2_000, scene_id="garage")
        results = mcp_server.recall(vector=V_A, scene_id="kitchen")
        assert isinstance(results, list)
        assert [r["scene_id"] for r in results] == ["kitchen"]

    def test_recall_result_shape(self, local_env: None) -> None:
        _seed_three()
        results = mcp_server.recall(vector=V_A, limit=1)
        assert isinstance(results, list)
        assert set(results[0]) == {
            "id",
            "x",
            "y",
            "z",
            "timestamp_ms",
            "scene_id",
            "score",
            "metadata",
        }


# ---------------------------------------------------------------------------
# Friendly errors (never tracebacks)
# ---------------------------------------------------------------------------


class TestErrors:
    def test_remember_dim_mismatch(self, local_env: None) -> None:
        result = mcp_server.remember([1.0, 0.0], 0.1, 0.1, 0.1)
        assert set(result) == {"error"}
        assert "dimension 2" in result["error"]
        assert str(VEC_SIZE) in result["error"]
        assert "Traceback" not in result["error"]

    def test_recall_dim_mismatch(self, local_env: None) -> None:
        result = mcp_server.recall(vector=[1.0] * (VEC_SIZE + 1))
        assert isinstance(result, dict)
        assert "dimension" in result["error"]

    def test_remember_out_of_range_position(self, local_env: None) -> None:
        result = mcp_server.remember(V_A, 1.5, 0.1, 0.1)
        assert isinstance(result, dict)
        assert "must be in [0, 1]" in result["error"]

    def test_recall_needs_some_criterion(self, local_env: None) -> None:
        result = mcp_server.recall()
        assert isinstance(result, dict)
        assert "at least one" in result["error"]

    def test_recall_partial_position(self, local_env: None) -> None:
        result = mcp_server.recall(x=0.5)
        assert isinstance(result, dict)
        assert "all three" in result["error"]

    def test_recall_empty_time_window(self, local_env: None) -> None:
        result = mcp_server.recall(time_start_ms=2_000, time_end_ms=1_000)
        assert isinstance(result, dict)
        assert "time window is empty" in result["error"]

    def test_recall_bad_limit_and_radius(self, local_env: None) -> None:
        bad_limit = mcp_server.recall(vector=V_A, limit=0)
        assert isinstance(bad_limit, dict) and "limit" in bad_limit["error"]
        bad_radius = mcp_server.recall(x=0.5, y=0.5, z=0.5, radius=0.0)
        assert isinstance(bad_radius, dict) and "radius" in bad_radius["error"]

    def test_novelty_dim_mismatch(self, local_env: None) -> None:
        result = mcp_server.novelty([1.0])
        assert set(result) == {"error"}
        assert "dimension" in result["error"]


# ---------------------------------------------------------------------------
# novelty
# ---------------------------------------------------------------------------


class TestNovelty:
    def test_empty_memory_is_maximally_novel(self, local_env: None) -> None:
        result = mcp_server.novelty(V_A)
        assert result["novelty"] == pytest.approx(1.0)
        assert result["best_cosine"] == pytest.approx(0.0)
        assert result["nearest"] == []

    def test_re_remembered_vector_is_not_novel(self, local_env: None) -> None:
        _seed_three()
        result = mcp_server.novelty(V_A)
        assert result["novelty"] == pytest.approx(0.0, abs=1e-6)
        assert result["best_cosine"] == pytest.approx(1.0)
        assert len(result["nearest"]) <= 3
        assert result["nearest"][0]["score"] == pytest.approx(1.0)

    def test_orthogonal_vector_is_novel(self, local_env: None) -> None:
        _seed_three()
        result = mcp_server.novelty(V_ORTHO)
        assert result["novelty"] == pytest.approx(1.0, abs=1e-6)
        assert result["best_cosine"] == pytest.approx(0.0)

    def test_position_restricts_comparison(self, local_env: None) -> None:
        _seed_three()
        # V_A was seen at (0.1, 0.1, 0.1); near (0.9, 0.9, 0.9) it is novel.
        near_home = mcp_server.novelty(V_A, x=0.1, y=0.1, z=0.1)
        far_away = mcp_server.novelty(V_A, x=0.9, y=0.9, z=0.9)
        assert near_home["novelty"] == pytest.approx(0.0, abs=1e-6)
        assert far_away["novelty"] == pytest.approx(1.0, abs=1e-6)

    def test_partial_position_rejected(self, local_env: None) -> None:
        result = mcp_server.novelty(V_A, x=0.5, y=0.5)
        assert "all three" in result["error"]


# ---------------------------------------------------------------------------
# trajectory
# ---------------------------------------------------------------------------


class TestTrajectory:
    def test_chronological_ordering_around_anchor(self, local_env: None) -> None:
        remembered = _seed_three(scene="walk")
        result = mcp_server.trajectory(remembered[1]["id"], steps_back=5, steps_forward=5)
        assert isinstance(result, list)
        assert [s["id"] for s in result] == [r["id"] for r in remembered]
        timestamps = [s["timestamp_ms"] for s in result]
        assert timestamps == sorted(timestamps)
        assert set(result[0]) == {"id", "x", "y", "z", "timestamp_ms"}

    def test_steps_limits_respected(self, local_env: None) -> None:
        remembered = _seed_three(scene="walk")
        result = mcp_server.trajectory(remembered[1]["id"], steps_back=0, steps_forward=1)
        assert isinstance(result, list)
        assert [s["id"] for s in result] == [remembered[1]["id"], remembered[2]["id"]]

    def test_unknown_id_is_friendly_error(self, local_env: None) -> None:
        result = mcp_server.trajectory("does-not-exist")
        assert isinstance(result, dict)
        assert "does-not-exist" in result["error"]

    def test_negative_steps_rejected(self, local_env: None) -> None:
        remembered = _seed_three()
        result = mcp_server.trajectory(remembered[0]["id"], steps_back=-1)
        assert isinstance(result, dict)
        assert "non-negative" in result["error"]


# ---------------------------------------------------------------------------
# memory_stats
# ---------------------------------------------------------------------------


class TestMemoryStats:
    def test_shape_and_counts(self, local_env: None) -> None:
        _seed_three()
        stats = mcp_server.memory_stats()
        assert set(stats) == {
            "mode",
            "vector_size",
            "distance",
            "epoch_size_ms",
            "default_scene_id",
            "total_states",
            "oldest_timestamp_ms",
            "newest_timestamp_ms",
        }
        assert stats["mode"] == "local"
        assert stats["vector_size"] == VEC_SIZE
        assert stats["epoch_size_ms"] == 1000
        assert stats["total_states"] == 3
        assert stats["oldest_timestamp_ms"] == 1_000
        assert stats["newest_timestamp_ms"] == 3_000

    def test_empty_memory(self, local_env: None) -> None:
        stats = mcp_server.memory_stats()
        assert stats["total_states"] == 0
        assert stats["oldest_timestamp_ms"] is None
        assert stats["newest_timestamp_ms"] is None


# ---------------------------------------------------------------------------
# loci_* tools (structured 4D spatiotemporal API)
# ---------------------------------------------------------------------------


class TestLociObserve:
    def test_explicit_timestamp_and_metadata_round_trip(self, local_env: None) -> None:
        meta = {"station": "A", "label": "crate", "nested": {"ok": True}}
        obs = mcp_server.loci_observe(0.1, 0.2, 0.3, t=2_500, embedding=V_A, metadata=meta)
        assert set(obs) == {
            "id",
            "epoch",
            "x",
            "y",
            "z",
            "timestamp_ms",
            "scene_id",
            "metadata",
        }
        assert obs["epoch"] == 2
        assert obs["x"] == pytest.approx(0.1)
        assert obs["y"] == pytest.approx(0.2)
        assert obs["z"] == pytest.approx(0.3)
        assert obs["timestamp_ms"] == 2_500
        assert obs["scene_id"] == "default"
        assert obs["metadata"] == meta

        recalled = mcp_server.loci_recall(0.1, 0.2, 0.3, radius=0.05)
        assert recalled["count"] == 1
        assert recalled["results"][0]["id"] == obs["id"]
        assert recalled["results"][0]["metadata"] == meta

    def test_omitted_timestamp_defaults_to_now(self, local_env: None) -> None:
        before = int(time.time() * 1000)
        obs = mcp_server.loci_observe(0.5, 0.5, 0.5, embedding=V_A)
        after = int(time.time() * 1000)
        assert before <= obs["timestamp_ms"] <= after
        assert obs["metadata"] == {}

    def test_whole_float_timestamp_accepted(self, local_env: None) -> None:
        obs = mcp_server.loci_observe(0.1, 0.1, 0.1, t=2_000.0, embedding=V_A)  # type: ignore[arg-type]
        assert obs["timestamp_ms"] == 2_000
        assert type(obs["timestamp_ms"]) is int

    def test_invalid_embedding_rejected(self, local_env: None) -> None:
        assert "required" in mcp_server.loci_observe(0.1, 0.1, 0.1)["error"]
        assert (
            "dimension 2" in mcp_server.loci_observe(0.1, 0.1, 0.1, embedding=[1.0, 0.0])["error"]
        )
        assert "list" in mcp_server.loci_observe(0.1, 0.1, 0.1, embedding="bad")["error"]  # type: ignore[arg-type]
        for bad_elem in (True, False, "x", float("nan"), float("inf"), float("-inf")):
            vec = [bad_elem, 0.0, 0.0, 0.0]
            res = mcp_server.loci_observe(0.1, 0.1, 0.1, embedding=vec)  # type: ignore[arg-type]
            assert set(res) == {"error"}
            assert "finite number" in res["error"]
            assert "Traceback" not in res["error"]

    def test_invalid_coords_rejected(self, local_env: None) -> None:
        for kwargs in (
            {"x": -0.01, "y": 0.5, "z": 0.5},
            {"x": 0.5, "y": 1.01, "z": 0.5},
            {"x": 0.5, "y": 0.5, "z": float("nan")},
            {"x": 0.5, "y": 0.5, "z": float("inf")},
            {"x": True, "y": 0.5, "z": 0.5},
        ):
            res = mcp_server.loci_observe(**kwargs, embedding=V_A)  # type: ignore[arg-type]
            assert set(res) == {"error"}
            assert "Traceback" not in res["error"]

    def test_invalid_metadata_rejected(self, local_env: None) -> None:
        for bad_meta in (
            "not-a-dict",
            [1, 2],
            {"bad": object()},
            {"nan": float("nan")},
            {"inf": float("inf")},
        ):
            res = mcp_server.loci_observe(0.1, 0.1, 0.1, embedding=V_A, metadata=bad_meta)  # type: ignore[arg-type]
            assert set(res) == {"error"}
            assert "metadata" in res["error"]

    def test_invalid_timestamp_rejected(self, local_env: None) -> None:
        for bad_t in (-1, -1000, True, 1.5, float("nan"), "1000"):
            res = mcp_server.loci_observe(0.1, 0.1, 0.1, t=bad_t, embedding=V_A)  # type: ignore[arg-type]
            assert set(res) == {"error"}
            assert "t must be" in res["error"]


class TestLociNovelty:
    def test_empty_store_is_maximally_novel(self, local_env: None) -> None:
        res = mcp_server.loci_novelty(0.1, 0.1, 0.1, t=1_000, embedding=V_A)
        assert set(res) == {"novelty", "best_cosine", "radius", "timestamp_ms", "nearest"}
        assert res["novelty"] == pytest.approx(1.0)
        assert res["best_cosine"] == pytest.approx(0.0)
        assert res["radius"] == pytest.approx(0.3)
        assert res["timestamp_ms"] == 1_000
        assert res["nearest"] == []

    def test_familiar_vs_orthogonal_and_radius(self, local_env: None) -> None:
        mcp_server.loci_observe(0.1, 0.1, 0.1, t=1_000, embedding=V_A)
        familiar = mcp_server.loci_novelty(0.1, 0.1, 0.1, embedding=V_A, radius=0.1)
        ortho = mcp_server.loci_novelty(0.1, 0.1, 0.1, embedding=V_ORTHO, radius=0.1)
        far_away = mcp_server.loci_novelty(0.9, 0.9, 0.9, embedding=V_A, radius=0.1)
        assert familiar["novelty"] == pytest.approx(0.0, abs=1e-6)
        assert familiar["best_cosine"] == pytest.approx(1.0)
        assert ortho["novelty"] == pytest.approx(1.0, abs=1e-6)
        assert far_away["novelty"] == pytest.approx(1.0, abs=1e-6)

    def test_causal_cutoff_ignores_future_observations(self, local_env: None) -> None:
        mcp_server.loci_observe(0.1, 0.1, 0.1, t=5_000, embedding=V_A)
        before = mcp_server.loci_novelty(0.1, 0.1, 0.1, t=2_000, embedding=V_A)
        at_time = mcp_server.loci_novelty(0.1, 0.1, 0.1, t=5_000, embedding=V_A)
        unbounded = mcp_server.loci_novelty(0.1, 0.1, 0.1, embedding=V_A)
        assert before["novelty"] == pytest.approx(1.0)
        assert before["nearest"] == []
        assert at_time["novelty"] == pytest.approx(0.0, abs=1e-6)
        assert unbounded["novelty"] == pytest.approx(0.0, abs=1e-6)

    def test_invalid_inputs_rejected(self, local_env: None) -> None:
        assert "required" in mcp_server.loci_novelty(0.1, 0.1, 0.1)["error"]
        assert "dimension" in mcp_server.loci_novelty(0.1, 0.1, 0.1, embedding=[1.0])["error"]
        assert "must be in [0, 1]" in mcp_server.loci_novelty(1.5, 0.1, 0.1, embedding=V_A)["error"]
        assert "t must be" in mcp_server.loci_novelty(0.1, 0.1, 0.1, t=-5, embedding=V_A)["error"]
        for bad_radius in (0.0, -0.2, float("nan"), True):
            res = mcp_server.loci_novelty(0.1, 0.1, 0.1, embedding=V_A, radius=bad_radius)  # type: ignore[arg-type]
            assert "radius" in res["error"]


class TestLociRecall:
    def test_spatial_radius_and_shape(self, local_env: None) -> None:
        a = mcp_server.loci_observe(0.1, 0.1, 0.1, t=1_000, embedding=V_A, metadata={"s": "a"})
        mcp_server.loci_observe(0.9, 0.9, 0.9, t=2_000, embedding=V_B, metadata={"s": "b"})

        res = mcp_server.loci_recall(0.1, 0.1, 0.1, radius=0.05)
        assert set(res) == {"results", "count", "query"}
        assert res["count"] == 1
        assert [r["id"] for r in res["results"]] == [a["id"]]
        assert res["results"][0]["score"] is None
        assert res["query"] == {
            "x": 0.1,
            "y": 0.1,
            "z": 0.1,
            "radius": 0.05,
            "time_window": None,
            "limit": 10,
        }

    def test_time_window_bounds_and_open_ended(self, local_env: None) -> None:
        a = mcp_server.loci_observe(0.1, 0.1, 0.1, t=1_000, embedding=V_A)
        b = mcp_server.loci_observe(0.1, 0.1, 0.1, t=2_000, embedding=V_B)
        c = mcp_server.loci_observe(0.1, 0.1, 0.1, t=3_000, embedding=V_C)

        bounded = mcp_server.loci_recall(
            0.1, 0.1, 0.1, time_window={"start_ms": 1_500, "end_ms": 2_500}
        )
        assert [r["id"] for r in bounded["results"]] == [b["id"]]
        assert bounded["query"]["time_window"] == {"start_ms": 1_500, "end_ms": 2_500}

        open_end = mcp_server.loci_recall(0.1, 0.1, 0.1, time_window={"start_ms": 2_500})
        assert [r["id"] for r in open_end["results"]] == [c["id"]]

        open_start = mcp_server.loci_recall(0.1, 0.1, 0.1, time_window={"end_ms": 1_500})
        assert [r["id"] for r in open_start["results"]] == [a["id"]]

        all_null = mcp_server.loci_recall(
            0.1, 0.1, 0.1, time_window={"start_ms": None, "end_ms": None}
        )
        assert [r["id"] for r in all_null["results"]] == [c["id"], b["id"], a["id"]]

    def test_limit_and_newest_first_order(self, local_env: None) -> None:
        mcp_server.loci_observe(0.2, 0.2, 0.2, t=1_000, embedding=V_A)
        b = mcp_server.loci_observe(0.2, 0.2, 0.2, t=2_000, embedding=V_B)
        c = mcp_server.loci_observe(0.2, 0.2, 0.2, t=3_000, embedding=V_C)

        res = mcp_server.loci_recall(0.2, 0.2, 0.2, limit=2)
        assert res["count"] == 2
        assert [r["id"] for r in res["results"]] == [c["id"], b["id"]]

    def test_invalid_time_window_radius_and_limit(self, local_env: None) -> None:
        assert (
            "unsupported keys"
            in (
                mcp_server.loci_recall(0.1, 0.1, 0.1, time_window={"start": 0})["error"]  # type: ignore[dict-item]
            )
        )
        assert (
            "empty"
            in (
                mcp_server.loci_recall(
                    0.1, 0.1, 0.1, time_window={"start_ms": 2_000, "end_ms": 1_000}
                )["error"]
            )
        )
        assert (
            "time_window must be an object"
            in (
                mcp_server.loci_recall(0.1, 0.1, 0.1, time_window=[1, 2])["error"]  # type: ignore[arg-type]
            )
        )
        assert (
            "time_window.start_ms"
            in (mcp_server.loci_recall(0.1, 0.1, 0.1, time_window={"start_ms": -1})["error"])
        )
        for bad_radius in (0.0, -0.1, float("nan"), True):
            assert "radius" in mcp_server.loci_recall(0.1, 0.1, 0.1, radius=bad_radius)["error"]  # type: ignore[arg-type]
        for bad_limit in (0, -3, 1.5, True):
            assert "limit" in mcp_server.loci_recall(0.1, 0.1, 0.1, limit=bad_limit)["error"]  # type: ignore[arg-type]


class TestLociDiff:
    def test_changed_vs_unchanged_cells_and_baseline_before_t1(self, local_env: None) -> None:
        # Station A: baseline strictly before t1 (500 < 1000), changed at t=2000.
        a_before = mcp_server.loci_observe(
            0.1, 0.1, 0.1, t=500, embedding=V_A, metadata={"s": "A0"}
        )
        a_after = mcp_server.loci_observe(
            0.1, 0.1, 0.1, t=2_000, embedding=V_ORTHO, metadata={"s": "A1"}
        )
        # Station B: unchanged between t=500 and t=2000.
        mcp_server.loci_observe(0.8, 0.8, 0.8, t=500, embedding=V_B)
        mcp_server.loci_observe(0.8, 0.8, 0.8, t=2_000, embedding=V_B)
        # Station D: only observed before t1 -> NOT marked disappeared or counted.
        mcp_server.loci_observe(0.3, 0.3, 0.3, t=500, embedding=V_A)

        diff = mcp_server.loci_diff(1_000, 2_000, threshold=0.2)
        assert diff["t1"] == 1_000
        assert diff["t2"] == 2_000
        assert diff["threshold"] == pytest.approx(0.2)
        assert diff["cell_resolution"] == 16
        assert diff["source"] == "fallback"
        assert diff["total_cells_compared"] == 2
        assert diff["changed_count"] == 1
        assert diff["truncated"] is False

        entry = diff["changed_cells"][0]
        assert entry["cell"] == [1, 1, 1]
        assert entry["change"] == "changed"
        assert set(entry["bounds"]) == {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}
        assert entry["bounds"]["x_min"] == pytest.approx(1 / 16)
        assert entry["bounds"]["x_max"] == pytest.approx(2 / 16)
        assert entry["distance"] == pytest.approx(1.0)
        assert entry["cosine_similarity"] == pytest.approx(0.0)
        assert entry["before"]["id"] == a_before["id"]
        assert entry["before"]["metadata"] == {"s": "A0"}
        assert entry["after"]["id"] == a_after["id"]
        assert entry["after"]["metadata"] == {"s": "A1"}
        assert set(entry["before"]) == {
            "id",
            "x",
            "y",
            "z",
            "timestamp_ms",
            "scene_id",
            "metadata",
        }

    def test_appearance_single_and_multiple_obs_and_unobserved_baseline(
        self, local_env: None
    ) -> None:
        # Observed <= t1 only -> must NOT be marked disappeared or counted.
        mcp_server.loci_observe(0.2, 0.2, 0.2, t=1_000, embedding=V_A)
        # Single observation in (t1, t2] with no baseline <= t1 -> appeared.
        single = mcp_server.loci_observe(0.8, 0.8, 0.2, t=5_000, embedding=V_B)
        # Multiple observations in (t1, t2] with no baseline <= t1 -> still appeared,
        # reporting the latest observation as `after`.
        mcp_server.loci_observe(0.5, 0.5, 0.5, t=3_000, embedding=V_A)
        latest = mcp_server.loci_observe(0.5, 0.5, 0.5, t=5_500, embedding=V_C)

        diff = mcp_server.loci_diff(2_000, 6_000, threshold=0.2)
        assert diff["total_cells_compared"] == 2
        assert diff["changed_count"] == 2
        by_cell = {tuple(item["cell"]): item for item in diff["changed_cells"]}
        assert (3, 3, 3) not in by_cell

        app_single = by_cell[(12, 12, 3)]
        assert app_single["change"] == "appeared"
        assert app_single["distance"] == pytest.approx(1.0)
        assert app_single["cosine_similarity"] == pytest.approx(0.0)
        assert app_single["before"] is None
        assert app_single["after"]["id"] == single["id"]

        app_multi = by_cell[(8, 8, 8)]
        assert app_multi["change"] == "appeared"
        assert app_multi["distance"] == pytest.approx(1.0)
        assert app_multi["cosine_similarity"] == pytest.approx(0.0)
        assert app_multi["before"] is None
        assert app_multi["after"]["id"] == latest["id"]

        # threshold == 1.0 still reports appearances unconditionally.
        strict_diff = mcp_server.loci_diff(2_000, 6_000, threshold=1.0)
        assert strict_diff["changed_count"] == 2
        assert all(item["change"] == "appeared" for item in strict_diff["changed_cells"])

    def test_appearances_sort_ahead_of_partial_changes(self, local_env: None) -> None:
        # Appeared cell (distance=1.0) with no baseline <= t1.
        appeared = mcp_server.loci_observe(0.2, 0.2, 0.2, t=1_800, embedding=V_ORTHO)
        # Partially changed cell with baseline <= t1 (distance < 1.0).
        mcp_server.loci_observe(0.6, 0.6, 0.6, t=500, embedding=[1.0, 0.0, 0.0, 0.0])
        mcp_server.loci_observe(0.6, 0.6, 0.6, t=1_800, embedding=[0.7, 0.714, 0.0, 0.0])

        diff = mcp_server.loci_diff(1_000, 2_000, threshold=0.2)
        assert diff["total_cells_compared"] == 2
        assert diff["changed_count"] == 2
        first, second = diff["changed_cells"]
        assert first["change"] == "appeared"
        assert first["before"] is None
        assert first["after"]["id"] == appeared["id"]
        assert second["change"] == "changed"
        assert second["before"] is not None
        assert first["distance"] > second["distance"]

    def test_equal_timestamps_returns_empty_diff(self, local_env: None) -> None:
        mcp_server.loci_observe(0.1, 0.1, 0.1, t=1_000, embedding=V_A)
        diff = mcp_server.loci_diff(1_000, 1_000)
        assert diff["total_cells_compared"] == 0
        assert diff["changed_count"] == 0
        assert diff["changed_cells"] == []

    def test_invalid_inputs_rejected(self, local_env: None) -> None:
        assert ">=" in mcp_server.loci_diff(2_000, 1_000)["error"]
        assert "t1 must be" in mcp_server.loci_diff(-1, 1_000)["error"]
        assert "t2 must be" in mcp_server.loci_diff(0, True)["error"]  # type: ignore[arg-type]
        for bad_thr in (-0.01, 1.01, float("nan"), True):
            assert "threshold" in mcp_server.loci_diff(0, 1_000, threshold=bad_thr)["error"]  # type: ignore[arg-type]

    def test_core_delegation_uses_client_diff(
        self, local_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[int, int, float]] = []

        class FakeCoreClient:
            def diff(self, t1: int, t2: int, threshold: float = 0.2) -> dict:
                calls.append((t1, t2, threshold))
                return {"changed_count": 1, "changed_cells": [{"cell": [0, 0, 0]}]}

        monkeypatch.setattr(mcp_server, "get_client", lambda: FakeCoreClient())
        res = mcp_server.loci_diff(100, 200, threshold=0.35)
        assert calls == [(100, 200, 0.35)]
        assert res["source"] == "core"
        assert res["t1"] == 100
        assert res["t2"] == 200
        assert res["threshold"] == pytest.approx(0.35)
        assert res["changed_count"] == 1

    def test_cloud_fallback_sets_truncated_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from loci.schema import WorldState

        monkeypatch.setenv("LOCI_MCP_MODE", "cloud")
        monkeypatch.setenv("LOCI_CLOUD_URL", "https://example.invalid")
        monkeypatch.setenv("LOCI_API_KEY", "test-key")
        monkeypatch.setenv("LOCI_VECTOR_SIZE", str(VEC_SIZE))
        mcp_server.reset_client()

        states = [
            WorldState(
                id="s0",
                x=0.1,
                y=0.1,
                z=0.1,
                timestamp_ms=500,
                vector=V_A,
                scene_id="default",
            ),
            WorldState(
                id="s1",
                x=0.1,
                y=0.1,
                z=0.1,
                timestamp_ms=1_500,
                vector=V_ORTHO,
                scene_id="default",
            ),
        ]
        # Pad to _CLOUD_DIFF_LIMIT (1000) with unchanged states in another cell.
        for i in range(2, mcp_server._CLOUD_DIFF_LIMIT):
            states.append(
                WorldState(
                    id=f"pad-{i}",
                    x=0.9,
                    y=0.9,
                    z=0.9,
                    timestamp_ms=500 + (i % 10),
                    vector=V_B,
                    scene_id="default",
                )
            )

        class FakeCloudClient:
            def query(self, **kwargs: object) -> list[WorldState]:
                assert kwargs["time_window_ms"] == (0, 2_000)
                assert kwargs["limit"] == mcp_server._CLOUD_DIFF_LIMIT
                return states

        monkeypatch.setattr(mcp_server, "get_client", lambda: FakeCloudClient())
        try:
            res = mcp_server.loci_diff(1_000, 2_000, threshold=0.2)
            assert res["source"] == "fallback"
            assert res["truncated"] is True
            assert res["changed_count"] == 1
            assert res["changed_cells"][0]["change"] == "changed"
            assert res["changed_cells"][0]["before"]["id"] == "s0"
            assert res["changed_cells"][0]["after"]["id"] == "s1"
        finally:
            mcp_server.reset_client()


class TestLociStats:
    def test_empty_store(self, local_env: None) -> None:
        stats = mcp_server.loci_stats()
        assert set(stats) == {
            "mode",
            "vector_size",
            "distance",
            "epoch_size_ms",
            "default_scene_id",
            "state_count",
            "query_count",
            "p50_query_latency_ms",
            "bounding_box",
        }
        assert stats["mode"] == "local"
        assert stats["vector_size"] == VEC_SIZE
        assert stats["state_count"] == 0
        assert stats["query_count"] == 0
        assert stats["p50_query_latency_ms"] is None
        assert stats["bounding_box"] is None

    def test_populated_store_bbox_latency_median_and_reset(
        self, local_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mcp_server.loci_observe(0.1, 0.2, 0.3, t=1_000, embedding=V_A)
        mcp_server.loci_observe(0.8, 0.6, 0.9, t=4_000, embedding=V_B)

        # Pre-query validation errors must not count toward query_count.
        assert "error" in mcp_server.loci_recall(1.5, 0.0, 0.0)
        assert mcp_server.loci_stats()["query_count"] == 0

        recorded: list[float] = []
        orig_record = mcp_server._record_query_latency

        def spy_record(elapsed_ms: float) -> None:
            recorded.append(elapsed_ms)
            orig_record(elapsed_ms)

        monkeypatch.setattr(mcp_server, "_record_query_latency", spy_record)

        mcp_server.loci_recall(0.1, 0.2, 0.3, radius=0.2)
        mcp_server.loci_novelty(0.1, 0.2, 0.3, t=2_000, embedding=V_A)
        mcp_server.loci_diff(1_000, 4_000, threshold=0.2)

        assert len(recorded) == 3
        stats = mcp_server.loci_stats()
        assert stats["state_count"] == 2
        assert stats["query_count"] == 3
        assert stats["p50_query_latency_ms"] == pytest.approx(statistics.median(recorded))
        assert stats["bounding_box"] == {
            "x_min": pytest.approx(0.1),
            "x_max": pytest.approx(0.8),
            "y_min": pytest.approx(0.2),
            "y_max": pytest.approx(0.6),
            "z_min": pytest.approx(0.3),
            "z_max": pytest.approx(0.9),
            "t_min_ms": 1_000,
            "t_max_ms": 4_000,
        }

        mcp_server.reset_client()
        after_reset = mcp_server.loci_stats()
        assert after_reset["state_count"] == 0
        assert after_reset["query_count"] == 0
        assert after_reset["p50_query_latency_ms"] is None
        assert after_reset["bounding_box"] is None


# ---------------------------------------------------------------------------
# Server assembly & entry point
# ---------------------------------------------------------------------------


_EXPECTED_TOOLS = [
    "loci_diff",
    "loci_novelty",
    "loci_observe",
    "loci_recall",
    "loci_stats",
    "memory_stats",
    "novelty",
    "recall",
    "remember",
    "trajectory",
]


class TestServerAssembly:
    def test_tool_specs_are_valid_json_schemas(self, local_env: None) -> None:
        assert sorted(spec.name for spec in mcp_server.TOOL_SPECS) == _EXPECTED_TOOLS
        for spec in mcp_server.TOOL_SPECS:
            assert spec.description.strip()
            schema = spec.input_schema
            assert schema["type"] == "object"
            assert schema["additionalProperties"] is False
            props = schema["properties"]
            assert isinstance(props, dict)
            for prop_name, prop_schema in props.items():
                assert isinstance(prop_schema, dict), f"{spec.name}.{prop_name}"
                assert prop_schema.get("description"), (
                    f"{spec.name}.{prop_name} missing description"
                )
            for req in schema.get("required", []):
                assert req in props, f"{spec.name} required key {req!r} missing from properties"

    def test_build_server_registers_all_tools(self, local_env: None) -> None:
        pytest.importorskip("mcp")
        import anyio

        server = mcp_server.build_server()
        assert server.name == "loci-memory"
        tools = anyio.run(server.list_tools)
        assert sorted(t.name for t in tools) == _EXPECTED_TOOLS
        by_name = {t.name: t for t in tools}
        assert "Store an observation" in (by_name["remember"].description or "")

    def test_no_forget_tool(self, local_env: None) -> None:
        # The client API has no safe targeted deletion; the contract is to
        # omit `forget` entirely rather than ship a stub.
        assert not hasattr(mcp_server, "forget")
        assert all(fn.__name__ != "forget" for fn in mcp_server._TOOLS)
        assert all(spec.name != "forget" for spec in mcp_server.TOOL_SPECS)

    def test_main_help_exits_cleanly(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("sys.argv", ["loci-mcp", "--help"])
        with pytest.raises(SystemExit) as excinfo:
            mcp_server.main()
        assert excinfo.value.code == 0
        out = capsys.readouterr().out
        assert "loci-mcp" in out
        assert "--transport" in out

    def test_main_fails_fast_on_bad_config(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("sys.argv", ["loci-mcp"])
        monkeypatch.setenv("LOCI_MCP_MODE", "bogus")
        monkeypatch.delenv("LOCI_MCP_TRANSPORT", raising=False)
        with pytest.raises(SystemExit) as excinfo:
            mcp_server.main()
        assert excinfo.value.code == 2
        assert "LOCI_MCP_MODE" in capsys.readouterr().err

    def test_main_fastmcp_missing_sdk_fails_cleanly(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("sys.argv", ["loci-mcp", "--transport", "fastmcp"])
        monkeypatch.setenv("LOCI_MCP_MODE", "local")
        for mod_name in list(sys.modules):
            if mod_name == "mcp" or mod_name.startswith("mcp."):
                monkeypatch.delitem(sys.modules, mod_name, raising=False)

        real_import = builtins.__import__

        def block_mcp(name: str, *args: object, **kwargs: object) -> object:
            if name == "mcp" or name.startswith("mcp."):
                raise ModuleNotFoundError("blocked mcp")
            return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(builtins, "__import__", block_mcp)
        with pytest.raises(SystemExit) as excinfo:
            mcp_server.main()
        assert excinfo.value.code == 2
        assert "loci-stdb[mcp]" in capsys.readouterr().err

    def test_main_invalid_transport_flag_exits_2(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("sys.argv", ["loci-mcp", "--transport", "http"])
        with pytest.raises(SystemExit) as excinfo:
            mcp_server.main()
        assert excinfo.value.code == 2
        assert "--transport" in capsys.readouterr().err

    def test_main_invalid_transport_env_exits_2(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("sys.argv", ["loci-mcp"])
        monkeypatch.setenv("LOCI_MCP_TRANSPORT", "http")
        with pytest.raises(SystemExit) as excinfo:
            mcp_server.main()
        assert excinfo.value.code == 2
        assert "LOCI_MCP_TRANSPORT" in capsys.readouterr().err
