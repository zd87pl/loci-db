"""Comprehensive tests for spatial-temporal diff (client.diff / compute_spatial_diff).

Uses real LocalLociClient, WorldState, MemoryStore, HilbertCurve(p, 3),
ConsolidationPolicy, and real QdrantClient(":memory:") — no storage or index mocks.
"""

from __future__ import annotations

import json
import math
import time
from unittest.mock import patch

import numpy as np
import pytest
from hilbertcurve.hilbertcurve import HilbertCurve
from qdrant_client import QdrantClient

from loci import (
    CellChange,
    CellSnapshot,
    DiffSummary,
    LocalLociClient,
    LociClient,
    SpatialDiffResult,
    WorldState,
)
from loci.spatial.hilbert import SpatialBounds
from loci.temporal.consolidation import ConsolidationPolicy
from loci.temporal.diff import encode_hilbert_3d

VEC_SIZE = 4


def _make_client(
    *,
    vector_size: int = VEC_SIZE,
    spatial_resolution: int = 4,
    distance: str = "cosine",
    epoch_size_ms: int = 5000,
    consolidation_policy: ConsolidationPolicy | None = None,
) -> LocalLociClient:
    return LocalLociClient(
        epoch_size_ms=epoch_size_ms,
        spatial_resolution=spatial_resolution,
        vector_size=vector_size,
        decay_lambda=0.0,
        distance=distance,
        consolidation_policy=consolidation_policy,
    )


def _state(
    x: float,
    y: float,
    z: float,
    ts: int,
    vector: list[float],
    *,
    scene_id: str = "room",
    confidence: float = 1.0,
    metadata: dict | None = None,
) -> WorldState:
    return WorldState(
        x=x,
        y=y,
        z=z,
        timestamp_ms=ts,
        vector=vector,
        scene_id=scene_id,
        confidence=confidence,
        metadata=metadata if metadata is not None else {},
    )


def _ref_hilbert_3d(x: float, y: float, z: float, order: int) -> tuple[int, tuple[int, int, int]]:
    side = (1 << order) - 1
    ix = max(0, min(side, int(round(x * side))))
    iy = max(0, min(side, int(round(y * side))))
    iz = max(0, min(side, int(round(z * side))))
    key = int(HilbertCurve(p=order, n=3).distance_from_point([ix, iy, iz]))
    return key, (ix, iy, iz)


def _unit_vec(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    return (arr / np.linalg.norm(arr)).tolist()


def _cell_center(ix: int, iy: int, iz: int, order: int) -> tuple[float, float, float]:
    side = (1 << order) - 1
    return (ix / side, iy / side, iz / side)


# ---------------------------------------------------------------------------
# 1. 3D Hilbert encoding bit-for-bit parity
# ---------------------------------------------------------------------------


class TestHilbert3DEncoding:
    @pytest.mark.parametrize("order", [1, 2])
    def test_exhaustive_grid_parity(self, order: int) -> None:
        side = 1 << order
        curve = HilbertCurve(p=order, n=3)
        coords = [(ix, iy, iz) for ix in range(side) for iy in range(side) for iz in range(side)]
        denom = side - 1
        xs = np.array([c[0] / denom for c in coords], dtype=np.float64)
        ys = np.array([c[1] / denom for c in coords], dtype=np.float64)
        zs = np.array([c[2] / denom for c in coords], dtype=np.float64)

        keys, grid = encode_hilbert_3d(xs, ys, zs, order)
        assert grid.shape == (len(coords), 3)
        for i, (ix, iy, iz) in enumerate(coords):
            expected = curve.distance_from_point([ix, iy, iz])
            assert int(keys[i]) == expected
            assert tuple(int(v) for v in grid[i]) == (ix, iy, iz)

    @pytest.mark.parametrize("order", [4, 8])
    def test_random_and_boundary_parity(self, order: int) -> None:
        rng = np.random.default_rng(42 + order)
        curve = HilbertCurve(p=order, n=3)
        side = (1 << order) - 1

        boundary_pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.5, 0.5, 0.5],
                # Half-way rounding probes (round-half-to-even).
                [0.5 / side, 1.5 / side, 2.5 / side],
                [3.5 / side, 4.5 / side, 5.5 / side],
            ],
            dtype=np.float64,
        )
        rand_pts = rng.uniform(0.0, 1.0, size=(200, 3))
        pts = np.vstack([boundary_pts, rand_pts])

        keys, grid = encode_hilbert_3d(pts[:, 0], pts[:, 1], pts[:, 2], order)
        for i in range(len(pts)):
            ix = max(0, min(side, int(round(float(pts[i, 0]) * side))))
            iy = max(0, min(side, int(round(float(pts[i, 1]) * side))))
            iz = max(0, min(side, int(round(float(pts[i, 2]) * side))))
            assert tuple(int(v) for v in grid[i]) == (ix, iy, iz)
            assert int(keys[i]) == curve.distance_from_point([ix, iy, iz])

    def test_half_way_round_half_to_even(self) -> None:
        order = 4
        side = (1 << order) - 1
        # Exact .5 values: round(0.5)=0, round(1.5)=2, round(2.5)=2, round(3.5)=4
        xs = np.array([0.5 / side, 2.5 / side], dtype=np.float64)
        ys = np.array([1.5 / side, 3.5 / side], dtype=np.float64)
        zs = np.array([0.0, 1.0], dtype=np.float64)
        keys, grid = encode_hilbert_3d(xs, ys, zs, order)
        curve = HilbertCurve(p=order, n=3)
        expected_grid = [(0, 2, 0), (2, 4, side)]
        for i, exp in enumerate(expected_grid):
            assert tuple(int(v) for v in grid[i]) == exp
            assert int(keys[i]) == curve.distance_from_point(list(exp))

    def test_order_above_21_fallback(self) -> None:
        order = 22
        curve = HilbertCurve(p=order, n=3)
        side = (1 << order) - 1
        pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [0.25, 0.5, 0.75],
                [0.123456, 0.654321, 0.999999],
            ],
            dtype=np.float64,
        )
        keys, grid = encode_hilbert_3d(pts[:, 0], pts[:, 1], pts[:, 2], order)
        for i in range(len(pts)):
            ix = max(0, min(side, int(round(float(pts[i, 0]) * side))))
            iy = max(0, min(side, int(round(float(pts[i, 1]) * side))))
            iz = max(0, min(side, int(round(float(pts[i, 2]) * side))))
            assert tuple(int(v) for v in grid[i]) == (ix, iy, iz)
            assert int(keys[i]) == curve.distance_from_point([ix, iy, iz])
        # Verify key exceeds uint64 max for (1, 1, 1) corner or far point.
        assert max(int(k) for k in keys) > (1 << 63)


# ---------------------------------------------------------------------------
# 2. Unchanged room => empty diff
# ---------------------------------------------------------------------------


class TestUnchangedRoom:
    def test_identical_room_produces_empty_diff(self) -> None:
        client = _make_client(spatial_resolution=4)
        positions = [
            _cell_center(1, 2, 3, 4),
            _cell_center(5, 6, 7, 4),
            _cell_center(10, 11, 12, 4),
        ]
        vecs = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
        for (x, y, z), vec in zip(positions, vecs, strict=True):
            client.insert(_state(x, y, z, ts=1000, vector=vec))
            client.insert(_state(x, y, z, ts=2000, vector=vec))

        diff = client.diff(1000, 2000, threshold=0.1)
        assert isinstance(diff, SpatialDiffResult)
        assert len(diff) == 0
        assert not diff
        assert list(diff) == []
        assert diff.summary.changed == 0
        assert diff.summary.appeared == 0
        assert diff.summary.disappeared == 0
        assert diff.summary.unchanged == 3
        assert diff.summary.cells_compared == 3
        assert "(no changes)" in diff.format()

    def test_small_noise_below_threshold_is_empty(self) -> None:
        client = _make_client(spatial_resolution=4)
        pos = _cell_center(4, 4, 4, 4)
        v1 = _unit_vec([1.0, 0.0, 0.0, 0.0])
        v2 = _unit_vec([0.99, 0.1, 0.0, 0.0])  # cosine drift ~ 0.005 << 0.1
        client.insert(_state(*pos, ts=1000, vector=v1))
        client.insert(_state(*pos, ts=2000, vector=v2))

        diff = client.diff(1000, 2000, threshold=0.1)
        assert len(diff) == 0
        assert diff.summary.unchanged == 1


# ---------------------------------------------------------------------------
# 3. Moved object => exact 2-cell diff
# ---------------------------------------------------------------------------


class TestMovedObject:
    def test_moved_object_returns_vacated_and_occupied_cells(self) -> None:
        res = 4
        client = _make_client(spatial_resolution=res)

        desk = _cell_center(1, 1, 1, res)
        chair = _cell_center(3, 2, 1, res)
        station_a = _cell_center(2, 8, 3, res)
        station_b = _cell_center(12, 4, 9, res)

        # Static furniture at both timestamps.
        client.insert(
            _state(*desk, ts=1000, vector=[1.0, 0.0, 0.0, 0.0], metadata={"label": "desk"})
        )
        client.insert(
            _state(*chair, ts=1000, vector=[0.0, 1.0, 0.0, 0.0], metadata={"label": "chair"})
        )
        mug_t1_id = client.insert(
            _state(*station_a, ts=1000, vector=[0.0, 0.0, 1.0, 0.0], metadata={"label": "mug"})
        )

        client.insert(
            _state(*desk, ts=2000, vector=[1.0, 0.0, 0.0, 0.0], metadata={"label": "desk"})
        )
        client.insert(
            _state(*chair, ts=2000, vector=[0.0, 1.0, 0.0, 0.0], metadata={"label": "chair"})
        )
        mug_t2_id = client.insert(
            _state(*station_b, ts=2000, vector=[0.0, 0.0, 1.0, 0.0], metadata={"label": "mug"})
        )

        diff = client.diff(1000, 2000, threshold=0.1)
        assert len(diff) == 2
        assert bool(diff) is True
        assert diff.summary.changed == 0
        assert diff.summary.disappeared == 1
        assert diff.summary.appeared == 1
        assert diff.summary.unchanged == 2
        assert diff.summary.t1_cells == 3
        assert diff.summary.t2_cells == 3
        assert diff.summary.t1_states == 3
        assert diff.summary.t2_states == 3

        by_kind = {c.kind: c for c in diff}
        assert set(by_kind.keys()) == {"disappeared", "appeared"}

        exp_a_key, exp_a_cell = _ref_hilbert_3d(*station_a, res)
        exp_b_key, exp_b_cell = _ref_hilbert_3d(*station_b, res)

        gone = by_kind["disappeared"]
        assert isinstance(gone, CellChange)
        assert gone.hilbert_key == exp_a_key
        assert gone.cell == exp_a_cell
        assert gone.drift is None
        assert gone.after is None
        assert isinstance(gone.before, CellSnapshot)
        assert gone.before.state_ids == (mug_t1_id,)
        assert gone.before.representative_id == mug_t1_id
        assert gone.before.metadata == {"label": "mug"}
        assert gone.before.timestamp_min_ms == 1000
        assert gone.before.timestamp_max_ms == 1000
        assert gone.before.count == 1
        assert gone.position == pytest.approx(station_a)

        new = by_kind["appeared"]
        assert new.hilbert_key == exp_b_key
        assert new.cell == exp_b_cell
        assert new.drift is None
        assert new.before is None
        assert isinstance(new.after, CellSnapshot)
        assert new.after.state_ids == (mug_t2_id,)
        assert new.after.representative_id == mug_t2_id
        assert new.after.metadata == {"label": "mug"}
        assert new.after.timestamp_min_ms == 2000
        assert new.after.timestamp_max_ms == 2000
        assert new.after.count == 1
        assert new.position == pytest.approx(station_b)


# ---------------------------------------------------------------------------
# 4. In-place mutation & drift metrics + zero-norm guard
# ---------------------------------------------------------------------------


class TestDriftMetrics:
    def test_cosine_drift_accuracy(self) -> None:
        client = _make_client(distance="cosine")
        pos = _cell_center(5, 5, 5, 4)
        v1 = [1.0, 0.0, 0.0, 0.0]
        v2 = [0.6, 0.8, 0.0, 0.0]  # cos_sim = 0.6 => drift = 0.4
        client.insert(_state(*pos, ts=100, vector=v1, metadata={"label": "before"}))
        client.insert(_state(*pos, ts=200, vector=v2, metadata={"label": "after"}))

        diff = client.diff(100, 200, threshold=0.1)
        assert len(diff) == 1
        change = diff.changes[0]
        assert change.kind == "changed"
        assert change.drift == pytest.approx(0.4, abs=1e-6)
        assert change.before is not None and change.before.metadata == {"label": "before"}
        assert change.after is not None and change.after.metadata == {"label": "after"}
        assert change.before_cell == change.cell
        assert change.before_hilbert_key == change.hilbert_key
        assert change.radius_matched is False

    def test_euclidean_drift_accuracy(self) -> None:
        client = _make_client(distance="euclidean")
        pos = _cell_center(5, 5, 5, 4)
        v1 = [1.0, 2.0, 3.0, 4.0]
        v2 = [4.0, 6.0, 3.0, 4.0]  # ||v1 - v2||_2 = 5.0
        client.insert(_state(*pos, ts=100, vector=v1))
        client.insert(_state(*pos, ts=200, vector=v2))

        diff = client.diff(100, 200, threshold=0.1)
        assert len(diff) == 1
        assert diff.distance == "euclidean"
        assert diff.changes[0].drift == pytest.approx(5.0, abs=1e-6)

    def test_dot_drift_accuracy(self) -> None:
        client = _make_client(distance="dot")
        pos = _cell_center(5, 5, 5, 4)
        v1 = [1.0, 0.0, 0.0, 0.0]
        v2 = [0.25, 0.5, 0.0, 0.0]  # 1.0 - dot(v1, v2) = 0.75
        client.insert(_state(*pos, ts=100, vector=v1))
        client.insert(_state(*pos, ts=200, vector=v2))

        diff = client.diff(100, 200, threshold=0.1)
        assert len(diff) == 1
        assert diff.distance == "dot"
        assert diff.changes[0].drift == pytest.approx(0.75, abs=1e-6)

    def test_cosine_zero_norm_guards(self) -> None:
        client = _make_client(distance="cosine")
        both_zero = _cell_center(2, 2, 2, 4)
        one_zero = _cell_center(8, 8, 8, 4)

        client.insert(_state(*both_zero, ts=100, vector=[0.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*both_zero, ts=200, vector=[0.0, 0.0, 0.0, 0.0]))

        client.insert(_state(*one_zero, ts=100, vector=[0.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*one_zero, ts=200, vector=[1.0, 0.0, 0.0, 0.0]))

        diff = client.diff(100, 200, threshold=0.1)
        # both_zero has drift 0.0 (unchanged); one_zero has drift 1.0 (changed).
        assert len(diff) == 1
        assert diff.summary.unchanged == 1
        assert diff.changes[0].drift == pytest.approx(1.0, abs=1e-6)
        assert diff.changes[0].cell == (8, 8, 8)

    def test_distance_override_parameter(self) -> None:
        client = _make_client(distance="cosine")
        pos = _cell_center(3, 3, 3, 4)
        client.insert(_state(*pos, ts=100, vector=[0.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*pos, ts=200, vector=[3.0, 4.0, 0.0, 0.0]))

        diff = client.diff(100, 200, threshold=1.0, distance="euclidean")
        assert diff.distance == "euclidean"
        assert len(diff) == 1
        assert diff.changes[0].drift == pytest.approx(5.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 5. Threshold strictness
# ---------------------------------------------------------------------------


class TestThresholdStrictness:
    def test_strict_greater_than_comparison(self) -> None:
        client = _make_client(distance="euclidean")
        pos = _cell_center(4, 4, 4, 4)
        # Exact power-of-two euclidean drift = 0.5
        client.insert(_state(*pos, ts=100, vector=[0.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*pos, ts=200, vector=[0.5, 0.0, 0.0, 0.0]))

        # drift < threshold => empty
        assert len(client.diff(100, 200, threshold=1.0)) == 0
        # drift == threshold => empty (strict >)
        assert len(client.diff(100, 200, threshold=0.5)) == 0
        # drift > threshold => changed
        diff = client.diff(100, 200, threshold=0.25)
        assert len(diff) == 1
        assert diff.changes[0].drift == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 6. Radius matching
# ---------------------------------------------------------------------------


class TestRadiusMatching:
    def test_boundary_jitter_suppressed_with_radius(self) -> None:
        res = 4  # side = 15, cell width = 1/15 ~= 0.0667
        client = _make_client(spatial_resolution=res)
        # Straddle boundary between ix=7 (<= 0.5) and ix=8 (> 0.5) along x.
        p1 = (0.49, 0.5, 0.5)
        p2 = (0.51, 0.5, 0.5)
        vec = [1.0, 0.0, 0.0, 0.0]

        client.insert(_state(*p1, ts=100, vector=vec))
        client.insert(_state(*p2, ts=200, vector=vec))

        exact = client.diff(100, 200, threshold=0.1, radius=0.0)
        assert len(exact) == 2
        assert exact.summary.appeared == 1
        assert exact.summary.disappeared == 1
        assert exact.summary.radius_matches == 0

        matched = client.diff(100, 200, threshold=0.1, radius=0.15)
        assert len(matched) == 0
        assert matched.summary.radius_matches == 1
        assert matched.summary.unchanged == 1
        assert matched.summary.appeared == 0
        assert matched.summary.disappeared == 0

    def test_cross_boundary_embedding_change_emits_single_changed(self) -> None:
        res = 4
        client = _make_client(spatial_resolution=res, distance="cosine")
        p1 = (0.49, 0.5, 0.5)
        p2 = (0.51, 0.5, 0.5)
        key1, cell1 = _ref_hilbert_3d(*p1, res)
        key2, cell2 = _ref_hilbert_3d(*p2, res)
        assert cell1 != cell2

        client.insert(_state(*p1, ts=100, vector=[1.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*p2, ts=200, vector=[0.0, 1.0, 0.0, 0.0]))

        diff = client.diff(100, 200, threshold=0.1, radius=0.15)
        assert len(diff) == 1
        assert diff.summary.changed == 1
        assert diff.summary.radius_matches == 1
        c = diff.changes[0]
        assert c.kind == "changed"
        assert c.radius_matched is True
        assert c.before_cell == cell1
        assert c.before_hilbert_key == key1
        assert c.cell == cell2
        assert c.hilbert_key == key2
        assert c.drift == pytest.approx(1.0, abs=1e-6)

    def test_deterministic_greedy_one_to_one_matching(self) -> None:
        res = 4  # side = 15
        client = _make_client(spatial_resolution=res, distance="cosine")
        # All four points sit in distinct cells (ix = 2, 4, 3, 5) so neither pair
        # matches exactly; both must go through greedy closest-first radius matching.
        a1 = (0.16, 0.5, 0.5)  # cell 2
        b1 = (0.18, 0.5, 0.5)  # cell 3; dist(a1, b1) = 0.02
        a2 = (0.24, 0.5, 0.5)  # cell 4; dist(a2, b1) = 0.06
        b2 = (0.31, 0.5, 0.5)  # cell 5; dist(a2, b2) = 0.07, dist(a1, b2) = 0.15

        cells = {_ref_hilbert_3d(*p, res)[1] for p in (a1, b1, a2, b2)}
        assert len(cells) == 4

        id_a1 = client.insert(_state(*a1, ts=100, vector=[1.0, 0.0, 0.0, 0.0]))
        id_a2 = client.insert(_state(*a2, ts=100, vector=[0.0, 1.0, 0.0, 0.0]))
        id_b1 = client.insert(_state(*b1, ts=200, vector=[1.0, 0.0, 0.0, 0.0]))
        id_b2 = client.insert(_state(*b2, ts=200, vector=[0.0, 0.0, 1.0, 0.0]))

        # radius=0.10: (a1, b1) matches first (dist 0.02) and is suppressed (same vec);
        # remaining (a2, b2) has dist 0.07 <= 0.10 and changed vec => 1 changed.
        diff = client.diff(100, 200, threshold=0.1, radius=0.10)
        assert diff.summary.radius_matches == 2
        assert diff.summary.unchanged == 1
        assert diff.summary.changed == 1
        assert len(diff) == 1
        c = diff.changes[0]
        assert c.radius_matched is True
        assert c.before is not None and c.before.representative_id == id_a2
        assert c.after is not None and c.after.representative_id == id_b2
        assert id_a1 != id_b1

        # Tie-breaking & 1-to-1 excess check: use exact binary offsets (0.125)
        # so both candidate distances are bit-identical in IEEE-754 float64.
        client_tie = _make_client(spatial_resolution=res, distance="cosine")
        t1_p = (0.50, 0.5, 0.5)  # cell (8, 8, 8)
        t2_left = (0.375, 0.5, 0.5)  # cell (6, 8, 8), exact dist = 0.125
        t2_right = (0.625, 0.5, 0.5)  # cell (9, 8, 8), exact dist = 0.125
        k_left, _ = _ref_hilbert_3d(*t2_left, res)
        k_right, _ = _ref_hilbert_3d(*t2_right, res)
        winner_key = min(k_left, k_right)
        loser_key = max(k_left, k_right)

        client_tie.insert(_state(*t1_p, ts=100, vector=[1.0, 0.0, 0.0, 0.0]))
        client_tie.insert(_state(*t2_left, ts=200, vector=[0.0, 1.0, 0.0, 0.0]))
        client_tie.insert(_state(*t2_right, ts=200, vector=[0.0, 0.0, 1.0, 0.0]))

        tie_diff = client_tie.diff(100, 200, threshold=0.1, radius=0.15)
        assert tie_diff.summary.radius_matches == 1
        assert tie_diff.summary.changed == 1
        assert tie_diff.summary.appeared == 1
        by_kind = {ch.kind: ch for ch in tie_diff}
        assert by_kind["changed"].hilbert_key == winner_key
        assert by_kind["changed"].radius_matched is True
        assert by_kind["appeared"].hilbert_key == loser_key


# ---------------------------------------------------------------------------
# 7. Region filter (SpatialBounds and dict)
# ---------------------------------------------------------------------------


class TestRegionFilter:
    @pytest.mark.parametrize("as_dict", [False, True])
    def test_region_scopes_diff(self, as_dict: bool) -> None:
        client = _make_client(spatial_resolution=4)
        inside = _cell_center(2, 2, 2, 4)
        outside = _cell_center(13, 13, 13, 4)

        client.insert(_state(*inside, ts=100, vector=[1.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*inside, ts=200, vector=[0.0, 1.0, 0.0, 0.0]))
        client.insert(_state(*outside, ts=100, vector=[1.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*outside, ts=200, vector=[0.0, 1.0, 0.0, 0.0]))

        region: SpatialBounds | dict
        if as_dict:
            region = {
                "x_min": 0.0,
                "x_max": 0.5,
                "y_min": 0.0,
                "y_max": 0.5,
                "z_min": 0.0,
                "z_max": 0.5,
            }
        else:
            region = SpatialBounds(x_min=0.0, x_max=0.5, y_min=0.0, y_max=0.5, z_min=0.0, z_max=0.5)

        diff = client.diff(100, 200, threshold=0.1, region=region)
        assert len(diff) == 1
        assert diff.changes[0].cell == (2, 2, 2)
        assert diff.region == SpatialBounds(
            x_min=0.0, x_max=0.5, y_min=0.0, y_max=0.5, z_min=0.0, z_max=0.5
        )


# ---------------------------------------------------------------------------
# 8. Window semantics
# ---------------------------------------------------------------------------


class TestWindowSemantics:
    def test_inclusive_ranges_and_mixed_int_tuple(self) -> None:
        client = _make_client(spatial_resolution=4)
        c1 = _cell_center(1, 1, 1, 4)
        c2 = _cell_center(5, 5, 5, 4)

        # Out-of-window noise before and after.
        client.insert(_state(*c2, ts=99, vector=[0.0, 0.0, 1.0, 0.0]))
        client.insert(_state(*c1, ts=100, vector=[1.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*c1, ts=150, vector=[1.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*c2, ts=151, vector=[0.0, 0.0, 1.0, 0.0]))

        # Single int t2 includes only ts=200.
        client.insert(_state(*c1, ts=200, vector=[0.0, 1.0, 0.0, 0.0]))
        client.insert(_state(*c2, ts=201, vector=[0.0, 0.0, 1.0, 0.0]))

        diff = client.diff((100, 150), 200, threshold=0.1)
        assert diff.t1 == (100, 150)
        assert diff.t2 == (200, 200)
        assert diff.summary.t1_states == 2
        assert diff.summary.t2_states == 1
        assert len(diff) == 1
        assert diff.changes[0].kind == "changed"
        assert diff.changes[0].cell == (1, 1, 1)

    def test_empty_windows(self) -> None:
        client = _make_client(spatial_resolution=4)
        c1 = _cell_center(1, 1, 1, 4)
        c2 = _cell_center(5, 5, 5, 4)
        client.insert(_state(*c1, ts=100, vector=[1.0, 0.0, 0.0, 0.0]))
        client.insert(_state(*c2, ts=200, vector=[0.0, 1.0, 0.0, 0.0]))

        # Empty t1 => all appeared.
        d1 = client.diff(999, 200)
        assert len(d1) == 1
        assert d1.changes[0].kind == "appeared"
        assert d1.summary.t1_states == 0

        # Empty t2 => all disappeared.
        d2 = client.diff(100, 999)
        assert len(d2) == 1
        assert d2.changes[0].kind == "disappeared"
        assert d2.summary.t2_states == 0

        # Both empty.
        d3 = client.diff(888, 999)
        assert len(d3) == 0
        assert d3.summary.t1_states == 0
        assert d3.summary.t2_states == 0
        assert d3.summary.cells_compared == 0


# ---------------------------------------------------------------------------
# 9. Reduce modes
# ---------------------------------------------------------------------------


class TestReduceModes:
    def test_mean_smooths_noise_and_picks_latest_metadata(self) -> None:
        client = _make_client(spatial_resolution=4, distance="cosine")
        pos = _cell_center(4, 4, 4, 4)
        # t1 has [1, 0, 0, 0]
        client.insert(_state(*pos, ts=100, vector=[1.0, 0.0, 0.0, 0.0], metadata={"seq": 0}))
        # t2 has symmetric noise around [1, 0, 0, 0] whose mean is [1, 0, 0, 0].
        client.insert(_state(*pos, ts=200, vector=[1.0, 0.5, 0.0, 0.0], metadata={"seq": 1}))
        latest_id = client.insert(
            _state(*pos, ts=250, vector=[1.0, -0.5, 0.0, 0.0], metadata={"seq": 2})
        )

        # With mean: exact match => unchanged.
        mean_diff = client.diff(100, (200, 250), threshold=0.05, reduce="mean")
        assert len(mean_diff) == 0
        assert mean_diff.summary.unchanged == 1
        assert mean_diff.reduce == "mean"

        # With latest: sees the noisy newest observation and its metadata.
        latest_diff = client.diff(100, (200, 250), threshold=0.05, reduce="latest")
        assert len(latest_diff) == 1
        assert latest_diff.changes[0].after is not None
        assert latest_diff.changes[0].after.representative_id == latest_id
        assert latest_diff.changes[0].after.metadata == {"seq": 2}
        assert latest_diff.changes[0].after.count == 2

    def test_mean_representative_is_latest_observation(self) -> None:
        client = _make_client(spatial_resolution=4, distance="euclidean")
        pos = _cell_center(4, 4, 4, 4)
        client.insert(_state(*pos, ts=100, vector=[0.0, 0.0, 0.0, 0.0], metadata={"tag": "t1"}))
        client.insert(_state(*pos, ts=200, vector=[1.0, 0.0, 0.0, 0.0], metadata={"tag": "early"}))
        rep_id = client.insert(
            _state(*pos, ts=250, vector=[3.0, 0.0, 0.0, 0.0], metadata={"tag": "late"})
        )

        diff = client.diff(100, (200, 250), threshold=0.1, reduce="mean")
        assert len(diff) == 1
        c = diff.changes[0]
        assert c.drift == pytest.approx(2.0)  # mean([1, 3]) = 2.0
        assert c.after is not None
        assert c.after.representative_id == rep_id
        assert c.after.metadata == {"tag": "late"}
        assert c.after.timestamp_min_ms == 200
        assert c.after.timestamp_max_ms == 250

    def test_medoid_resists_outlier_and_keeps_observed_metadata(self) -> None:
        client = _make_client(spatial_resolution=4, distance="euclidean")
        pos = _cell_center(6, 6, 6, 4)
        client.insert(_state(*pos, ts=100, vector=[0.0, 0.0, 0.0, 0.0], metadata={"tag": "base"}))
        # Two tight inliers at [0, 0, 0, 0] and one huge outlier at [100, 0, 0, 0].
        client.insert(
            _state(*pos, ts=200, vector=[0.0, 0.0, 0.0, 0.0], metadata={"tag": "inlier_1"})
        )
        client.insert(
            _state(*pos, ts=210, vector=[0.0, 0.0, 0.0, 0.0], metadata={"tag": "inlier_2"})
        )
        client.insert(
            _state(*pos, ts=220, vector=[100.0, 0.0, 0.0, 0.0], metadata={"tag": "outlier"})
        )

        # Mean is pulled to 33.3 => changed.
        assert len(client.diff(100, (200, 220), threshold=0.5, reduce="mean")) == 1
        # Latest is the outlier => changed.
        assert len(client.diff(100, (200, 220), threshold=0.5, reduce="latest")) == 1
        # Medoid picks an actual inlier [0, 0, 0, 0] => unchanged.
        medoid_same = client.diff(100, (200, 220), threshold=0.5, reduce="medoid")
        assert len(medoid_same) == 0
        assert medoid_same.summary.unchanged == 1

        # Also verify medoid preserves the winning observed vector's metadata.
        pos2 = _cell_center(9, 9, 9, 4)
        client.insert(_state(*pos2, ts=100, vector=[0.0, 0.0, 0.0, 0.0]))
        client.insert(
            _state(*pos2, ts=200, vector=[5.0, 0.0, 0.0, 0.0], metadata={"tag": "inlier"})
        )
        client.insert(
            _state(*pos2, ts=210, vector=[5.0, 0.0, 0.0, 0.0], metadata={"tag": "inlier"})
        )
        client.insert(
            _state(*pos2, ts=220, vector=[50.0, 0.0, 0.0, 0.0], metadata={"tag": "outlier"})
        )
        medoid_diff = client.diff(100, (200, 220), threshold=0.5, reduce="medoid")
        assert len(medoid_diff) == 1
        c = medoid_diff.changes[0]
        assert c.drift == pytest.approx(5.0)
        assert c.after is not None
        assert c.after.metadata == {"tag": "inlier"}


# ---------------------------------------------------------------------------
# 10. scene_id, min_confidence, and include_summaries
# ---------------------------------------------------------------------------


class TestFiltersAndSummaries:
    def test_scene_id_and_min_confidence_filters(self) -> None:
        client = _make_client(spatial_resolution=4)
        pos = _cell_center(3, 3, 3, 4)

        client.insert(_state(*pos, ts=100, vector=[1.0, 0.0, 0.0, 0.0], scene_id="kitchen"))
        client.insert(_state(*pos, ts=200, vector=[0.0, 1.0, 0.0, 0.0], scene_id="kitchen"))

        client.insert(
            _state(*pos, ts=100, vector=[1.0, 0.0, 0.0, 0.0], scene_id="office", confidence=0.9)
        )
        client.insert(
            _state(*pos, ts=200, vector=[0.0, 0.0, 1.0, 0.0], scene_id="office", confidence=0.3)
        )

        # Filtering by scene_id="office" + min_confidence=0.8 keeps only t1's office point.
        diff = client.diff(100, 200, threshold=0.1, scene_id="office", min_confidence=0.8)
        assert len(diff) == 1
        assert diff.changes[0].kind == "disappeared"
        assert diff.summary.t1_states == 1
        assert diff.summary.t2_states == 0

        # Filtering by scene_id="kitchen" isolates kitchen.
        kdiff = client.diff(100, 200, threshold=0.1, scene_id="kitchen")
        assert len(kdiff) == 1
        assert kdiff.changes[0].kind == "changed"
        assert kdiff.summary.t1_states == 1
        assert kdiff.summary.t2_states == 1

    def test_include_summaries_with_consolidation_policy(self) -> None:
        epoch_ms = 5000
        policy = ConsolidationPolicy(
            raw_window_epochs=2, summary_epoch_ratio=4, max_states_per_scene=2
        )
        client = _make_client(
            spatial_resolution=4,
            epoch_size_ms=epoch_ms,
            consolidation_policy=policy,
        )
        pos = _cell_center(4, 4, 4, 4)
        vec = [1.0, 0.0, 0.0, 0.0]

        # Insert old state in epoch 0 (will be consolidated into loci_summary).
        with patch("loci.local_client.time.time", return_value=1000 / 1000.0):
            client.insert(_state(*pos, ts=1000, vector=vec, scene_id="a"))

        # Insert recent states to advance clock past raw_window_epochs=2.
        for e in (1, 2, 3, 4):
            ts = e * epoch_ms + 100
            with patch("loci.local_client.time.time", return_value=ts / 1000.0):
                client.insert(_state(*pos, ts=ts, vector=vec, scene_id="a"))

        assert client.store.collection_exists("loci_summary")
        raw_t1 = client.store.scroll("loci_data", {"timestamp_ms": {"lte": 2000}}, limit=10)
        assert raw_t1 == []  # confirmed folded out of raw collection

        t2_ts = 4 * epoch_ms + 100
        with_summaries = client.diff((0, 4000), (t2_ts, t2_ts), include_summaries=True)
        assert len(with_summaries) == 0
        assert with_summaries.summary.unchanged == 1

        without_summaries = client.diff((0, 4000), (t2_ts, t2_ts), include_summaries=False)
        assert len(without_summaries) == 1
        assert without_summaries.changes[0].kind == "appeared"
        assert without_summaries.summary.t1_states == 0


# ---------------------------------------------------------------------------
# 11. Resolution override
# ---------------------------------------------------------------------------


class TestResolutionOverride:
    def test_resolution_changes_cell_grouping_and_keys(self) -> None:
        client = _make_client(spatial_resolution=4)
        # Two points close enough to merge at order 1, distinct at order 6.
        p1 = (0.10, 0.10, 0.10)
        p2 = (0.20, 0.10, 0.10)
        vec = [1.0, 0.0, 0.0, 0.0]
        client.insert(_state(*p1, ts=100, vector=vec))
        client.insert(_state(*p2, ts=200, vector=vec))

        coarse = client.diff(100, 200, resolution=1)
        assert coarse.resolution == 1
        assert len(coarse) == 0
        assert coarse.summary.unchanged == 1

        fine = client.diff(100, 200, resolution=6)
        assert fine.resolution == 6
        assert len(fine) == 2
        expected_keys = {_ref_hilbert_3d(*p1, 6)[0], _ref_hilbert_3d(*p2, 6)[0]}
        assert {c.hilbert_key for c in fine} == expected_keys


# ---------------------------------------------------------------------------
# 12. Determinism, JSON serialization, formatting, defensive metadata copy
# ---------------------------------------------------------------------------


class TestSerializationAndIsolation:
    def test_determinism_json_round_trip_and_git_diff_format(self) -> None:
        client = _make_client(spatial_resolution=4)
        c_gone = _cell_center(1, 1, 1, 4)
        c_new = _cell_center(2, 2, 2, 4)
        c_chg = _cell_center(3, 3, 3, 4)

        client.insert(
            _state(*c_gone, ts=100, vector=[1.0, 0.0, 0.0, 0.0], metadata={"label": "old"})
        )
        client.insert(
            _state(*c_new, ts=200, vector=[0.0, 1.0, 0.0, 0.0], metadata={"label": "new"})
        )
        client.insert(
            _state(*c_chg, ts=100, vector=[1.0, 0.0, 0.0, 0.0], metadata={"label": "box"})
        )
        client.insert(
            _state(*c_chg, ts=200, vector=[0.0, 1.0, 0.0, 0.0], metadata={"label": "box"})
        )

        d1 = client.diff(100, 200, threshold=0.1)
        d2 = client.diff(100, 200, threshold=0.1)
        assert [(c.hilbert_key, c.kind, c.cell) for c in d1] == [
            (c.hilbert_key, c.kind, c.cell) for c in d2
        ]
        # Sorted deterministically by (hilbert_key, kind).
        assert [(c.hilbert_key, c.kind) for c in d1] == sorted((c.hilbert_key, c.kind) for c in d1)

        # JSON round-trip.
        assert isinstance(d1.summary, DiffSummary)
        payload = d1.to_dict()
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        assert decoded["summary"]["changed"] == 1
        assert decoded["summary"]["appeared"] == 1
        assert decoded["summary"]["disappeared"] == 1
        assert len(decoded["changes"]) == 3

        # Git-diff format markers.
        text = d1.format()
        assert text == str(d1)
        assert "diff --loci" in text
        assert "@@" in text
        assert "\n- " in text
        assert "\n+ " in text
        assert "\n~ " in text

    def test_metadata_defensively_isolated_from_store_mutation(self) -> None:
        client = _make_client(spatial_resolution=4)
        pos = _cell_center(4, 4, 4, 4)
        meta = {"nested": {"state": "open"}}
        client.insert(_state(*pos, ts=100, vector=[1.0, 0.0, 0.0, 0.0], metadata=meta))

        diff = client.diff(100, 200)
        assert len(diff) == 1
        before = diff.changes[0].before
        assert before is not None
        assert before.metadata == {"nested": {"state": "open"}}

        # Mutate returned metadata; store must be unaffected.
        before.metadata["nested"]["state"] = "mutated_in_result"
        fresh = client.diff(100, 200)
        assert fresh.changes[0].before is not None
        assert fresh.changes[0].before.metadata == {"nested": {"state": "open"}}

        # Mutate internal store payload; earlier diff result must be unaffected.
        col = client.store._collections["loci_data"]
        col.payloads[0]["metadata"]["nested"]["state"] = "mutated_in_store"
        assert before.metadata == {"nested": {"state": "mutated_in_result"}}


# ---------------------------------------------------------------------------
# 13. Input validation
# ---------------------------------------------------------------------------


class TestInputValidation:
    @pytest.mark.parametrize(
        ("t1", "t2", "kwargs"),
        [
            (-1, 100, {}),
            (100, -1, {}),
            ((-5, 10), 100, {}),
            ((20, 10), 100, {}),
            (100, (50, 10), {}),
            (100, 200, {"threshold": -0.1}),
            (100, 200, {"threshold": math.nan}),
            (100, 200, {"threshold": math.inf}),
            (100, 200, {"radius": -0.1}),
            (100, 200, {"radius": math.nan}),
            (100, 200, {"resolution": 0}),
            (100, 200, {"resolution": -2}),
            (100, 200, {"reduce": "median"}),
            (100, 200, {"distance": "manhattan"}),
        ],
    )
    def test_invalid_inputs_raise_value_error(self, t1, t2, kwargs) -> None:
        client = _make_client()
        with pytest.raises(ValueError):
            client.diff(t1, t2, **kwargs)


# ---------------------------------------------------------------------------
# 14. LociClient cloud guard & real QdrantClient(":memory:") parity
# ---------------------------------------------------------------------------


class TestLociClientDiff:
    def test_cloud_mode_raises_not_implemented(self) -> None:
        # CloudTransport does not hit the network on construction.
        client = LociClient(
            base_url="https://api.example.com",
            api_key="loci_test_key",
            vector_size=VEC_SIZE,
        )
        assert client._cloud is not None
        with pytest.raises(NotImplementedError):
            client.diff(100, 200)

    def test_in_memory_qdrant_parity_with_local_client(self) -> None:
        local = _make_client(spatial_resolution=4, distance="cosine")
        # Construct LociClient without opening a network socket, then attach a
        # real embedded QdrantClient(":memory:") — zero storage/index mocks.
        qclient = LociClient(
            base_url="https://api.example.com",
            api_key="loci_unused",
            vector_size=VEC_SIZE,
            spatial_resolution=4,
            decay_lambda=0.0,
            distance="cosine",
        )
        qclient._cloud = None
        qclient._qdrant = QdrantClient(":memory:")

        p_static = _cell_center(1, 1, 1, 4)
        p_gone = _cell_center(4, 4, 4, 4)
        p_new = _cell_center(9, 9, 9, 4)
        states = [
            _state(*p_static, ts=100, vector=[1.0, 0.0, 0.0, 0.0], metadata={"label": "desk"}),
            _state(*p_gone, ts=100, vector=[0.0, 1.0, 0.0, 0.0], metadata={"label": "mug"}),
            _state(*p_static, ts=200, vector=[1.0, 0.0, 0.0, 0.0], metadata={"label": "desk"}),
            _state(*p_new, ts=200, vector=[0.0, 1.0, 0.0, 0.0], metadata={"label": "mug"}),
        ]
        for s in states:
            local.insert(s)
            qclient.insert(s)

        d_local = local.diff(100, 200, threshold=0.1)
        d_qdrant = qclient.diff(100, 200, threshold=0.1)

        assert [(c.hilbert_key, c.kind, c.cell) for c in d_qdrant] == [
            (c.hilbert_key, c.kind, c.cell) for c in d_local
        ]
        assert d_qdrant.summary.changed == d_local.summary.changed
        assert d_qdrant.summary.appeared == d_local.summary.appeared
        assert d_qdrant.summary.disappeared == d_local.summary.disappeared
        assert d_qdrant.summary.unchanged == d_local.summary.unchanged


# ---------------------------------------------------------------------------
# 15. Room-scale latency benchmark
# ---------------------------------------------------------------------------


class TestLatencyBenchmark:
    def test_room_scale_1000_states_64d_latency(self) -> None:
        dim = 64
        n_per_window = 500
        rng = np.random.default_rng(12345)
        client = _make_client(vector_size=dim, spatial_resolution=4, distance="cosine")

        coords = rng.uniform(0.0, 1.0, size=(n_per_window, 3))
        base_vecs = rng.normal(size=(n_per_window, dim))
        base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True)

        # Flip 10 states meaningfully in t2; rest have tiny noise below threshold.
        t2_vecs = base_vecs + rng.normal(scale=0.005, size=(n_per_window, dim))
        t2_vecs[:10] = rng.normal(size=(10, dim))
        t2_vecs /= np.linalg.norm(t2_vecs, axis=1, keepdims=True)

        t1_states = [
            _state(
                float(coords[i, 0]),
                float(coords[i, 1]),
                float(coords[i, 2]),
                ts=1000,
                vector=base_vecs[i].tolist(),
            )
            for i in range(n_per_window)
        ]
        t2_states = [
            _state(
                float(coords[i, 0]),
                float(coords[i, 1]),
                float(coords[i, 2]),
                ts=2000,
                vector=t2_vecs[i].tolist(),
            )
            for i in range(n_per_window)
        ]
        client.insert_batch(t1_states)
        client.insert_batch(t2_states)

        # Warm up once.
        res = client.diff(1000, 2000, threshold=0.1)
        assert res.summary.t1_states == n_per_window
        assert res.summary.t2_states == n_per_window

        samples_ms: list[float] = []
        for _ in range(30):
            t0 = time.perf_counter()
            client.diff(1000, 2000, threshold=0.1)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(samples_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        t_min = float(arr.min())
        t_max = float(arr.max())
        print(
            f"\n[spatial_diff bench 1000 states x 64d, 30 iters] "
            f"p50={p50:.3f} ms  p95={p95:.3f} ms  min={t_min:.3f} ms  max={t_max:.3f} ms"
        )
        assert p50 < 25.0, f"Expected p50 < 25.0 ms, got {p50:.3f} ms"
