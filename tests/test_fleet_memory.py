"""Fleet-memory reuse, including the leaking-crate compound-fault guardrail."""

from __future__ import annotations

from typing import Any

import pytest

from loci.fleet_memory import (
    FaultSignature,
    FleetMemory,
    FleetMemoryConfig,
    SpatialDelta,
    signature_from_deltas,
)
from loci.jev_wakeup import MockJevClient, NoveltyJevGate
from loci.local_client import LocalLociClient

VEC_SIZE = 8
BAY10 = (0.20, 0.20, 0.20)
BAY19 = (0.72, 0.68, 0.20)


def _basis(index: int, dim: int = VEC_SIZE) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _crate_slip(*, cell: tuple[int, int, int], xyz: tuple[float, float, float]) -> SpatialDelta:
    return SpatialDelta(
        cell=cell,
        embedding=_basis(1),
        kind="changed",
        xyz=xyz,
        label="crate_slip",
        magnitude=0.91,
    )


def _leak(*, cell: tuple[int, int, int], xyz: tuple[float, float, float]) -> SpatialDelta:
    return SpatialDelta(
        cell=cell,
        embedding=_basis(2),
        kind="appeared",
        xyz=xyz,
        label="spill",
        magnitude=0.74,
    )


def _make_client() -> LocalLociClient:
    return LocalLociClient(
        epoch_size_ms=5000,
        spatial_resolution=4,
        vector_size=VEC_SIZE,
        decay_lambda=0.0,
        distance="cosine",
    )


class TestFleetMemoryLookup:
    def test_clean_repeat_crate_slip_reuses_bay10_act(self) -> None:
        memory = FleetMemory()
        bay10 = signature_from_deltas(
            [_crate_slip(cell=(1, 1, 1), xyz=BAY10)],
            source="bay-10",
        )
        memory.remember(bay10, "act", source="bay-10", t=2_000)

        bay19 = signature_from_deltas(
            [_crate_slip(cell=(5, 5, 1), xyz=BAY19)],
            source="bay-19",
        )
        lookup = memory.lookup(bay19)

        assert lookup.reuse is True
        assert lookup.reason == "reuse"
        assert lookup.route == "act"
        assert lookup.primary_matched is True
        assert lookup.unexplained == ()
        assert lookup.stored is not None
        assert lookup.stored.source == "bay-10"
        assert lookup.latency_ms >= 0.0
        assert memory.stats.hits == 1
        assert memory.stats.compound_bypasses == 0

    def test_leaking_second_crate_is_compound_anomaly(self) -> None:
        memory = FleetMemory()
        memory.remember(
            signature_from_deltas(
                [_crate_slip(cell=(1, 1, 1), xyz=BAY10)],
                source="bay-10",
            ),
            "act",
            source="bay-10",
        )

        leaking = signature_from_deltas(
            [
                _crate_slip(cell=(5, 5, 1), xyz=BAY19),
                _leak(cell=(5, 6, 1), xyz=(0.74, 0.70, 0.18)),
            ],
            source="bay-19",
        )
        lookup = memory.lookup(leaking)

        assert lookup.reuse is False
        assert lookup.reason == "compound_anomaly"
        assert lookup.route is None
        assert lookup.primary_matched is True
        assert len(lookup.unexplained) == 1
        assert lookup.unexplained[0].label == "spill"
        assert memory.stats.hits == 0
        assert memory.stats.compound_bypasses == 1

    def test_global_embedding_match_without_deltas_cannot_reuse(self) -> None:
        memory = FleetMemory()
        crate = _basis(1)
        memory.remember(
            FaultSignature(
                deltas=(_crate_slip(cell=(1, 1, 1), xyz=BAY10),),
                source="bay-10",
                embedding=tuple(crate),
            ),
            "act",
        )
        lookup = memory.lookup(FaultSignature(deltas=(), embedding=tuple(crate)))
        assert lookup.reuse is False
        assert lookup.reason == "missing_spatial_deltas"

    def test_empty_memory_and_unrelated_fault_miss(self) -> None:
        memory = FleetMemory()
        slip = signature_from_deltas([_crate_slip(cell=(1, 1, 1), xyz=BAY10)])
        empty = memory.lookup(slip)
        assert empty.reason == "empty_memory"
        assert empty.reuse is False

        memory.remember(slip, "act", source="bay-10")
        other = signature_from_deltas(
            [
                SpatialDelta(
                    cell=(3, 3, 1),
                    embedding=_basis(4),
                    kind="appeared",
                    label="barricade",
                )
            ]
        )
        miss = memory.lookup(other)
        assert miss.reuse is False
        assert miss.reason == "no_match"

    def test_kind_mismatch_does_not_explain_delta(self) -> None:
        memory = FleetMemory(FleetMemoryConfig(require_kind_match=True))
        memory.remember(
            [_crate_slip(cell=(1, 1, 1), xyz=BAY10)],
            "act",
        )
        appeared = SpatialDelta(
            cell=(5, 5, 1),
            embedding=_basis(1),
            kind="appeared",
            label="crate_slip",
        )
        lookup = memory.lookup([appeared])
        assert lookup.reuse is False
        assert lookup.reason == "no_match"

    def test_compound_fault_reuses_only_after_compound_decision_is_stored(self) -> None:
        memory = FleetMemory()
        memory.remember([_crate_slip(cell=(1, 1, 1), xyz=BAY10)], "act", source="bay-10")
        leaking_deltas = [
            _crate_slip(cell=(5, 5, 1), xyz=BAY19),
            _leak(cell=(5, 6, 1), xyz=(0.74, 0.70, 0.18)),
        ]
        first = memory.lookup(leaking_deltas)
        assert first.reason == "compound_anomaly"

        memory.remember(leaking_deltas, "escalate", source="bay-19")
        second = memory.lookup(leaking_deltas)
        assert second.reuse is True
        assert second.route == "escalate"

    def test_remember_rejects_empty_deltas_and_bad_route(self) -> None:
        memory = FleetMemory()
        with pytest.raises(ValueError, match="spatial deltas"):
            memory.remember([], "act")
        with pytest.raises(ValueError, match="route"):
            memory.remember([_crate_slip(cell=(1, 1, 1), xyz=BAY10)], "quiet")

    def test_invalid_delta_and_config_raise(self) -> None:
        with pytest.raises(ValueError, match="kind"):
            SpatialDelta(cell=(0, 0, 0), embedding=_basis(1), kind="slipped")
        with pytest.raises(ValueError, match="match_threshold"):
            FleetMemoryConfig(match_threshold=0.0)
        with pytest.raises(ValueError, match="embedding"):
            SpatialDelta(cell=(0, 0, 0), embedding=[])


class TestNoveltyJevGateFleetMemory:
    def _gate(self, jev: MockJevClient, memory: FleetMemory) -> NoveltyJevGate:
        return NoveltyJevGate(
            client=_make_client(),
            jev_client=jev,
            fleet_memory=memory,
            trigger_threshold=0.25,
            vector_size=VEC_SIZE,
            warmup_frames=2,
        )

    def _seed(self, gate: NoveltyJevGate, xyz: tuple[float, float, float], t: int) -> None:
        gate.observe("quiet", xyz, t, _basis(0), observation={"label": "crate"})

    def test_clean_bay19_repeat_skips_jev(self) -> None:
        jev = MockJevClient(route="act")
        memory = FleetMemory()
        gate = self._gate(jev, memory)
        self._seed(gate, BAY10, 1_000)
        self._seed(gate, BAY19, 1_000)

        first = gate.observe(
            "slip-10",
            BAY10,
            2_000,
            _basis(1),
            observation={"label": "crate_slip", "source": "bay-10"},
            spatial_deltas=[_crate_slip(cell=(1, 1, 1), xyz=BAY10)],
            source="bay-10",
        )
        assert first.jev_called is True
        assert first.route == "act"
        calls_after_first = len(jev.calls)

        repeat = gate.observe(
            "slip-19",
            BAY19,
            3_000,
            _basis(1),
            observation={"label": "crate_slip", "source": "bay-19"},
            spatial_deltas=[_crate_slip(cell=(5, 5, 1), xyz=BAY19)],
            source="bay-19",
        )
        assert repeat.triggered is True
        assert repeat.jev_called is False
        assert repeat.route == "act"
        assert repeat.reason == "fleet_memory"
        assert repeat.fleet_memory_hit is True
        assert len(jev.calls) == calls_after_first
        assert gate.stats.fleet_hits == 1
        assert gate.stats.jev_calls == 1
        assert gate.stats.quiet_passes == 2

    def test_leaking_crate_wakes_jev_and_can_escalate(self) -> None:
        answers = {
            "route": {
                "type": "choice",
                "choice": "escalate",
                "probabilities": {"act": 0.18, "ignore": 0.12, "escalate": 0.70},
                "confidence": 0.77,
            },
            "actionable": {"type": "noul", "noul": 0.81},
            "severity": {
                "type": "score",
                "score": 2.8,
                "legend": {"0": "negligible", "1": "minor", "2": "moderate", "3": "severe"},
                "probabilities": {"0": 0.05, "1": 0.10, "2": 0.25, "3": 0.60},
                "confidence": 0.74,
            },
        }
        jev = MockJevClient(route="act")
        memory = FleetMemory()
        gate = self._gate(jev, memory)
        self._seed(gate, BAY10, 1_000)
        self._seed(gate, BAY19, 1_000)

        first = gate.observe(
            "slip-10",
            BAY10,
            2_000,
            _basis(1),
            observation={"label": "crate_slip"},
            spatial_deltas=[_crate_slip(cell=(1, 1, 1), xyz=BAY10)],
            source="bay-10",
        )
        assert first.route == "act"
        assert first.jev_called is True

        jev._fixed = answers
        leaking = gate.observe(
            "slip-and-leak-19",
            BAY19,
            3_000,
            _basis(1),
            observation={"label": "crate_slip_and_spill"},
            spatial_deltas=[
                _crate_slip(cell=(5, 5, 1), xyz=BAY19),
                _leak(cell=(5, 6, 1), xyz=(0.74, 0.70, 0.18)),
            ],
            source="bay-19",
        )
        assert leaking.triggered is True
        assert leaking.jev_called is True
        assert leaking.fleet_memory_hit is False
        assert leaking.fleet_memory_reason == "compound_anomaly"
        assert leaking.route == "escalate"
        assert gate.stats.fleet_bypasses == 1
        assert gate.stats.fleet_hits == 0
        assert gate.stats.jev_calls == 2
        assert leaking.fleet_lookup is not None
        unexplained = leaking.fleet_lookup["unexplained"]
        assert unexplained and unexplained[0]["label"] == "spill"

    def test_missing_spatial_deltas_does_not_reuse_stored_act(self) -> None:
        jev = MockJevClient(route="act")
        memory = FleetMemory()
        gate = self._gate(jev, memory)
        self._seed(gate, BAY10, 1_000)
        self._seed(gate, BAY19, 1_000)
        gate.observe(
            "slip-10",
            BAY10,
            2_000,
            _basis(1),
            spatial_deltas=[_crate_slip(cell=(1, 1, 1), xyz=BAY10)],
            source="bay-10",
        )
        repeat = gate.observe(
            "slip-19",
            BAY19,
            3_000,
            _basis(1),
            observation={"label": "crate_slip"},
        )
        assert repeat.jev_called is True
        assert repeat.fleet_memory_hit is False
        assert repeat.fleet_memory_reason == "missing_spatial_deltas"

    def test_gate_without_fleet_memory_keeps_calling_jev(self) -> None:
        jev = MockJevClient(route="act")
        gate = NoveltyJevGate(
            client=_make_client(),
            jev_client=jev,
            trigger_threshold=0.25,
            vector_size=VEC_SIZE,
            warmup_frames=2,
        )
        gate.observe("quiet", BAY10, 1_000, _basis(0))
        gate.observe("quiet", BAY19, 1_000, _basis(0))
        first = gate.observe("slip-10", BAY10, 2_000, _basis(1))
        second = gate.observe("slip-19", BAY19, 3_000, _basis(1))
        assert first.jev_called is True
        assert second.jev_called is True
        assert gate.stats.fleet_hits == 0


def test_package_exports_fleet_memory() -> None:
    import loci

    assert loci.FleetMemory is FleetMemory
    assert loci.SpatialDelta is SpatialDelta
    exported: dict[str, Any] = {
        name: getattr(loci, name) for name in ("FleetMemory", "FleetLookup")
    }
    assert exported["FleetMemory"] is FleetMemory
