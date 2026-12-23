"""Unit and integration tests for closed-loop spatial memory self-grading."""

from __future__ import annotations

import pytest

from loci import (
    Loci,
    NoveltyVLMGate,
    SelfGradeConfig,
    SpatialMemoryGrader,
)
from loci.local_client import LocalLociClient
from loci.temporal.anchors import AnchorMemory, AnchorPolicy

DIM = 8
T0 = 1_700_000_000_000
DESK = (0.22, 0.30, 0.45)
SHELF = (0.74, 0.62, 0.45)
KITCHEN = "kitchen"


def _basis(index: int, dim: int = DIM) -> list[float]:
    vector = [0.0] * dim
    vector[index] = 1.0
    return vector


def _memory() -> Loci:
    client = LocalLociClient(
        epoch_size_ms=5000,
        spatial_resolution=8,
        vector_size=DIM,
        decay_lambda=0.0,
        distance="cosine",
    )
    return Loci(client=client, vector_size=DIM, radius=0.08)


def _grader(
    *,
    with_gate: bool = True,
    config: SelfGradeConfig | None = None,
    on_novelty=None,
) -> SpatialMemoryGrader:
    memory = _memory()
    gate = None
    if with_gate:
        gate = NoveltyVLMGate(
            client=memory.client,
            on_novelty=on_novelty,
            trigger_threshold=0.25,
            reset_threshold=0.15,
            warmup_frames=0,
            remember_on_wakeup=True,
            vector_size=DIM,
            spatial_radius=0.15,
        )
    return SpatialMemoryGrader(
        memory,
        gate=gate,
        on_novelty=on_novelty,
        config=config,
    )


class TestPublicExports:
    def test_top_level_exports(self) -> None:
        import loci

        assert loci.SpatialMemoryGrader is SpatialMemoryGrader
        assert loci.SelfGradeConfig is SelfGradeConfig
        assert "SpatialMemoryGrader" in loci.__all__
        assert "ExpectationViolation" in loci.__all__


class TestConfigSafetyFloor:
    def test_rejects_zero_novelty_floor(self) -> None:
        with pytest.raises(ValueError, match="min_novelty_floor"):
            SelfGradeConfig(min_novelty_floor=0.0)

    def test_rejects_max_threshold_of_one(self) -> None:
        with pytest.raises(ValueError, match="max_trigger_threshold"):
            SelfGradeConfig(max_trigger_threshold=1.0)

    def test_floor_cannot_exceed_max_threshold(self) -> None:
        with pytest.raises(ValueError, match="max_trigger_threshold"):
            SelfGradeConfig(min_novelty_floor=0.4, max_trigger_threshold=0.2)


class TestWhere:
    def test_loci_where_returns_labeled_hit(self) -> None:
        memory = _memory()
        memory.observe(DESK, t=T0, embedding=_basis(0), metadata={"label": "mug"})
        memory.observe(SHELF, t=T0, embedding=_basis(1), metadata={"label": "box"})
        hits = memory.where("mug")
        assert len(hits) == 1
        assert hits[0].metadata["label"] == "mug"
        assert hits[0].x == pytest.approx(DESK[0])

    def test_grader_where_opens_expectation(self) -> None:
        grader = _grader(with_gate=False)
        grader.memory.observe(
            DESK, t=T0, embedding=_basis(0), metadata={"label": "mug", "state": "upright"}
        )
        expectation = grader.where("mug", t=T0)
        assert expectation.expected_present is True
        assert expectation.expected_xyz == pytest.approx(DESK)
        assert expectation.expected_state == "upright"


class TestQuietPassRatio:
    def test_repeat_unchanged_passes_raise_quiet_ratio_with_gate(self) -> None:
        calls: list[str] = []
        grader = _grader(on_novelty=lambda *args: calls.append("vlm") or "ok")
        first = grader.observe_pass(
            DESK,
            T0,
            _basis(0),
            zone=KITCHEN,
            frame="f0",
            metadata={"label": "mug"},
        )
        assert first.woke_vlm is True
        assert first.quiet is False

        ratios: list[float] = []
        for step in range(1, 6):
            decision = grader.observe_pass(
                DESK,
                T0 + step * 1_000,
                _basis(0),
                zone=KITCHEN,
                frame=f"f{step}",
                metadata={"label": "mug"},
            )
            assert decision.quiet is True
            assert decision.woke_vlm is False
            ratios.append(grader.report().quiet_pass_ratio)

        assert ratios == sorted(ratios)
        assert ratios[-1] > ratios[0]
        report = grader.report()
        assert report.zones[KITCHEN].quiet_passes == 5
        assert report.zones[KITCHEN].wakeups == 1
        assert report.quiet_pass_ratio == pytest.approx(5 / 6)
        assert len(calls) == 1

    def test_repeat_unchanged_passes_raise_quiet_ratio_without_gate(self) -> None:
        grader = _grader(with_gate=False)
        first = grader.observe_pass(DESK, T0, _basis(0), zone=KITCHEN)
        assert first.woke_vlm is True
        quiet = 0
        for step in range(1, 5):
            decision = grader.observe_pass(DESK, T0 + step * 1_000, _basis(0), zone=KITCHEN)
            if decision.quiet:
                quiet += 1
        assert quiet == 4
        assert grader.report().quiet_pass_ratio == pytest.approx(4 / 5)
        assert grader.report().zones[KITCHEN].quiet_pass_ratio == pytest.approx(4 / 5)


class TestExpectationViolation:
    def test_stale_retrieval_is_caught_and_repairs_memory(self) -> None:
        grader = _grader(with_gate=False)
        grader.observe_pass(
            DESK,
            T0,
            _basis(0),
            zone=KITCHEN,
            metadata={"label": "mug", "state": "upright"},
        )
        # Seed a later unchanged pass so the prior looks trustworthy.
        grader.observe_pass(
            DESK,
            T0 + 1_000,
            _basis(0),
            zone=KITCHEN,
            metadata={"label": "mug", "state": "upright"},
        )
        threshold_before = grader.trigger_threshold
        expectation = grader.where("mug", t=T0 + 2_000)
        assert expectation.expected_xyz == pytest.approx(DESK)

        # Agent walks to the remembered desk and finds the mug on the shelf.
        result = grader.verify(
            "mug",
            observed_xyz=SHELF,
            observed_present=True,
            observed_state="upright",
            t=T0 + 3_000,
            embedding=_basis(0),
            zone=KITCHEN,
        )
        assert result.confirmed is False
        assert result.violation is not None
        assert result.violation.reason == "moved"
        assert result.violation.expected_xyz == pytest.approx(DESK)
        assert result.violation.observed_xyz == pytest.approx(SHELF)
        assert result.updated_state_id
        assert result.diff is not None
        assert grader.trigger_threshold < threshold_before
        assert grader.trigger_threshold >= grader.config.min_novelty_floor
        assert grader.report().expectation_violation_rate == pytest.approx(1.0)
        repaired = grader.where("mug", t=T0 + 3_000)
        assert repaired.expected_xyz == pytest.approx(SHELF)

        confirm = grader.verify(
            "mug",
            observed_xyz=SHELF,
            observed_present=True,
            observed_state="upright",
            t=T0 + 4_000,
            embedding=_basis(0),
        )
        assert confirm.confirmed is True
        assert confirm.violation is None

    def test_missing_object_records_stale_retrieval(self) -> None:
        grader = _grader(with_gate=False)
        grader.memory.observe(DESK, t=T0, embedding=_basis(0), metadata={"label": "mug"})
        grader.where("mug", t=T0)
        result = grader.verify(
            "mug",
            observed_present=False,
            t=T0 + 500,
            embedding=_basis(0),
            zone=KITCHEN,
        )
        assert result.violation is not None
        assert result.violation.reason == "missing"
        assert result.violation.expected_present is True
        assert result.violation.observed_present is False
        assert result.updated_state_id


class TestSafetyFloor:
    def test_quiet_passes_cannot_drive_gate_to_zero_or_one(self) -> None:
        config = SelfGradeConfig(
            min_novelty_floor=0.08,
            max_trigger_threshold=0.40,
            base_trigger_threshold=0.25,
            quiet_raise_step=0.05,
            max_quiet_passes=100,
            memory_ttl_ms=10_000_000,
        )
        grader = _grader(config=config)
        grader.observe_pass(DESK, T0, _basis(0), zone=KITCHEN, frame="seed")
        for step in range(1, 21):
            decision = grader.observe_pass(
                DESK,
                T0 + step * 100,
                _basis(0),
                zone=KITCHEN,
                frame=f"q{step}",
            )
            assert decision.trigger_threshold >= config.min_novelty_floor
            assert decision.trigger_threshold <= config.max_trigger_threshold
            assert decision.trigger_threshold < 1.0
            assert decision.trigger_threshold > 0.0
        assert grader.trigger_threshold == pytest.approx(config.max_trigger_threshold)
        if grader.gate is not None:
            assert grader.gate.config.trigger_threshold >= config.min_novelty_floor
            assert grader.gate.config.trigger_threshold <= config.max_trigger_threshold

        # A genuinely novel hazard still wakes the VLM after aggressive quieting.
        hazard = grader.observe_pass(
            DESK,
            T0 + 5_000,
            _basis(3),
            zone=KITCHEN,
            frame="hazard",
        )
        assert hazard.woke_vlm is True
        assert hazard.novelty_score >= config.min_novelty_floor

    def test_ttl_forces_wakeup_even_on_familiar_scene(self) -> None:
        config = SelfGradeConfig(
            memory_ttl_ms=5_000,
            max_quiet_passes=100,
            confidence_half_life_ms=3_600_000.0,
        )
        grader = _grader(with_gate=False, config=config)
        grader.observe_pass(DESK, T0, _basis(0), zone=KITCHEN)
        quiet = grader.observe_pass(DESK, T0 + 1_000, _basis(0), zone=KITCHEN)
        assert quiet.quiet is True
        expired = grader.observe_pass(DESK, T0 + 1_000 + 5_000, _basis(0), zone=KITCHEN)
        assert expired.woke_vlm is True
        assert expired.forced_by_safety is True
        assert expired.reason == "ttl_expired"

    def test_confidence_decay_and_ttl_zero_trust(self) -> None:
        config = SelfGradeConfig(
            confidence_half_life_ms=1_000.0,
            memory_ttl_ms=5_000,
            min_trust=0.15,
            max_quiet_passes=100,
        )
        grader = _grader(with_gate=False, config=config)
        grader.observe_pass(DESK, T0, _basis(0), zone=KITCHEN, metadata={"label": "mug"})
        fresh = grader.decayed_confidence("mug", T0)
        aged = grader.decayed_confidence("mug", T0 + 1_000)
        assert fresh == pytest.approx(1.0)
        assert aged == pytest.approx(0.5, abs=1e-6)
        assert grader.decayed_confidence("mug", T0 + 5_000) == 0.0

        stale = grader.observe_pass(
            DESK, T0 + 5_000, _basis(0), zone=KITCHEN, metadata={"label": "mug"}
        )
        assert stale.forced_by_safety is True
        assert stale.reason in {"ttl_expired", "confidence_floor"}

    def test_safety_probe_after_max_quiet_passes(self) -> None:
        config = SelfGradeConfig(
            max_quiet_passes=3,
            memory_ttl_ms=10_000_000,
            quiet_raise_step=0.0,
        )
        grader = _grader(with_gate=False, config=config)
        grader.observe_pass(DESK, T0, _basis(0), zone=KITCHEN)
        for step in range(1, 4):
            decision = grader.observe_pass(DESK, T0 + step * 100, _basis(0), zone=KITCHEN)
            assert decision.quiet is True
        probe = grader.observe_pass(DESK, T0 + 400, _basis(0), zone=KITCHEN)
        assert probe.forced_by_safety is True
        assert probe.reason == "safety_probe"
        assert probe.woke_vlm is True
        assert grader.report().zones[KITCHEN].safety_wakeups == 1

    def test_violation_cannot_drop_threshold_below_floor(self) -> None:
        config = SelfGradeConfig(
            min_novelty_floor=0.10,
            base_trigger_threshold=0.12,
            max_trigger_threshold=0.40,
            violation_drop_step=0.20,
        )
        grader = _grader(with_gate=False, config=config)
        grader.memory.observe(DESK, t=T0, embedding=_basis(0), metadata={"label": "mug"})
        grader.where("mug", t=T0)
        result = grader.verify(
            "mug",
            observed_xyz=SHELF,
            observed_present=True,
            t=T0 + 10,
            embedding=_basis(0),
        )
        assert result.violation is not None
        assert grader.trigger_threshold == pytest.approx(config.min_novelty_floor)
        assert grader.trigger_threshold > 0.0


class TestAnchorFeedback:
    def test_repair_writes_through_to_anchor_memory(self) -> None:
        anchors = AnchorMemory(AnchorPolicy(min_hits=1, min_persist_ms=0, auto_consolidate=True))
        memory = _memory()
        grader = SpatialMemoryGrader(memory, anchors=anchors)
        grader.observe_pass(DESK, T0, _basis(0), zone=KITCHEN, metadata={"label": "mug"})
        grader.where("mug", t=T0)
        result = grader.verify(
            "mug",
            observed_xyz=SHELF,
            observed_present=True,
            t=T0 + 2_000,
            embedding=_basis(0),
            zone=KITCHEN,
        )
        assert result.updated_state_id
        snapshot = anchors.anchors()
        assert snapshot
        latest = max(snapshot, key=lambda anchor: anchor.last_seen_ms)
        assert latest.x == pytest.approx(SHELF[0], abs=0.05)


class TestReportShape:
    def test_report_to_dict_contains_both_signals(self) -> None:
        grader = _grader(with_gate=False)
        grader.observe_pass(DESK, T0, _basis(0), zone=KITCHEN)
        grader.observe_pass(DESK, T0 + 100, _basis(0), zone=KITCHEN)
        payload = grader.report().to_dict()
        assert "quiet_pass_ratio" in payload
        assert "expectation_violation_rate" in payload
        assert payload["min_novelty_floor"] > 0.0
        assert payload["max_trigger_threshold"] < 1.0
        assert KITCHEN in payload["zones"]
