"""Closed-loop spatial memory self-grading.

A robot that already holds a LOCI prior can grade that prior on later
passes through the same space without offline labels:

1. **Quiet-pass / wake-up ratio (efficiency).** Repeat visits to an
   unchanged zone should keep :class:`~loci.vlm_wakeup.NoveltyVLMGate`
   quiet. The grader records quiet passes versus VLM wake-ups globally
   and per zone.
2. **Expectation-violation / stale-retrieval rate (accuracy).** When the
   agent queries memory (``where("mug")``), acts on the returned locus,
   and finds the object missing or moved, that mismatch is recorded as
   an automatic negative signal.
3. **Forced-probe silent-miss rate (coverage).** Safety probes
   (``safety_probe``, ``ttl_expired``, ``confidence_floor``,
   ``novelty_floor``) inspect a scene the gate kept quiet. Each probe is
   scored against the stored prior so a silent move or change is caught
   even when nobody called ``where()``.

Expectation violations and forced-probe misses feed back into
novelty-gate calibration and confidence decay, and they trigger a
targeted memory write plus
:meth:`~loci.local_client.LocalLociClient.diff` so the stale prior is
repaired. Calibration is tracked per zone so a busy kitchen counter can
lower its trigger without changing a quiet bookshelf. A safety floor
keeps confidence TTL / decay active and clamps each zone's novelty gate
so repeated quiet passes can never drive the trigger threshold to 1.0
or permanently suppress novel hazards.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from loci.retrieval.similarity import clamped_cosine
from loci.schema import WorldState
from loci.sdk import Loci
from loci.temporal.decay import decay_score, lambda_from_half_life
from loci.temporal.diff import SpatialDiffResult

XYZ = Sequence[float]
Embedding = Sequence[float]

DEFAULT_MIN_NOVELTY_FLOOR = 0.08
DEFAULT_MAX_TRIGGER_THRESHOLD = 0.45
DEFAULT_BASE_TRIGGER_THRESHOLD = 0.25
DEFAULT_CONFIDENCE_HALF_LIFE_MS = 3_600_000.0
DEFAULT_MEMORY_TTL_MS = 86_400_000
DEFAULT_MIN_TRUST = 0.15
DEFAULT_MAX_QUIET_PASSES = 24
DEFAULT_LOCATION_TOLERANCE = 0.08
DEFAULT_QUIET_RAISE_STEP = 0.005
DEFAULT_VIOLATION_DROP_STEP = 0.05
DEFAULT_CONFIRM_BOOST = 0.15
DEFAULT_VIOLATION_PENALTY = 0.45

_FORCED_PROBE_REASONS = frozenset(
    {"safety_probe", "ttl_expired", "confidence_floor", "novelty_floor"}
)


def _as_xyz(xyz: XYZ) -> tuple[float, float, float]:
    if len(xyz) != 3:
        raise ValueError(f"xyz must have length 3, got {len(xyz)}")
    coords = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    if not all(math.isfinite(v) for v in coords):
        raise ValueError(f"xyz must contain finite floats, got {coords}")
    return coords


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class SelfGradeConfig:
    """Safety-floor and calibration knobs for :class:`SpatialMemoryGrader`.

    Attributes:
        min_novelty_floor: Lowest novelty that remains wake-capable. The
            calibrated ``trigger_threshold`` is never raised above
            ``max_trigger_threshold``, and any observation whose novelty is
            at least this floor stays eligible to wake the VLM.
        max_trigger_threshold: Upper clamp on the novelty gate. Quiet-pass
            calibration cannot drive the threshold to ``1.0``.
        base_trigger_threshold: Starting gate threshold before calibration.
        confidence_half_life_ms: Half-life for zone / label confidence decay.
        memory_ttl_ms: Age after which a prior cannot keep a zone quiet.
        min_trust: Decayed confidence below which a zone is treated as stale.
        max_quiet_passes: Quiet passes in a zone before a safety probe wake-up.
        location_tolerance: Distance above which a recalled locus is a miss.
        quiet_raise_step: Amount quiet passes raise the trigger threshold.
        violation_drop_step: Amount a violation lowers the trigger threshold.
        confirm_boost: Confidence restored when a retrieval is confirmed.
        violation_penalty: Confidence removed on an expectation violation.
        auto_update_memory: Insert the observed reality after a violation.
        auto_diff: Run a targeted ``diff()`` around the expected locus.
        diff_threshold: Embedding drift threshold forwarded to ``diff()``.
    """

    min_novelty_floor: float = DEFAULT_MIN_NOVELTY_FLOOR
    max_trigger_threshold: float = DEFAULT_MAX_TRIGGER_THRESHOLD
    base_trigger_threshold: float = DEFAULT_BASE_TRIGGER_THRESHOLD
    confidence_half_life_ms: float = DEFAULT_CONFIDENCE_HALF_LIFE_MS
    memory_ttl_ms: int = DEFAULT_MEMORY_TTL_MS
    min_trust: float = DEFAULT_MIN_TRUST
    max_quiet_passes: int = DEFAULT_MAX_QUIET_PASSES
    location_tolerance: float = DEFAULT_LOCATION_TOLERANCE
    quiet_raise_step: float = DEFAULT_QUIET_RAISE_STEP
    violation_drop_step: float = DEFAULT_VIOLATION_DROP_STEP
    confirm_boost: float = DEFAULT_CONFIRM_BOOST
    violation_penalty: float = DEFAULT_VIOLATION_PENALTY
    auto_update_memory: bool = True
    auto_diff: bool = True
    diff_threshold: float = 0.1

    def __post_init__(self) -> None:
        if not (0.0 < self.min_novelty_floor <= 1.0):
            raise ValueError(f"min_novelty_floor must be in (0, 1], got {self.min_novelty_floor}")
        if not (self.min_novelty_floor <= self.max_trigger_threshold < 1.0):
            raise ValueError(
                "max_trigger_threshold must be in "
                f"[min_novelty_floor, 1), got {self.max_trigger_threshold}"
            )
        if not (
            self.min_novelty_floor <= self.base_trigger_threshold <= self.max_trigger_threshold
        ):
            raise ValueError(
                "base_trigger_threshold must lie between min_novelty_floor and "
                f"max_trigger_threshold, got {self.base_trigger_threshold}"
            )
        if self.confidence_half_life_ms <= 0:
            raise ValueError(
                f"confidence_half_life_ms must be positive, got {self.confidence_half_life_ms}"
            )
        if self.memory_ttl_ms < 1:
            raise ValueError(f"memory_ttl_ms must be >= 1, got {self.memory_ttl_ms}")
        if not (0.0 <= self.min_trust < 1.0):
            raise ValueError(f"min_trust must be in [0, 1), got {self.min_trust}")
        if self.max_quiet_passes < 1:
            raise ValueError(f"max_quiet_passes must be >= 1, got {self.max_quiet_passes}")
        if self.location_tolerance <= 0:
            raise ValueError(f"location_tolerance must be positive, got {self.location_tolerance}")
        for name in (
            "quiet_raise_step",
            "violation_drop_step",
            "confirm_boost",
            "violation_penalty",
        ):
            value = getattr(self, name)
            if not (0.0 <= float(value) <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if not (0.0 <= self.diff_threshold <= 1.0):
            raise ValueError(f"diff_threshold must be in [0, 1], got {self.diff_threshold}")

    @property
    def decay_lambda(self) -> float:
        """Per-millisecond decay rate derived from :attr:`confidence_half_life_ms`."""
        return lambda_from_half_life(self.confidence_half_life_ms)


@dataclass
class ZonePassStats:
    """Quiet-pass versus VLM wake-up counters for one zone or the global view."""

    zone: str
    passes: int = 0
    quiet_passes: int = 0
    wakeups: int = 0
    warmup_passes: int = 0
    safety_wakeups: int = 0
    last_pass_ms: int | None = None
    last_wakeup_ms: int | None = None
    consecutive_quiet: int = 0
    confidence: float = 1.0
    confidence_ms: int | None = None
    forced_probes: int = 0
    probe_misses: int = 0
    probe_cleans: int = 0
    trigger_threshold: float = DEFAULT_BASE_TRIGGER_THRESHOLD

    @property
    def quiet_pass_ratio(self) -> float:
        """Fraction of graded (non-warmup) passes that stayed quiet."""
        graded = self.quiet_passes + self.wakeups
        if graded == 0:
            return 0.0
        return self.quiet_passes / graded

    @property
    def wakeup_ratio(self) -> float:
        """Fraction of graded passes that woke the VLM."""
        graded = self.quiet_passes + self.wakeups
        if graded == 0:
            return 0.0
        return self.wakeups / graded

    @property
    def probe_miss_rate(self) -> float:
        """Silent misses caught divided by forced probes run."""
        if self.forced_probes == 0:
            return 0.0
        return self.probe_misses / self.forced_probes

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this zone."""
        return {
            "zone": self.zone,
            "passes": self.passes,
            "quiet_passes": self.quiet_passes,
            "wakeups": self.wakeups,
            "warmup_passes": self.warmup_passes,
            "safety_wakeups": self.safety_wakeups,
            "forced_probes": self.forced_probes,
            "probe_misses": self.probe_misses,
            "probe_cleans": self.probe_cleans,
            "probe_miss_rate": self.probe_miss_rate,
            "quiet_pass_ratio": self.quiet_pass_ratio,
            "wakeup_ratio": self.wakeup_ratio,
            "consecutive_quiet": self.consecutive_quiet,
            "confidence": self.confidence,
            "last_pass_ms": self.last_pass_ms,
            "last_wakeup_ms": self.last_wakeup_ms,
            "trigger_threshold": self.trigger_threshold,
        }


@dataclass(frozen=True)
class Expectation:
    """A memory retrieval the agent is about to act on."""

    query: str
    expected_xyz: tuple[float, float, float] | None
    expected_state: str | None
    expected_present: bool
    timestamp_ms: int
    state_id: str | None
    confidence: float
    hit: WorldState | None


@dataclass(frozen=True)
class ExpectationViolation:
    """Automatic negative signal: memory disagreed with observed reality."""

    query: str
    expected_xyz: tuple[float, float, float] | None
    observed_xyz: tuple[float, float, float] | None
    expected_state: str | None
    observed_state: str | None
    expected_present: bool
    observed_present: bool
    distance: float | None
    timestamp_ms: int
    reason: str
    zone: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record of this violation."""
        return {
            "query": self.query,
            "expected_xyz": None if self.expected_xyz is None else list(self.expected_xyz),
            "observed_xyz": None if self.observed_xyz is None else list(self.observed_xyz),
            "expected_state": self.expected_state,
            "observed_state": self.observed_state,
            "expected_present": self.expected_present,
            "observed_present": self.observed_present,
            "distance": self.distance,
            "timestamp_ms": self.timestamp_ms,
            "reason": self.reason,
            "zone": self.zone,
        }


@dataclass(frozen=True)
class ProbeMiss:
    """A forced probe found a silent change the quiet gate had missed."""

    query: str | None
    expected_xyz: tuple[float, float, float] | None
    observed_xyz: tuple[float, float, float] | None
    expected_state: str | None
    observed_state: str | None
    expected_present: bool
    observed_present: bool
    distance: float | None
    timestamp_ms: int
    reason: str
    probe_reason: str
    zone: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record of this probe miss."""
        return {
            "query": self.query,
            "expected_xyz": None if self.expected_xyz is None else list(self.expected_xyz),
            "observed_xyz": None if self.observed_xyz is None else list(self.observed_xyz),
            "expected_state": self.expected_state,
            "observed_state": self.observed_state,
            "expected_present": self.expected_present,
            "observed_present": self.observed_present,
            "distance": self.distance,
            "timestamp_ms": self.timestamp_ms,
            "reason": self.reason,
            "probe_reason": self.probe_reason,
            "zone": self.zone,
        }


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of scoring one forced safety probe against the stored prior."""

    clean: bool
    miss: ProbeMiss | None
    updated_state_id: str | None
    diff: SpatialDiffResult | None
    trigger_threshold: float
    confidence: float
    probe_reason: str
    zone: str
    query: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this probe score."""
        return {
            "clean": self.clean,
            "miss": None if self.miss is None else self.miss.to_dict(),
            "updated_state_id": self.updated_state_id,
            "diff": None if self.diff is None else self.diff.to_dict(),
            "trigger_threshold": self.trigger_threshold,
            "confidence": self.confidence,
            "probe_reason": self.probe_reason,
            "zone": self.zone,
            "query": self.query,
        }


@dataclass(frozen=True)
class PassDecision:
    """Result of one graded observation pass through a zone."""

    quiet: bool
    woke_vlm: bool
    reason: str
    novelty_score: float
    zone: str
    timestamp_ms: int
    xyz: tuple[float, float, float]
    forced_by_safety: bool
    trigger_threshold: float
    gate_decision: Any = None
    callback_result: Any = None
    probe: ProbeResult | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this pass."""
        return {
            "quiet": self.quiet,
            "woke_vlm": self.woke_vlm,
            "reason": self.reason,
            "novelty_score": self.novelty_score,
            "zone": self.zone,
            "timestamp_ms": self.timestamp_ms,
            "xyz": list(self.xyz),
            "forced_by_safety": self.forced_by_safety,
            "trigger_threshold": self.trigger_threshold,
            "callback_result": self.callback_result,
            "probe": None if self.probe is None else self.probe.to_dict(),
        }


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of checking a retrieval against observed reality."""

    confirmed: bool
    violation: ExpectationViolation | None
    updated_state_id: str | None
    diff: SpatialDiffResult | None
    trigger_threshold: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this verification."""
        return {
            "confirmed": self.confirmed,
            "violation": None if self.violation is None else self.violation.to_dict(),
            "updated_state_id": self.updated_state_id,
            "diff": None if self.diff is None else self.diff.to_dict(),
            "trigger_threshold": self.trigger_threshold,
            "confidence": self.confidence,
        }


@dataclass
class SelfGradeReport:
    """Snapshot of closed-loop self-grading telemetry."""

    global_stats: ZonePassStats
    zones: dict[str, ZonePassStats]
    violations: tuple[ExpectationViolation, ...]
    confirmations: int
    retrievals: int
    trigger_threshold: float
    min_novelty_floor: float
    max_trigger_threshold: float
    memory_ttl_ms: int
    probe_misses: tuple[ProbeMiss, ...] = ()
    zone_thresholds: dict[str, float] = field(default_factory=dict)

    @property
    def quiet_pass_ratio(self) -> float:
        """Global quiet-pass ratio across graded passes."""
        return self.global_stats.quiet_pass_ratio

    @property
    def expectation_violation_rate(self) -> float:
        """Violations divided by retrievals; ``0.0`` when nothing was queried."""
        if self.retrievals == 0:
            return 0.0
        return len(self.violations) / self.retrievals

    @property
    def forced_probes(self) -> int:
        """Forced safety probes scored globally."""
        return self.global_stats.forced_probes

    @property
    def probe_miss_rate(self) -> float:
        """Silent misses caught divided by forced probes run."""
        return self.global_stats.probe_miss_rate

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry snapshot."""
        return {
            "quiet_pass_ratio": self.quiet_pass_ratio,
            "wakeup_ratio": self.global_stats.wakeup_ratio,
            "expectation_violation_rate": self.expectation_violation_rate,
            "forced_probes": self.forced_probes,
            "probe_misses": [item.to_dict() for item in self.probe_misses],
            "probe_miss_rate": self.probe_miss_rate,
            "retrievals": self.retrievals,
            "confirmations": self.confirmations,
            "violations": [item.to_dict() for item in self.violations],
            "trigger_threshold": self.trigger_threshold,
            "min_novelty_floor": self.min_novelty_floor,
            "max_trigger_threshold": self.max_trigger_threshold,
            "memory_ttl_ms": self.memory_ttl_ms,
            "zone_thresholds": dict(self.zone_thresholds),
            "global": self.global_stats.to_dict(),
            "zones": {name: stats.to_dict() for name, stats in self.zones.items()},
        }


@dataclass
class _TrustRecord:
    confidence: float = 1.0
    confidence_ms: int | None = None
    last_seen_ms: int | None = None
    xyz: tuple[float, float, float] | None = None
    state: str | None = None
    hit: WorldState | None = None


@dataclass
class _PendingProbe:
    """Snapshot of a forced probe waiting to be scored or re-scored."""

    zone: str
    timestamp_ms: int
    probe_reason: str
    xyz: tuple[float, float, float]
    embedding: tuple[float, ...]
    query: str | None
    prior: WorldState | None
    metadata: dict[str, Any]
    scene_id: str | None
    result: ProbeResult | None = None


class SpatialMemoryGrader:
    """Closed-loop self-grader over a :class:`~loci.sdk.Loci` spatial memory.

    Args:
        memory: Existing SDK memory. A new in-process :class:`Loci` is
            created when omitted.
        gate: Optional :class:`~loci.vlm_wakeup.NoveltyVLMGate`. When
            omitted, novelty is scored with :meth:`Loci.novelty`.
        on_novelty: Callback used for safety-forced wake-ups when *gate*
            is omitted, or when the gate suppressed a frame the safety
            floor still requires inspecting. Signature matches the gate:
            ``on_novelty(frame, xyz, t, novelty, roi)``.
        config: Optional :class:`SelfGradeConfig`.
        anchors: Optional :class:`~loci.temporal.anchors.AnchorMemory`.
            When set, confirmed and repaired observations are also written
            into the online anchor tier so Ebbinghaus decay stays in the
            loop.
    """

    def __init__(
        self,
        memory: Loci | None = None,
        *,
        gate: Any = None,
        on_novelty: Callable[..., Any] | None = None,
        config: SelfGradeConfig | None = None,
        anchors: Any = None,
        vector_size: int | None = None,
    ) -> None:
        self.config = config if config is not None else SelfGradeConfig()
        self.memory = memory if memory is not None else Loci(vector_size=vector_size)
        self._gate = gate
        self._on_novelty = on_novelty
        self._anchors = anchors
        self._trigger_threshold = self.config.base_trigger_threshold
        self._zone_thresholds: dict[str, float] = {}
        self._global = ZonePassStats(zone="*", trigger_threshold=self.config.base_trigger_threshold)
        self._zones: dict[str, ZonePassStats] = {}
        self._trust: dict[str, _TrustRecord] = {}
        self._pending: dict[str, Expectation] = {}
        self._violations: list[ExpectationViolation] = []
        self._confirmations = 0
        self._retrievals = 0
        self._label_index: dict[str, WorldState] = {}
        self._zone_latest: dict[str, WorldState] = {}
        self._probe_misses: list[ProbeMiss] = []
        self._last_forced_probe: _PendingProbe | None = None
        if self._gate is not None:
            self._apply_gate_threshold(self._trigger_threshold)

    @property
    def gate(self) -> Any:
        """Attached novelty gate, if any."""
        return self._gate

    @property
    def trigger_threshold(self) -> float:
        """Currently calibrated global novelty-gate trigger threshold.

        Callers that never name a zone still read this value. Per-zone
        calibration is available from :meth:`zone_trigger_threshold`.
        """
        return self._trigger_threshold

    def zone_trigger_threshold(self, zone: str | None = None) -> float:
        """Return the calibrated trigger threshold for *zone*.

        Unseen zones fall back to :attr:`SelfGradeConfig.base_trigger_threshold`.
        Passing ``None`` returns the global :attr:`trigger_threshold`.
        """
        if zone is None:
            return self._trigger_threshold
        stored = self._zone_thresholds.get(zone)
        if stored is None:
            return float(self.config.base_trigger_threshold)
        return float(stored)

    @property
    def violations(self) -> tuple[ExpectationViolation, ...]:
        """Recorded expectation-violation events, oldest first."""
        return tuple(self._violations)

    def zone_stats(self, zone: str) -> ZonePassStats:
        """Return live counters for *zone*, creating them on first use."""
        stats = self._zones.get(zone)
        if stats is None:
            stats = ZonePassStats(zone=zone, trigger_threshold=self.zone_trigger_threshold(zone))
            self._zones[zone] = stats
        return stats

    def report(self) -> SelfGradeReport:
        """Return a snapshot of quiet-pass, wake-up, and violation telemetry."""
        self._global.trigger_threshold = self._trigger_threshold
        zone_thresholds = {name: self.zone_trigger_threshold(name) for name in self._zones}
        for name, stats in self._zones.items():
            stats.trigger_threshold = zone_thresholds[name]
        return SelfGradeReport(
            global_stats=self._global,
            zones=dict(self._zones),
            violations=tuple(self._violations),
            confirmations=self._confirmations,
            retrievals=self._retrievals,
            trigger_threshold=self._trigger_threshold,
            min_novelty_floor=self.config.min_novelty_floor,
            max_trigger_threshold=self.config.max_trigger_threshold,
            memory_ttl_ms=self.config.memory_ttl_ms,
            probe_misses=tuple(self._probe_misses),
            zone_thresholds=zone_thresholds,
        )

    def decayed_confidence(self, key: str, now_ms: int) -> float:
        """Return TTL- and half-life-decayed confidence for a zone or label."""
        record = self._trust.get(key)
        if record is None:
            zone = self._zones.get(key)
            if zone is None:
                return 1.0
            return self._decay_value(zone.confidence, zone.confidence_ms, now_ms)
        if (
            record.last_seen_ms is not None
            and now_ms - record.last_seen_ms >= self.config.memory_ttl_ms
        ):
            return 0.0
        return self._decay_value(record.confidence, record.confidence_ms, now_ms)

    def observe_pass(
        self,
        xyz: XYZ,
        t: int,
        embedding: Embedding,
        *,
        zone: str | None = None,
        frame: Any = None,
        metadata: dict[str, Any] | None = None,
        scene_id: str | None = None,
        remember: bool = True,
        observed_xyz: XYZ | None = None,
        observed_present: bool = True,
        observed_state: str | None = None,
    ) -> PassDecision:
        """Grade one observation pass and optionally write it into memory.

        The first visit to an empty memory typically wakes the VLM (or
        seeds warmup). Later visits to an unchanged zone should stay
        quiet, which raises :attr:`SelfGradeReport.quiet_pass_ratio`.
        Safety-floor rules can still force a wake-up when the prior is
        past TTL, confidence has decayed below trust, or the zone has
        gone too many quiet passes without a probe.

        Forced probes are scored against the stored prior. Pass
        *observed_xyz* / *observed_present* / *observed_state* when the
        probe inspection found a different locus than this pass pose, or
        call :meth:`score_probe` after the VLM reports what it saw.
        """
        if not isinstance(t, int) or isinstance(t, bool) or t < 0:
            raise ValueError(f"t must be a non-negative int, got {t!r}")
        pose = _as_xyz(xyz)
        zone_id = zone if zone is not None else (scene_id or self.memory.scene_id)
        payload = dict(metadata) if metadata is not None else {}
        payload.setdefault("zone", zone_id)
        label = payload.get("label")
        query = label if isinstance(label, str) and label else None
        prior = self._snapshot_prior(zone_id, query, scene_id=scene_id)

        self._ensure_zone_threshold(zone_id)
        effective_threshold = self._effective_threshold(zone_id, t)
        self._apply_gate_threshold(effective_threshold)
        novelty_score, gate_decision, gate_triggered, gate_reason = self._score_pass(
            frame=frame,
            xyz=pose,
            t=t,
            embedding=embedding,
            metadata=payload,
            threshold=effective_threshold,
        )

        stats = self.zone_stats(zone_id)
        warmup = gate_reason == "warmup"
        safety_reason = None if warmup else self._safety_reason(zone_id, t, novelty_score)
        forced = False
        callback_result = None
        if gate_decision is not None:
            callback_result = getattr(gate_decision, "callback_result", None)

        if warmup:
            reason = "warmup"
            woke = False
            quiet = False
        elif gate_triggered:
            reason = "wakeup"
            woke = True
            quiet = False
        elif safety_reason is not None:
            forced = True
            reason = safety_reason
            woke = True
            quiet = False
            callback_result = self._invoke_safety_callback(
                frame, pose, t, novelty_score, gate_decision
            )
        else:
            reason = "quiet"
            woke = False
            quiet = True

        if remember:
            # Quiet familiar frames still refresh the SDK index so where()
            # stays aligned with the latest pass.
            state_id = self.memory.observe(
                pose,
                t=t,
                embedding=embedding,
                metadata=payload,
                scene_id=scene_id,
                confidence=max(self.config.min_trust, self.decayed_confidence(zone_id, t)),
            )
            stored = WorldState(
                x=pose[0],
                y=pose[1],
                z=pose[2],
                timestamp_ms=t,
                vector=[float(v) for v in embedding],
                scene_id=self.memory.scene_id if scene_id is None else scene_id,
                confidence=max(self.config.min_trust, self.decayed_confidence(zone_id, t)),
                metadata=payload,
                id=state_id,
            )
            if isinstance(label, str) and label:
                self._label_index[label] = stored
                self._touch_trust(label, t, pose, payload.get("state"), stored)
            self._zone_latest[zone_id] = stored
            self._observe_anchors(stored)

        self._record_pass(stats, t, quiet=quiet, woke=woke, warmup=warmup, forced=forced)
        self._record_pass(self._global, t, quiet=quiet, woke=woke, warmup=warmup, forced=forced)

        probe_result = None
        if forced:
            inspection = self._inspection_from_callback(callback_result)
            probe_xyz = observed_xyz
            probe_present = observed_present
            probe_state = observed_state
            probe_query = query
            if inspection is not None:
                if probe_xyz is None:
                    probe_xyz = inspection.get("xyz")
                if "present" in inspection:
                    probe_present = bool(inspection["present"])
                if probe_state is None and inspection.get("state") is not None:
                    probe_state = str(inspection["state"])
                if probe_query is None and inspection.get("query"):
                    probe_query = str(inspection["query"])
            self._last_forced_probe = _PendingProbe(
                zone=zone_id,
                timestamp_ms=t,
                probe_reason=reason,
                xyz=pose,
                embedding=tuple(float(v) for v in embedding),
                query=probe_query,
                prior=prior,
                metadata=payload,
                scene_id=scene_id,
            )
            pass_state = payload.get("state")
            probe_result = self.score_probe(
                probe_query,
                observed_xyz=pose if probe_xyz is None else probe_xyz,
                observed_present=probe_present,
                observed_state=(
                    probe_state
                    if probe_state is not None
                    else (None if pass_state is None else str(pass_state))
                ),
                t=t,
                embedding=embedding,
                zone=zone_id,
                metadata=payload,
            )
        elif quiet:
            self._calibrate_after_quiet(zone_id)
        elif woke and not forced:
            # A genuine novelty wake-up means the prior missed a change;
            # keep the gate at least as sensitive as the safety floor.
            self._set_threshold(
                max(self.config.min_novelty_floor, self.zone_trigger_threshold(zone_id)),
                zone=zone_id,
            )

        return PassDecision(
            quiet=quiet,
            woke_vlm=woke,
            reason=reason,
            novelty_score=novelty_score,
            zone=zone_id,
            timestamp_ms=t,
            xyz=pose,
            forced_by_safety=forced,
            trigger_threshold=self.zone_trigger_threshold(zone_id),
            gate_decision=gate_decision,
            callback_result=callback_result,
            probe=probe_result,
        )

    def where(
        self,
        label: str,
        *,
        t: int | None = None,
        scene_id: str | None = None,
    ) -> Expectation:
        """Recall *label* from memory and open an expectation for later verify.

        This is the closed-loop analogue of ``where("mug")``: the returned
        locus is what the agent will act on. Call :meth:`verify` after the
        action to confirm the hit or record a stale-retrieval miss.
        """
        if not label:
            raise ValueError("label must be a non-empty string")
        now_ms = 0 if t is None else t
        if t is not None and (not isinstance(t, int) or isinstance(t, bool) or t < 0):
            raise ValueError(f"t must be a non-negative int, got {t!r}")

        hit = self._lookup_label(label, scene_id=scene_id)
        self._retrievals += 1
        if hit is None:
            expectation = Expectation(
                query=label,
                expected_xyz=None,
                expected_state=None,
                expected_present=False,
                timestamp_ms=now_ms,
                state_id=None,
                confidence=0.0,
                hit=None,
            )
        else:
            expected_state = hit.metadata.get("state")
            expectation = Expectation(
                query=label,
                expected_xyz=(float(hit.x), float(hit.y), float(hit.z)),
                expected_state=None if expected_state is None else str(expected_state),
                expected_present=True,
                timestamp_ms=hit.timestamp_ms,
                state_id=hit.id or None,
                confidence=self.decayed_confidence(
                    label, now_ms if t is not None else hit.timestamp_ms
                ),
                hit=hit,
            )
            self._touch_trust(
                label,
                hit.timestamp_ms,
                expectation.expected_xyz,
                expectation.expected_state,
                hit,
            )
        self._pending[label] = expectation
        return expectation

    def verify(
        self,
        query: str,
        *,
        observed_xyz: XYZ | None = None,
        observed_present: bool = True,
        observed_state: str | None = None,
        t: int,
        embedding: Embedding | None = None,
        zone: str | None = None,
        expected: Expectation | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> VerificationResult:
        """Compare a retrieval against reality and close the feedback loop.

        A location, presence, or state mismatch is recorded as an
        :class:`ExpectationViolation`. The grader then lowers the novelty
        gate toward the safety floor, penalises confidence, writes the
        observed reality back into memory, and runs a targeted ``diff()``.
        """
        if not isinstance(t, int) or isinstance(t, bool) or t < 0:
            raise ValueError(f"t must be a non-negative int, got {t!r}")
        expectation = expected if expected is not None else self._pending.get(query)
        if expectation is None:
            expectation = self.where(query, t=t)

        observed_pose = None if observed_xyz is None else _as_xyz(observed_xyz)
        distance = None
        if expectation.expected_xyz is not None and observed_pose is not None:
            distance = _distance(expectation.expected_xyz, observed_pose)

        reason = self._mismatch_reason(
            expectation,
            observed_present=observed_present,
            observed_pose=observed_pose,
            observed_state=observed_state,
            distance=distance,
        )
        zone_id = zone
        if zone_id is None and expectation.hit is not None:
            zone_id = str(expectation.hit.metadata.get("zone") or expectation.hit.scene_id)

        if reason is None:
            self._confirmations += 1
            self._boost_trust(query, t)
            if zone_id:
                self._boost_zone(zone_id, t)
            self._pending.pop(query, None)
            return VerificationResult(
                confirmed=True,
                violation=None,
                updated_state_id=None,
                diff=None,
                trigger_threshold=self.zone_trigger_threshold(zone_id),
                confidence=self.decayed_confidence(query, t),
            )

        violation = ExpectationViolation(
            query=query,
            expected_xyz=expectation.expected_xyz,
            observed_xyz=observed_pose,
            expected_state=expectation.expected_state,
            observed_state=observed_state,
            expected_present=expectation.expected_present,
            observed_present=observed_present,
            distance=distance,
            timestamp_ms=t,
            reason=reason,
            zone=zone_id,
        )
        self._violations.append(violation)
        self._penalise_trust(query, t)
        if zone_id:
            self._penalise_zone(zone_id, t)
        self._calibrate_after_violation(zone_id)

        updated_id = None
        if self.config.auto_update_memory:
            updated_id = self._repair_memory(
                query=query,
                expectation=expectation,
                observed_pose=observed_pose,
                observed_present=observed_present,
                observed_state=observed_state,
                t=t,
                embedding=embedding,
                zone=zone_id,
                metadata=metadata,
            )

        diff_result = None
        if self.config.auto_diff:
            diff_result = self._targeted_diff(expectation, t, zone_id)

        self._pending.pop(query, None)
        return VerificationResult(
            confirmed=False,
            violation=violation,
            updated_state_id=updated_id,
            diff=diff_result,
            trigger_threshold=self.zone_trigger_threshold(zone_id),
            confidence=self.decayed_confidence(query, t),
        )

    def score_probe(
        self,
        query: str | None = None,
        *,
        observed_xyz: XYZ | None = None,
        observed_present: bool = True,
        observed_state: str | None = None,
        t: int,
        embedding: Embedding | None = None,
        zone: str | None = None,
        decision: PassDecision | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProbeResult:
        """Score a forced probe against observed reality and close the loop.

        Unlike :meth:`verify`, this path does not require a prior
        :meth:`where` retrieval. A silent move or change lowers the
        novelty gate toward the safety floor, penalises zone confidence,
        writes the observed reality back into memory, and runs a targeted
        ``diff()``. A clean probe restores zone confidence without raising
        the trigger threshold.
        """
        if not isinstance(t, int) or isinstance(t, bool) or t < 0:
            raise ValueError(f"t must be a non-negative int, got {t!r}")
        pending = self._last_forced_probe
        if decision is not None:
            if not decision.forced_by_safety:
                raise ValueError("score_probe requires a forced safety-probe decision")
            if pending is None or pending.timestamp_ms != decision.timestamp_ms:
                raise ValueError("no matching forced probe is waiting to be scored")
        if pending is None:
            raise ValueError("no forced probe is waiting to be scored")
        if pending.probe_reason not in _FORCED_PROBE_REASONS:
            raise ValueError(f"unsupported probe reason {pending.probe_reason!r}")

        zone_id = zone if zone is not None else pending.zone
        label = query if query else pending.query
        prior = pending.prior
        if prior is None:
            prior = self._snapshot_prior(zone_id, label, scene_id=pending.scene_id)

        observed_pose = None if observed_xyz is None else _as_xyz(observed_xyz)
        if observed_pose is None and observed_present:
            observed_pose = pending.xyz
        observed_state_value = observed_state
        if observed_state_value is None and metadata is not None and "state" in metadata:
            observed_state_value = str(metadata["state"])

        previous = pending.result
        miss_reason, distance, expectation = self._probe_mismatch(
            prior=prior,
            query=label,
            observed_present=observed_present,
            observed_pose=observed_pose,
            observed_state=observed_state_value,
            embedding=embedding if embedding is not None else pending.embedding,
            pass_xyz=pending.xyz,
        )

        if previous is not None and previous.clean and miss_reason is None:
            return previous
        if previous is not None and not previous.clean:
            return previous

        if miss_reason is None:
            if previous is None:
                self._record_probe_outcome(zone_id, clean=True)
            self._boost_zone(zone_id, t)
            if label:
                self._boost_trust(label, t)
            result = ProbeResult(
                clean=True,
                miss=None,
                updated_state_id=None,
                diff=None,
                trigger_threshold=self.zone_trigger_threshold(zone_id),
                confidence=self.decayed_confidence(zone_id, t),
                probe_reason=pending.probe_reason,
                zone=zone_id,
                query=label,
            )
            pending.result = result
            return result

        miss = ProbeMiss(
            query=label,
            expected_xyz=None if expectation is None else expectation.expected_xyz,
            observed_xyz=observed_pose,
            expected_state=None if expectation is None else expectation.expected_state,
            observed_state=observed_state_value,
            expected_present=True if expectation is None else expectation.expected_present,
            observed_present=observed_present,
            distance=distance,
            timestamp_ms=t,
            reason=miss_reason,
            probe_reason=pending.probe_reason,
            zone=zone_id,
        )
        self._probe_misses.append(miss)
        if previous is not None and previous.clean:
            self._record_probe_outcome(zone_id, clean=False, upgrade_from_clean=True)
            self._undo_clean_probe_boost(zone_id, label, t)
        elif previous is None:
            self._record_probe_outcome(zone_id, clean=False)
        if label:
            self._penalise_trust(label, t)
        self._penalise_zone(zone_id, t)
        self._calibrate_after_violation(zone_id)

        updated_id = None
        if self.config.auto_update_memory:
            repair_query = label or (zone_id if prior is not None else None)
            if repair_query is not None:
                updated_id = self._repair_memory(
                    query=repair_query,
                    expectation=expectation
                    if expectation is not None
                    else Expectation(
                        query=repair_query,
                        expected_xyz=None
                        if prior is None
                        else (float(prior.x), float(prior.y), float(prior.z)),
                        expected_state=None,
                        expected_present=prior is not None,
                        timestamp_ms=t if prior is None else prior.timestamp_ms,
                        state_id=None if prior is None else prior.id or None,
                        confidence=0.0 if prior is None else prior.confidence,
                        hit=prior,
                    ),
                    observed_pose=observed_pose,
                    observed_present=observed_present,
                    observed_state=observed_state_value,
                    t=t,
                    embedding=embedding if embedding is not None else pending.embedding,
                    zone=zone_id,
                    metadata=metadata,
                    repair_source="probe",
                )

        diff_result = None
        if self.config.auto_diff:
            diff_expectation = expectation
            if diff_expectation is None and prior is not None:
                diff_expectation = Expectation(
                    query=label or zone_id,
                    expected_xyz=(float(prior.x), float(prior.y), float(prior.z)),
                    expected_state=None,
                    expected_present=True,
                    timestamp_ms=prior.timestamp_ms,
                    state_id=prior.id or None,
                    confidence=prior.confidence,
                    hit=prior,
                )
            if diff_expectation is not None:
                diff_result = self._targeted_diff(diff_expectation, t, zone_id)

        result = ProbeResult(
            clean=False,
            miss=miss,
            updated_state_id=updated_id,
            diff=diff_result,
            trigger_threshold=self.zone_trigger_threshold(zone_id),
            confidence=self.decayed_confidence(zone_id, t),
            probe_reason=pending.probe_reason,
            zone=zone_id,
            query=label,
        )
        pending.result = result
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _decay_value(self, confidence: float, stamped_ms: int | None, now_ms: int) -> float:
        if stamped_ms is None:
            return float(confidence)
        age = max(0, now_ms - stamped_ms)
        if age >= self.config.memory_ttl_ms:
            return 0.0
        return float(decay_score(confidence, float(age), self.config.decay_lambda))

    def _ensure_zone_threshold(self, zone: str) -> float:
        """Initialise *zone* at the base threshold on first use."""
        if zone not in self._zone_thresholds:
            self._zone_thresholds[zone] = float(self.config.base_trigger_threshold)
            stats = self._zones.get(zone)
            if stats is not None:
                stats.trigger_threshold = self._zone_thresholds[zone]
        return self._zone_thresholds[zone]

    def _effective_threshold(self, zone: str, now_ms: int) -> float:
        threshold = self.zone_trigger_threshold(zone)
        trust = self.decayed_confidence(zone, now_ms)
        stats = self._zones.get(zone)
        stale = trust < self.config.min_trust
        if (
            stats is not None
            and stats.last_pass_ms is not None
            and now_ms - stats.last_pass_ms >= self.config.memory_ttl_ms
        ):
            stale = True
        if stale:
            threshold = self.config.min_novelty_floor
        return _clamp(threshold, self.config.min_novelty_floor, self.config.max_trigger_threshold)

    def _safety_reason(self, zone: str, now_ms: int, novelty_score: float) -> str | None:
        stats = self.zone_stats(zone)
        trust = self.decayed_confidence(zone, now_ms)
        if (
            stats.last_pass_ms is not None
            and now_ms - stats.last_pass_ms >= self.config.memory_ttl_ms
        ):
            return "ttl_expired"
        if trust < self.config.min_trust:
            return "confidence_floor"
        if stats.consecutive_quiet >= self.config.max_quiet_passes:
            return "safety_probe"
        # A change whose novelty sits on or above the safety floor cannot be
        # hidden just because quiet-pass calibration raised the trigger.
        zone_threshold = self.zone_trigger_threshold(zone)
        if (
            novelty_score >= self.config.min_novelty_floor
            and novelty_score < zone_threshold
            and trust < 1.0
        ):
            return "novelty_floor"
        return None

    def _score_pass(
        self,
        *,
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        embedding: Embedding,
        metadata: dict[str, Any],
        threshold: float,
    ) -> tuple[float, Any, bool, str]:
        if self._gate is not None:
            decision = self._gate.observe(frame, xyz, t, embedding, metadata=metadata)
            return (
                float(decision.novelty_score),
                decision,
                bool(decision.triggered),
                str(decision.reason),
            )
        result = self.memory.novelty(xyz, t=t, embedding=embedding, threshold=threshold)
        triggered = bool(result.is_novel)
        return float(result.score), None, triggered, "wakeup" if triggered else "quiet"

    def _invoke_safety_callback(
        self,
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        novelty: float,
        gate_decision: Any,
    ) -> Any:
        callback = self._on_novelty
        if callback is None and self._gate is not None:
            callback = getattr(self._gate, "_on_novelty", None)
        if callback is None:
            return None
        roi = None if gate_decision is None else getattr(gate_decision, "roi", None)
        return callback(frame, xyz, t, novelty, roi)

    def _record_pass(
        self,
        stats: ZonePassStats,
        t: int,
        *,
        quiet: bool,
        woke: bool,
        warmup: bool,
        forced: bool,
    ) -> None:
        stats.passes += 1
        stats.last_pass_ms = t
        stats.confidence = self._decay_value(stats.confidence, stats.confidence_ms, t)
        stats.confidence_ms = t
        if warmup:
            stats.warmup_passes += 1
            return
        if quiet:
            stats.quiet_passes += 1
            stats.consecutive_quiet += 1
            stats.confidence = min(1.0, stats.confidence + 0.02)
        if woke:
            stats.wakeups += 1
            stats.consecutive_quiet = 0
            stats.last_wakeup_ms = t
            if forced:
                stats.safety_wakeups += 1
                stats.forced_probes += 1

    def _calibrate_after_quiet(self, zone: str | None = None) -> None:
        raised = self.zone_trigger_threshold(zone) + self.config.quiet_raise_step
        self._set_threshold(raised, zone=zone)

    def _calibrate_after_violation(self, zone: str | None = None) -> None:
        lowered = self.zone_trigger_threshold(zone) - self.config.violation_drop_step
        self._set_threshold(lowered, zone=zone)

    def _set_threshold(self, value: float, zone: str | None = None) -> None:
        clamped = _clamp(
            float(value), self.config.min_novelty_floor, self.config.max_trigger_threshold
        )
        if zone:
            self._zone_thresholds[zone] = clamped
            self.zone_stats(zone).trigger_threshold = clamped
        # Keep the global view in sync with the zone that was just calibrated
        # so existing callers that read ``trigger_threshold`` stay compatible.
        self._trigger_threshold = clamped
        self._global.trigger_threshold = clamped
        self._apply_gate_threshold(clamped)

    def _novelty_gate(self) -> Any:
        """Return the gate object whose ``trigger_threshold`` the grader owns."""
        if self._gate is None:
            return None
        inner = getattr(self._gate, "novelty_gate", None)
        if inner is not None:
            return inner
        return self._gate

    def _apply_gate_threshold(self, threshold: float) -> None:
        gate = self._novelty_gate()
        if gate is None:
            return
        config = getattr(gate, "config", None)
        if config is None:
            return
        reset = min(float(getattr(config, "reset_threshold", threshold)), threshold)
        try:
            gate._config = replace(config, trigger_threshold=threshold, reset_threshold=reset)
        except (TypeError, ValueError):
            config.trigger_threshold = threshold
            if getattr(config, "reset_threshold", 0.0) > threshold:
                config.reset_threshold = threshold

    def _touch_trust(
        self,
        key: str,
        t: int,
        xyz: tuple[float, float, float] | None,
        state: Any,
        hit: WorldState | None,
    ) -> None:
        record = self._trust.get(key)
        if record is None:
            record = _TrustRecord()
            self._trust[key] = record
        record.confidence = self._decay_value(record.confidence, record.confidence_ms, t)
        record.confidence_ms = t
        record.last_seen_ms = t
        record.xyz = xyz
        record.state = None if state is None else str(state)
        record.hit = hit

    def _boost_trust(self, key: str, t: int) -> None:
        record = self._trust.setdefault(key, _TrustRecord())
        record.confidence = min(
            1.0,
            self._decay_value(record.confidence, record.confidence_ms, t)
            + self.config.confirm_boost,
        )
        record.confidence_ms = t
        record.last_seen_ms = t

    def _penalise_trust(self, key: str, t: int) -> None:
        record = self._trust.setdefault(key, _TrustRecord())
        record.confidence = max(
            0.0,
            self._decay_value(record.confidence, record.confidence_ms, t)
            - self.config.violation_penalty,
        )
        record.confidence_ms = t
        record.last_seen_ms = t

    def _boost_zone(self, zone: str, t: int) -> None:
        stats = self.zone_stats(zone)
        stats.confidence = min(
            1.0,
            self._decay_value(stats.confidence, stats.confidence_ms, t) + self.config.confirm_boost,
        )
        stats.confidence_ms = t

    def _penalise_zone(self, zone: str, t: int) -> None:
        stats = self.zone_stats(zone)
        stats.confidence = max(
            0.0,
            self._decay_value(stats.confidence, stats.confidence_ms, t)
            - self.config.violation_penalty,
        )
        stats.confidence_ms = t

    def _lookup_label(self, label: str, *, scene_id: str | None) -> WorldState | None:
        indexed = self._label_index.get(label)
        if indexed is not None and (scene_id is None or indexed.scene_id == scene_id):
            return indexed
        sdk_hit = self.memory.where(label, scene_id=scene_id)
        if sdk_hit:
            latest = sdk_hit[0]
            self._label_index[label] = latest
            return latest
        return None

    def _mismatch_reason(
        self,
        expectation: Expectation,
        *,
        observed_present: bool,
        observed_pose: tuple[float, float, float] | None,
        observed_state: str | None,
        distance: float | None,
    ) -> str | None:
        if expectation.expected_present and not observed_present:
            return "missing"
        if not expectation.expected_present and observed_present:
            return "unexpected_present"
        if (
            expectation.expected_present
            and observed_present
            and distance is not None
            and distance > self.config.location_tolerance
        ):
            return "moved"
        if (
            expectation.expected_state is not None
            and observed_state is not None
            and expectation.expected_state != observed_state
        ):
            return "state_changed"
        if expectation.expected_present and observed_present and observed_pose is None:
            return "unverified_location"
        return None

    def _repair_memory(
        self,
        *,
        query: str,
        expectation: Expectation,
        observed_pose: tuple[float, float, float] | None,
        observed_present: bool,
        observed_state: str | None,
        t: int,
        embedding: Embedding | None,
        zone: str | None,
        metadata: dict[str, Any] | None,
        repair_source: str = "violation",
    ) -> str | None:
        payload = dict(metadata) if metadata is not None else {}
        payload["label"] = query
        payload["repaired_from_violation"] = repair_source == "violation"
        payload["repaired_from_probe"] = repair_source == "probe"
        if zone is not None:
            payload["zone"] = zone
        if observed_state is not None:
            payload["state"] = observed_state
        if not observed_present:
            payload["present"] = False
            pose = expectation.expected_xyz or (0.0, 0.0, 0.0)
        else:
            payload["present"] = True
            if observed_pose is None:
                return None
            pose = observed_pose
        vector = embedding
        if vector is None and expectation.hit is not None:
            vector = expectation.hit.vector
        if vector is None:
            return None
        state_id = self.memory.observe(
            pose,
            t=t,
            embedding=vector,
            metadata=payload,
            confidence=max(self.config.min_trust, 0.5),
        )
        stored = WorldState(
            x=pose[0],
            y=pose[1],
            z=pose[2],
            timestamp_ms=t,
            vector=[float(v) for v in vector],
            scene_id=self.memory.scene_id,
            confidence=max(self.config.min_trust, 0.5),
            metadata=payload,
            id=state_id,
        )
        if observed_present:
            self._label_index[query] = stored
            self._touch_trust(query, t, pose, observed_state, stored)
        else:
            self._label_index.pop(query, None)
        zone_key = payload.get("zone")
        if isinstance(zone_key, str) and zone_key:
            self._zone_latest[zone_key] = stored
        self._observe_anchors(stored)
        return state_id

    def _targeted_diff(
        self,
        expectation: Expectation,
        t: int,
        zone: str | None,
    ) -> SpatialDiffResult | None:
        client = self.memory.client
        diff = getattr(client, "diff", None)
        if not callable(diff):
            return None
        t1 = expectation.timestamp_ms
        region = None
        if expectation.expected_xyz is not None:
            radius = max(self.config.location_tolerance, self.memory.radius)
            x, y, z = expectation.expected_xyz
            region = {
                "x_min": max(0.0, x - radius),
                "x_max": min(1.0, x + radius),
                "y_min": max(0.0, y - radius),
                "y_max": min(1.0, y + radius),
                "z_min": max(0.0, z - radius),
                "z_max": min(1.0, z + radius),
            }
        try:
            result = diff(
                t1,
                t,
                threshold=self.config.diff_threshold,
                region=region,
                scene_id=None if expectation.hit is None else expectation.hit.scene_id or None,
            )
        except (TypeError, ValueError):
            result = diff(t1, t, threshold=self.config.diff_threshold)
        if isinstance(result, SpatialDiffResult):
            return result
        return None

    def _observe_anchors(self, state: WorldState) -> None:
        if self._anchors is None:
            return
        observe = getattr(self._anchors, "observe", None)
        if callable(observe):
            observe(state)

    def _snapshot_prior(
        self,
        zone: str,
        query: str | None,
        *,
        scene_id: str | None,
    ) -> WorldState | None:
        if query:
            hit = self._lookup_label(query, scene_id=scene_id)
            if hit is not None:
                return hit
        return self._zone_latest.get(zone)

    def _inspection_from_callback(self, result: Any) -> dict[str, Any] | None:
        if not isinstance(result, dict):
            return None
        payload: dict[str, Any] = {}
        xyz = result.get("observed_xyz", result.get("xyz"))
        if xyz is not None:
            payload["xyz"] = xyz
        if "observed_present" in result:
            payload["present"] = bool(result["observed_present"])
        elif "present" in result:
            payload["present"] = bool(result["present"])
        state = result.get("observed_state", result.get("state"))
        if state is not None:
            payload["state"] = state
        query = result.get("query", result.get("label"))
        if query:
            payload["query"] = str(query)
        return payload or None

    def _record_probe_outcome(
        self,
        zone: str,
        *,
        clean: bool,
        upgrade_from_clean: bool = False,
    ) -> None:
        for stats in (self.zone_stats(zone), self._global):
            if upgrade_from_clean:
                stats.probe_cleans = max(0, stats.probe_cleans - 1)
                stats.probe_misses += 1
            elif clean:
                stats.probe_cleans += 1
            else:
                stats.probe_misses += 1

    def _undo_clean_probe_boost(self, zone: str, label: str | None, t: int) -> None:
        stats = self.zone_stats(zone)
        stats.confidence = max(
            0.0,
            self._decay_value(stats.confidence, stats.confidence_ms, t) - self.config.confirm_boost,
        )
        stats.confidence_ms = t
        if label:
            record = self._trust.setdefault(label, _TrustRecord())
            record.confidence = max(
                0.0,
                self._decay_value(record.confidence, record.confidence_ms, t)
                - self.config.confirm_boost,
            )
            record.confidence_ms = t

    def _probe_mismatch(
        self,
        *,
        prior: WorldState | None,
        query: str | None,
        observed_present: bool,
        observed_pose: tuple[float, float, float] | None,
        observed_state: str | None,
        embedding: Embedding | Sequence[float] | None,
        pass_xyz: tuple[float, float, float],
    ) -> tuple[str | None, float | None, Expectation | None]:
        if prior is None:
            return None, None, None
        expected_state = prior.metadata.get("state")
        expected_present = bool(prior.metadata.get("present", True))
        expected_xyz = (float(prior.x), float(prior.y), float(prior.z))
        expectation = Expectation(
            query=query or str(prior.metadata.get("label") or prior.metadata.get("zone") or ""),
            expected_xyz=expected_xyz,
            expected_state=None if expected_state is None else str(expected_state),
            expected_present=expected_present,
            timestamp_ms=prior.timestamp_ms,
            state_id=prior.id or None,
            confidence=prior.confidence,
            hit=prior,
        )
        distance = None
        if observed_pose is not None:
            distance = _distance(expected_xyz, observed_pose)
        reason = self._mismatch_reason(
            expectation,
            observed_present=observed_present,
            observed_pose=observed_pose,
            observed_state=observed_state,
            distance=distance,
        )
        if reason is not None:
            return reason, distance, expectation
        if embedding is not None and prior.vector:
            similarity = clamped_cosine(embedding, prior.vector)
            if (1.0 - similarity) > self.config.diff_threshold:
                scene_distance = _distance(expected_xyz, pass_xyz)
                return "scene_changed", scene_distance, expectation
        return None, distance, expectation


__all__ = [
    "DEFAULT_BASE_TRIGGER_THRESHOLD",
    "DEFAULT_MAX_TRIGGER_THRESHOLD",
    "DEFAULT_MIN_NOVELTY_FLOOR",
    "Expectation",
    "ExpectationViolation",
    "PassDecision",
    "ProbeMiss",
    "ProbeResult",
    "SelfGradeConfig",
    "SelfGradeReport",
    "SpatialMemoryGrader",
    "VerificationResult",
    "ZonePassStats",
]
