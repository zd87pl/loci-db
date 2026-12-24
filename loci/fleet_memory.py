"""Fleet-memory decision reuse with a compound-anomaly guardrail.

A first-time fault still wakes the VLM / Jev model. A later fault may reuse
that stored ``act`` / ``ignore`` / ``escalate`` decision in well under a
millisecond, but only when every current spatial delta is explained by the
stored signature. An unexplained secondary delta (a leak beside a slipped
crate, a new cell, a changed tile) is treated as a compound anomaly: the
fast path is refused and the heavy model is woken.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from loci.retrieval.similarity import clamped_cosine

FleetRoute = Literal["act", "ignore", "escalate"]
LookupReason = Literal[
    "reuse",
    "no_match",
    "compound_anomaly",
    "missing_spatial_deltas",
    "empty_memory",
]

_VALID_ROUTES: frozenset[str] = frozenset({"act", "ignore", "escalate"})
_VALID_KINDS: frozenset[str] = frozenset({"changed", "appeared", "disappeared"})


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_floats(values: Any, *, name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not hasattr(values, "__iter__"):
        raise ValueError(f"{name} must be a non-empty sequence of finite floats")
    out: list[float] = []
    for idx, raw in enumerate(values):
        if isinstance(raw, (bool, complex)) or not _is_real_number(raw):
            raise ValueError(f"{name}[{idx}] must be a real finite float, got {raw!r}")
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{idx}] must be finite, got {raw!r}")
        out.append(number)
    if not out:
        raise ValueError(f"{name} must be a non-empty sequence of finite floats")
    return tuple(out)


def _cell(value: Any) -> tuple[int, int, int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"cell must be a length-3 sequence of ints, got {value!r}")
    if len(value) != 3:
        raise ValueError(f"cell must have length 3, got {len(value)}")
    coords: list[int] = []
    for axis, raw in zip(("ix", "iy", "iz"), value, strict=True):
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise ValueError(f"cell.{axis} must be an int, got {raw!r}")
        if raw < 0:
            raise ValueError(f"cell.{axis} must be >= 0, got {raw}")
        coords.append(raw)
    return (coords[0], coords[1], coords[2])


def _xyz(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"xyz must be a length-3 sequence of finite floats, got {value!r}")
    if len(value) != 3:
        raise ValueError(f"xyz must have length 3, got {len(value)}")
    coords: list[float] = []
    for axis, raw in zip(("x", "y", "z"), value, strict=True):
        if isinstance(raw, (bool, complex)) or not _is_real_number(raw):
            raise ValueError(f"xyz.{axis} must be a real finite float, got {raw!r}")
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError(f"xyz.{axis} must be finite, got {raw!r}")
        coords.append(number)
    return (coords[0], coords[1], coords[2])


@dataclass(frozen=True)
class SpatialDelta:
    """One cell- or tile-level change used as a fleet-memory signature atom."""

    cell: tuple[int, int, int]
    embedding: tuple[float, ...]
    kind: str = "changed"
    xyz: tuple[float, float, float] | None = None
    label: str | None = None
    magnitude: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "cell", _cell(self.cell))
        object.__setattr__(self, "embedding", _finite_floats(self.embedding, name="embedding"))
        kind = str(self.kind)
        if kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {sorted(_VALID_KINDS)}, got {self.kind!r}")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "xyz", _xyz(self.xyz))
        if self.label is not None:
            object.__setattr__(self, "label", str(self.label))
        if not _is_real_number(self.magnitude) or not math.isfinite(float(self.magnitude)):
            raise ValueError(f"magnitude must be a finite float, got {self.magnitude!r}")
        if float(self.magnitude) < 0.0:
            raise ValueError(f"magnitude must be >= 0, got {self.magnitude}")
        object.__setattr__(self, "magnitude", float(self.magnitude))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "cell": list(self.cell),
            "embedding": list(self.embedding),
            "kind": self.kind,
            "xyz": None if self.xyz is None else list(self.xyz),
            "label": self.label,
            "magnitude": self.magnitude,
        }


@dataclass(frozen=True)
class FaultSignature:
    """Spatial-delta signature of one fault observation.

    ``embedding`` is an optional global frame vector. Fast-path reuse never
    keys off that vector alone: every current :class:`SpatialDelta` must be
    explained by the stored signature.
    """

    deltas: tuple[SpatialDelta, ...]
    source: str | None = None
    embedding: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        deltas = tuple(
            delta if isinstance(delta, SpatialDelta) else coerce_spatial_delta(delta)
            for delta in self.deltas
        )
        object.__setattr__(self, "deltas", deltas)
        if self.source is not None:
            object.__setattr__(self, "source", str(self.source))
        if self.embedding is not None:
            object.__setattr__(self, "embedding", _finite_floats(self.embedding, name="embedding"))

    @property
    def primary(self) -> SpatialDelta | None:
        """Highest-magnitude delta, or ``None`` when the signature is empty."""
        if not self.deltas:
            return None
        return max(self.deltas, key=lambda delta: (delta.magnitude, delta.cell))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "deltas": [delta.to_dict() for delta in self.deltas],
            "source": self.source,
            "embedding": None if self.embedding is None else list(self.embedding),
        }


@dataclass(frozen=True)
class StoredDecision:
    """A model routing decision retained for later fleet-memory reuse."""

    route: FleetRoute
    signature: FaultSignature
    source: str | None = None
    t: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "route": self.route,
            "signature": self.signature.to_dict(),
            "source": self.source,
            "t": self.t,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FleetLookup:
    """Result of :meth:`FleetMemory.lookup`."""

    reuse: bool
    reason: LookupReason
    latency_ms: float
    route: FleetRoute | None = None
    match_score: float = 0.0
    stored: StoredDecision | None = None
    unexplained: tuple[SpatialDelta, ...] = ()
    primary_matched: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "reuse": self.reuse,
            "reason": self.reason,
            "latency_ms": self.latency_ms,
            "route": self.route,
            "match_score": self.match_score,
            "stored": None if self.stored is None else self.stored.to_dict(),
            "unexplained": [delta.to_dict() for delta in self.unexplained],
            "primary_matched": self.primary_matched,
        }


@dataclass
class FleetMemoryConfig:
    """Matching thresholds for :class:`FleetMemory`."""

    match_threshold: float = 0.92
    require_kind_match: bool = True

    def __post_init__(self) -> None:
        if not _is_real_number(self.match_threshold) or not math.isfinite(
            float(self.match_threshold)
        ):
            raise ValueError(
                f"match_threshold must be a finite float in (0, 1], got {self.match_threshold!r}"
            )
        threshold = float(self.match_threshold)
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"match_threshold must be in (0, 1], got {self.match_threshold!r}")
        self.match_threshold = threshold
        if not isinstance(self.require_kind_match, bool):
            raise ValueError("require_kind_match must be a bool")


@dataclass
class FleetMemoryStats:
    """Running telemetry for :class:`FleetMemory`."""

    lookups: int = 0
    hits: int = 0
    misses: int = 0
    compound_bypasses: int = 0
    remembered: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "misses": self.misses,
            "compound_bypasses": self.compound_bypasses,
            "remembered": self.remembered,
        }


def coerce_spatial_delta(value: Any) -> SpatialDelta:
    """Build a :class:`SpatialDelta` from a mapping or existing instance."""
    if isinstance(value, SpatialDelta):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(f"spatial delta must be a SpatialDelta or mapping, got {type(value)!r}")
    return SpatialDelta(
        cell=tuple(value["cell"]),
        embedding=value["embedding"],
        kind=str(value.get("kind", "changed")),
        xyz=value.get("xyz"),
        label=value.get("label"),
        magnitude=float(value.get("magnitude", 1.0)),
    )


def signature_from_deltas(
    deltas: Sequence[Any],
    *,
    source: str | None = None,
    embedding: Sequence[float] | None = None,
) -> FaultSignature:
    """Build a :class:`FaultSignature` from raw spatial-delta records."""
    return FaultSignature(
        deltas=tuple(coerce_spatial_delta(delta) for delta in deltas),
        source=source,
        embedding=None if embedding is None else tuple(embedding),
    )


def _delta_score(left: SpatialDelta, right: SpatialDelta, *, require_kind_match: bool) -> float:
    if require_kind_match and left.kind != right.kind:
        return 0.0
    if len(left.embedding) != len(right.embedding):
        return 0.0
    return clamped_cosine(left.embedding, right.embedding)


def _best_stored_score(
    delta: SpatialDelta,
    stored: Sequence[SpatialDelta],
    *,
    require_kind_match: bool,
) -> float:
    best = 0.0
    for candidate in stored:
        score = _delta_score(delta, candidate, require_kind_match=require_kind_match)
        if score > best:
            best = score
    return best


def _primary_match_score(
    current: FaultSignature,
    stored: FaultSignature,
    *,
    require_kind_match: bool,
) -> float:
    current_primary = current.primary
    stored_primary = stored.primary
    if current_primary is None or stored_primary is None:
        return 0.0
    score = _delta_score(current_primary, stored_primary, require_kind_match=require_kind_match)
    # A crate slip can land in a different cell on another bay. Fall back to
    # the best pairwise delta match so cross-bay reuse still works.
    for delta in current.deltas:
        pairwise = _best_stored_score(delta, stored.deltas, require_kind_match=require_kind_match)
        if pairwise > score:
            score = pairwise
    return score


class FleetMemory:
    """In-process store of fault decisions shared across bays or robots.

    Lookup is fail-closed:

    * no stored decisions → miss
    * current observation has no spatial deltas → miss (a global embedding
      match is not enough to skip the VLM)
    * a stored decision matches the primary fault but leaves any current
      delta unexplained → ``compound_anomaly``, no reuse
    * every current delta is explained by one stored signature → reuse
    """

    def __init__(self, config: FleetMemoryConfig | None = None) -> None:
        self.config = config if config is not None else FleetMemoryConfig()
        self._decisions: list[StoredDecision] = []
        self._stats = FleetMemoryStats()

    @property
    def stats(self) -> FleetMemoryStats:
        """Running lookup / reuse telemetry."""
        return self._stats

    @property
    def decisions(self) -> tuple[StoredDecision, ...]:
        """Stored decisions in insertion order."""
        return tuple(self._decisions)

    def reset_stats(self) -> None:
        """Reset lookup telemetry without clearing stored decisions."""
        self._stats = FleetMemoryStats()

    def remember(
        self,
        signature: FaultSignature | Sequence[Any],
        route: str,
        *,
        source: str | None = None,
        t: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        embedding: Sequence[float] | None = None,
    ) -> StoredDecision:
        """Store a model decision for later reuse."""
        if route not in _VALID_ROUTES:
            raise ValueError(f"route must be one of {sorted(_VALID_ROUTES)}, got {route!r}")
        if isinstance(signature, FaultSignature):
            stored_signature = signature
        else:
            stored_signature = signature_from_deltas(signature, source=source, embedding=embedding)
        if not stored_signature.deltas:
            raise ValueError("cannot remember a decision without spatial deltas")
        if t is not None and (not isinstance(t, int) or isinstance(t, bool) or t < 0):
            raise ValueError(f"t must be a non-negative int or None, got {t!r}")
        decision = StoredDecision(
            route=route,  # type: ignore[arg-type]
            signature=stored_signature,
            source=source if source is not None else stored_signature.source,
            t=t,
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._decisions.append(decision)
        self._stats.remembered += 1
        return decision

    def lookup(self, signature: FaultSignature | Sequence[Any]) -> FleetLookup:
        """Return a reuse decision, or a miss that must wake the VLM / Jev model."""
        t0 = time.perf_counter()
        current = (
            signature if isinstance(signature, FaultSignature) else signature_from_deltas(signature)
        )
        self._stats.lookups += 1

        def _finish(result: FleetLookup) -> FleetLookup:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            finished = FleetLookup(
                reuse=result.reuse,
                reason=result.reason,
                latency_ms=latency_ms,
                route=result.route,
                match_score=result.match_score,
                stored=result.stored,
                unexplained=result.unexplained,
                primary_matched=result.primary_matched,
            )
            if finished.reuse:
                self._stats.hits += 1
            else:
                self._stats.misses += 1
                if finished.reason == "compound_anomaly":
                    self._stats.compound_bypasses += 1
            return finished

        if not current.deltas:
            return _finish(
                FleetLookup(reuse=False, reason="missing_spatial_deltas", latency_ms=0.0)
            )
        if not self._decisions:
            return _finish(FleetLookup(reuse=False, reason="empty_memory", latency_ms=0.0))

        threshold = self.config.match_threshold
        require_kind = self.config.require_kind_match
        best_clean: tuple[float, StoredDecision] | None = None
        best_compound: tuple[float, StoredDecision, tuple[SpatialDelta, ...]] | None = None

        for stored in self._decisions:
            primary_score = _primary_match_score(
                current, stored.signature, require_kind_match=require_kind
            )
            if primary_score < threshold:
                continue
            unexplained = tuple(
                delta
                for delta in current.deltas
                if _best_stored_score(
                    delta, stored.signature.deltas, require_kind_match=require_kind
                )
                < threshold
            )
            if unexplained:
                if best_compound is None or primary_score > best_compound[0]:
                    best_compound = (primary_score, stored, unexplained)
                continue
            if best_clean is None or primary_score > best_clean[0]:
                best_clean = (primary_score, stored)

        if best_clean is not None:
            score, stored = best_clean
            return _finish(
                FleetLookup(
                    reuse=True,
                    reason="reuse",
                    latency_ms=0.0,
                    route=stored.route,
                    match_score=score,
                    stored=stored,
                    primary_matched=True,
                )
            )
        if best_compound is not None:
            score, stored, unexplained = best_compound
            return _finish(
                FleetLookup(
                    reuse=False,
                    reason="compound_anomaly",
                    latency_ms=0.0,
                    route=None,
                    match_score=score,
                    stored=stored,
                    unexplained=unexplained,
                    primary_matched=True,
                )
            )
        return _finish(FleetLookup(reuse=False, reason="no_match", latency_ms=0.0))


__all__ = [
    "FaultSignature",
    "FleetLookup",
    "FleetMemory",
    "FleetMemoryConfig",
    "FleetMemoryStats",
    "FleetRoute",
    "LookupReason",
    "SpatialDelta",
    "StoredDecision",
    "coerce_spatial_delta",
    "signature_from_deltas",
]
