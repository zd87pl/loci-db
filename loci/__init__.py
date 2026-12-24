"""LOCI — spatial memory for Physical AI: a 4D spatiotemporal vector memory for world models."""

from typing import TYPE_CHECKING, Any

from loci.local_client import LocalLociClient, QueryStats
from loci.retrieval.predict import PredictRetrieveResult, PredictThenRetrieve
from loci.schema import ScoredWorldState, WorldState
from loci.sdk import (
    DEFAULT_NOVELTY_THRESHOLD,
    DEFAULT_RADIUS,
    Loci,
    NoveltyResult,
    is_novel,
)
from loci.self_grade import (
    Expectation,
    ExpectationViolation,
    PassDecision,
    ProbeMiss,
    ProbeResult,
    SelfGradeConfig,
    SelfGradeReport,
    SpatialMemoryGrader,
    VerificationResult,
    ZonePassStats,
)
from loci.spatial.adaptive import DensityStats
from loci.spatial.hilbert import HilbertIndex, SpatialBounds
from loci.sync import (
    HilbertMerkleTree,
    SyncDelta,
    SyncStats,
    apply_delta,
    sync_bidirectional,
    sync_diff,
)
from loci.temporal.anchors import AnchorMemory, AnchorPolicy
from loci.temporal.consolidation import ConsolidationPolicy
from loci.temporal.diff import CellChange, CellSnapshot, DiffSummary, SpatialDiffResult

if TYPE_CHECKING:
    from loci.async_client import AsyncLociClient
    from loci.client import LociClient
    from loci.fleet_memory import (
        FaultSignature,
        FleetLookup,
        FleetMemory,
        FleetMemoryConfig,
        FleetMemoryStats,
        SpatialDelta,
        StoredDecision,
    )
    from loci.jev_wakeup import (
        Box,
        Choice,
        JevClient,
        JevError,
        JevGateDecision,
        JevGateStats,
        MockJevClient,
        Noul,
        NoveltyJevGate,
        RoutingPolicy,
        Score,
    )
    from loci.vlm_wakeup import ROI, GateConfig, GateDecision, GateStats, NoveltyVLMGate

_VLM_WAKEUP_EXPORTS = (
    "ROI",
    "GateConfig",
    "GateDecision",
    "GateStats",
    "NoveltyVLMGate",
)
_JEV_WAKEUP_EXPORTS = (
    "Box",
    "Choice",
    "JevClient",
    "JevError",
    "JevGateDecision",
    "JevGateStats",
    "MockJevClient",
    "Noul",
    "NoveltyJevGate",
    "RoutingPolicy",
    "Score",
)
_FLEET_MEMORY_EXPORTS = (
    "FaultSignature",
    "FleetLookup",
    "FleetMemory",
    "FleetMemoryConfig",
    "FleetMemoryStats",
    "SpatialDelta",
    "StoredDecision",
)

__all__ = [
    "AnchorMemory",
    "AnchorPolicy",
    "AsyncLociClient",
    "Box",
    "CellChange",
    "CellSnapshot",
    "Choice",
    "ConsolidationPolicy",
    "DEFAULT_NOVELTY_THRESHOLD",
    "DEFAULT_RADIUS",
    "DensityStats",
    "DiffSummary",
    "Expectation",
    "ExpectationViolation",
    "FaultSignature",
    "FleetLookup",
    "FleetMemory",
    "FleetMemoryConfig",
    "FleetMemoryStats",
    "GateConfig",
    "GateDecision",
    "GateStats",
    "HilbertIndex",
    "HilbertMerkleTree",
    "JevClient",
    "JevError",
    "JevGateDecision",
    "JevGateStats",
    "Loci",
    "LociClient",
    "LocalLociClient",
    "MockJevClient",
    "Noul",
    "NoveltyJevGate",
    "NoveltyResult",
    "NoveltyVLMGate",
    "PassDecision",
    "PredictRetrieveResult",
    "PredictThenRetrieve",
    "ProbeMiss",
    "ProbeResult",
    "QueryStats",
    "ROI",
    "RoutingPolicy",
    "Score",
    "ScoredWorldState",
    "SelfGradeConfig",
    "SelfGradeReport",
    "SpatialBounds",
    "SpatialDelta",
    "StoredDecision",
    "SpatialDiffResult",
    "SpatialMemoryGrader",
    "SyncDelta",
    "SyncStats",
    "VerificationResult",
    "WorldState",
    "ZonePassStats",
    "apply_delta",
    "is_novel",
    "sync_bidirectional",
    "sync_diff",
]
__version__ = "0.6.0"


def __getattr__(name: str) -> Any:
    if name == "LociClient":
        from loci.client import LociClient

        return LociClient
    if name == "AsyncLociClient":
        from loci.async_client import AsyncLociClient

        return AsyncLociClient
    if name in _VLM_WAKEUP_EXPORTS:
        from loci import vlm_wakeup

        return getattr(vlm_wakeup, name)
    if name in _JEV_WAKEUP_EXPORTS:
        from loci import jev_wakeup

        return getattr(jev_wakeup, name)
    if name in _FLEET_MEMORY_EXPORTS:
        from loci import fleet_memory

        return getattr(fleet_memory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        {
            *globals().keys(),
            "LociClient",
            "AsyncLociClient",
            *_VLM_WAKEUP_EXPORTS,
            *_JEV_WAKEUP_EXPORTS,
            *_FLEET_MEMORY_EXPORTS,
        }
    )
