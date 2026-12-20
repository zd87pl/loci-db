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
from loci.temporal.consolidation import ConsolidationPolicy

if TYPE_CHECKING:
    from loci.async_client import AsyncLociClient
    from loci.client import LociClient

__all__ = [
    "AsyncLociClient",
    "ConsolidationPolicy",
    "DEFAULT_NOVELTY_THRESHOLD",
    "DEFAULT_RADIUS",
    "DensityStats",
    "HilbertIndex",
    "HilbertMerkleTree",
    "Loci",
    "LociClient",
    "LocalLociClient",
    "NoveltyResult",
    "PredictRetrieveResult",
    "PredictThenRetrieve",
    "QueryStats",
    "ScoredWorldState",
    "SpatialBounds",
    "SyncDelta",
    "SyncStats",
    "WorldState",
    "apply_delta",
    "is_novel",
    "sync_bidirectional",
    "sync_diff",
]
__version__ = "0.4.0"


def __getattr__(name: str) -> Any:
    if name == "LociClient":
        from loci.client import LociClient

        return LociClient
    if name == "AsyncLociClient":
        from loci.async_client import AsyncLociClient

        return AsyncLociClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals().keys(), "LociClient", "AsyncLociClient"})
