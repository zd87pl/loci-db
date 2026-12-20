"""Temporal epoch logic, decay, retention, and consolidation utilities."""

from loci.temporal.anchors import (
    AnchorMemory,
    AnchorPolicy,
    AnchorStats,
    ConsolidationReport,
    NoveltyResult,
    ObservationResult,
    SpatialAnchor,
)
from loci.temporal.consolidation import (
    ConsolidationPolicy,
    coarse_id,
    coarse_time_range,
    consolidate_states,
    data_collection_name,
    epochs_to_consolidate,
    fold_cutoff_ms,
    summary_collection_name,
)
from loci.temporal.decay import apply_decay, decay_score
from loci.temporal.diff import (
    CellChange,
    CellSnapshot,
    DiffSummary,
    SpatialDiffResult,
    compute_spatial_diff,
    encode_hilbert_3d,
)
from loci.temporal.retention import RetentionManager, RetentionPolicy, retention_cutoff_ms
from loci.temporal.sharding import epoch_id, epochs_in_range

__all__ = [
    "AnchorMemory",
    "AnchorPolicy",
    "AnchorStats",
    "apply_decay",
    "CellChange",
    "CellSnapshot",
    "coarse_id",
    "coarse_time_range",
    "compute_spatial_diff",
    "consolidate_states",
    "ConsolidationPolicy",
    "ConsolidationReport",
    "data_collection_name",
    "decay_score",
    "DiffSummary",
    "encode_hilbert_3d",
    "epoch_id",
    "epochs_in_range",
    "epochs_to_consolidate",
    "fold_cutoff_ms",
    "NoveltyResult",
    "ObservationResult",
    "retention_cutoff_ms",
    "RetentionManager",
    "RetentionPolicy",
    "SpatialAnchor",
    "SpatialDiffResult",
    "summary_collection_name",
]
