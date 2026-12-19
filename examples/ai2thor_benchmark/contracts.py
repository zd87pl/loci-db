"""Shared frozen dataclass contracts for the AI2-THOR × LOCI 4D spatial memory benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

BASE_TS_MS: int = 1_700_000_000_000
EPOCH_SIZE_MS: int = 60_000
STEP_INTERVAL_MS: int = 2_000
DEFAULT_SCENE: str = "FloorPlan1"
VECTOR_DIM: int = 512


@dataclass(frozen=True)
class Waypoint:
    """A reachable patrol viewpoint normalized into LOCI [0, 1]^3 coordinates."""

    index: int
    name: str
    x: float
    y: float
    z: float
    yaw: float
    horizon: float
    norm_x: float
    norm_y: float
    norm_z: float
    grid_coord: tuple[int, int]


@dataclass(frozen=True)
class ObjectMutation:
    """A ground-truth scene mutation applied before or during a patrol pass."""

    pass_index: int
    object_id: str
    label: str
    action: str  # "move" | "remove" | "restore"
    target_pos: tuple[float, float, float] | None
    target_rot: tuple[float, float, float] | None
    waypoint_indices: tuple[int, ...]
    description: str


@dataclass(frozen=True)
class CapturedFrame:
    """One synchronized first-person + top-down capture from AI2-THOR."""

    pass_index: int
    step_index: int
    waypoint: Waypoint
    timestamp_ms: int
    rgb: np.ndarray
    topdown_rgb: np.ndarray
    agent_pos: tuple[float, float, float]
    agent_yaw: float
    visible_object_ids: frozenset[str]
    object_bboxes: dict[str, tuple[int, int, int, int]]
    active_mutations: tuple[ObjectMutation, ...]
    is_mutated_view: bool
    event_labels: tuple[str, ...]


@dataclass(frozen=True)
class TopDownTransform:
    """Mapping from world (x, z) coordinates to square orthographic top-down pixels.

    Matches AI2-THOR's orthographic top-down camera with rotation=(90, 0, 0),
    where +x maps right (increasing column) and +z maps up (decreasing row).
    """

    world_center_x: float
    world_center_z: float
    ortho_size: float
    image_size: int

    def world_to_pixel(self, x: float, z: float) -> tuple[float, float]:
        """Project world (x, z) meters to (px, py) pixel coordinates."""
        half_span = max(float(self.ortho_size), 1e-6)
        u = ((float(x) - self.world_center_x) / half_span + 1.0) * 0.5
        v = (1.0 - (float(z) - self.world_center_z) / half_span) * 0.5
        return (u * self.image_size, v * self.image_size)


@dataclass(frozen=True)
class SceneCapture:
    """Complete multi-pass patrol capture plus reachable-grid navigation metadata."""

    scene_name: str
    bounds: dict[str, float]
    waypoints: tuple[Waypoint, ...]
    reachable_positions: tuple[tuple[float, float, float], ...]
    grid_step: float
    topdown_transform: TopDownTransform
    mutations: tuple[ObjectMutation, ...]
    frames_by_pass: dict[int, tuple[CapturedFrame, ...]]
    base_ts_ms: int
    recall_targets: tuple[str, ...]
    object_labels: dict[str, str]


@dataclass(frozen=True)
class PatrolStepResult:
    """Per-step novelty-gating output on a post-baseline patrol pass."""

    pass_index: int
    step_index: int
    waypoint: Waypoint
    timestamp_ms: int
    novelty: float
    threshold: float
    predicted_change: bool
    ground_truth_change: bool
    vlm_called: bool
    retrieval_latency_ms: float
    query_stats: dict[str, Any]
    matched_state_id: str | None
    matched_pass_index: int | None
    matched_step_index: int | None
    event_labels: tuple[str, ...]


@dataclass(frozen=True)
class PatrolBenchmarkResult:
    """Aggregated novelty-gating and VLM-savings metrics across patrol passes."""

    threshold: float
    baseline_vlm_calls: int
    loci_vlm_calls: int
    vlm_calls_saved_pct: float
    total_mutated_pass_steps: int
    step_tp: int
    step_fp: int
    step_tn: int
    step_fn: int
    step_precision: float
    step_recall: float
    step_f1: float
    event_tp: int
    event_fp: int
    event_fn: int
    event_precision: float
    event_recall: float
    event_f1: float
    event_details: list[dict[str, Any]]
    mean_latency_ms: float
    p95_latency_ms: float
    stored_world_states: int
    frame_states: int
    patch_states: int
    mean_candidates: float
    mean_hilbert_ids: float
    max_unchanged_novelty: float
    min_mutated_novelty: float
    novelty_margin: float
    per_pass: dict[str, dict[str, Any]]
    steps: list[PatrolStepResult]


@dataclass(frozen=True)
class RecallQueryCase:
    """A zero-cheat visual query case for evaluating 4D spatial recall."""

    object_id: str
    label: str
    query_rgb: np.ndarray
    true_waypoint_indices: tuple[int, ...]
    last_seen_pass_index: int
    last_seen_step_index: int
    last_seen_ts_ms: int
    start_waypoint_index: int


@dataclass(frozen=True)
class RecallTrialResult:
    """Per-object navigation comparison: LOCI 4D recall vs blind room sweep."""

    label: str
    object_id: str
    start_waypoint_index: int
    predicted_waypoint_index: int
    true_waypoint_indices: tuple[int, ...]
    loci_hit: bool
    loci_steps: int
    loci_distance_m: float
    loci_path_xz: list[tuple[float, float]]
    loci_latency_ms: float
    blind_hit: bool
    blind_steps: int
    blind_distance_m: float
    blind_path_xz: list[tuple[float, float]]
    steps_saved_pct: float
    distance_saved_pct: float


@dataclass(frozen=True)
class RecallBenchmarkResult:
    """Aggregated 4D visual recall performance across all queried objects."""

    num_trials: int
    loci_hit_rate_pct: float
    blind_hit_rate_pct: float
    mean_loci_steps: float
    mean_blind_steps: float
    steps_saved_pct: float
    mean_loci_distance_m: float
    mean_blind_distance_m: float
    distance_saved_pct: float
    mean_latency_ms: float
    p95_latency_ms: float
    trials: list[RecallTrialResult]
