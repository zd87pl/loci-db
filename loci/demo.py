"""Zero-dependency 60-second local demo for LOCI.

Runs a deterministic two-pass room-patrol scenario entirely in memory via
:class:`~loci.local_client.LocalLociClient` — no Docker, Qdrant, API keys,
network calls, or model downloads required.

Usage:
    loci demo
    loci demo --json
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any

from loci.local_client import LocalLociClient
from loci.schema import WorldState

_VECTOR_DIM = 16
_SCENE_ID = "room"
_EPOCH_SIZE_MS = 5000
_PASS_INTERVAL_MS = 10_000
_NOVELTY_RADIUS = 0.25
_POSITION_TOL = 1e-6

_DESK_BOUNDS: dict[str, float] = {
    "x_min": 0.0,
    "x_max": 0.5,
    "y_min": 0.0,
    "y_max": 0.5,
    "z_min": 0.0,
    "z_max": 1.0,
}

# Unit vector with equal projection on every orthogonal basis axis so spatial
# bounding-box queries return all matching objects without embedding bias.
_UNIFORM_QUERY: list[float] = [1.0 / math.sqrt(_VECTOR_DIM)] * _VECTOR_DIM


@dataclass(frozen=True)
class _Observation:
    label: str
    position: tuple[float, float, float]
    vector_index: int


_BASELINE_OBSERVATIONS: tuple[_Observation, ...] = (
    _Observation("desk_chair", (0.18, 0.20, 0.40), 0),
    _Observation("mug", (0.22, 0.30, 0.45), 1),
    _Observation("laptop", (0.34, 0.24, 0.50), 2),
    _Observation("backpack", (0.70, 0.22, 0.35), 3),
    _Observation("plant", (0.82, 0.80, 0.55), 4),
    _Observation("box", (0.20, 0.78, 0.30), 5),
)

_FOLLOWUP_OBSERVATIONS: tuple[_Observation, ...] = (
    _Observation("desk_chair", (0.18, 0.20, 0.40), 0),
    _Observation("mug", (0.74, 0.62, 0.45), 1),
    _Observation("laptop", (0.34, 0.24, 0.50), 2),
    _Observation("backpack", (0.70, 0.22, 0.35), 3),
    _Observation("plant", (0.82, 0.80, 0.55), 4),
    _Observation("box", (0.20, 0.78, 0.30), 5),
    _Observation("red_toolbox", (0.30, 0.35, 0.45), 6),
)


def _basis_vector(index: int) -> list[float]:
    """Return the deterministic unit basis vector for *index*."""
    return [1.0 if i == index else 0.0 for i in range(_VECTOR_DIM)]


def _to_world_state(obs: _Observation, timestamp_ms: int) -> WorldState:
    x, y, z = obs.position
    return WorldState(
        x=x,
        y=y,
        z=z,
        timestamp_ms=timestamp_ms,
        vector=_basis_vector(obs.vector_index),
        scene_id=_SCENE_ID,
        scale_level="patch",
        confidence=1.0,
        metadata={"label": obs.label},
    )


def _positions_equal(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> bool:
    return all(abs(ca - cb) <= _POSITION_TOL for ca, cb in zip(a, b, strict=True))


def _format_pos(pos: list[float] | tuple[float, float, float]) -> str:
    return f"({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})"


def _compute_diff(
    baseline: list[WorldState],
    followup: list[WorldState],
) -> dict[str, Any]:
    """Compute unchanged, moved, and added objects between two passes."""
    base_by_label = {str(s.metadata["label"]): (s.x, s.y, s.z) for s in baseline}
    follow_by_label = {str(s.metadata["label"]): (s.x, s.y, s.z) for s in followup}

    unchanged: list[str] = []
    moved: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []

    for label in sorted(follow_by_label):
        new_pos = follow_by_label[label]
        if label not in base_by_label:
            added.append({"object": label, "position": list(new_pos)})
        elif _positions_equal(base_by_label[label], new_pos):
            unchanged.append(label)
        else:
            moved.append(
                {
                    "object": label,
                    "from": list(base_by_label[label]),
                    "to": list(new_pos),
                }
            )

    return {
        "unchanged": unchanged,
        "moved": moved,
        "added": added,
    }


def _score_observation_novelty(
    client: LocalLociClient,
    obs: _Observation,
    *,
    baseline_ts: int,
    current_ts: int,
) -> float:
    """Score *obs* against baseline memory before inserting the follow-up pass."""
    vec = _basis_vector(obs.vector_index)
    res = client.predict_and_retrieve(
        context_vector=vec,
        predictor_fn=lambda v: v,
        current_position=obs.position,
        current_timestamp_ms=current_ts,
        spatial_search_radius=_NOVELTY_RADIUS,
        limit=5,
        return_prediction=True,
        search_time_window_ms=(baseline_ts, baseline_ts),
    )
    if isinstance(res, list):
        raise TypeError("Expected PredictRetrieveResult when return_prediction=True")
    return round(float(res.prediction_novelty), 4)


def format_demo_report(result: dict[str, Any]) -> str:
    """Render a deterministic, plain-text terminal report for *result*."""
    sq = result["spatial_query"]
    bounds = sq["bounds"]
    sq_base = sq["baseline"]
    sq_follow = sq["followup"]
    nov = result["novelty"]
    diff = result["diff"]

    familiar = nov["familiar"]
    added_nov = nov["added"]
    moved_nov = nov["moved"]

    unchanged_list = ", ".join(diff["unchanged"])
    lines = [
        "LOCI 60-second local demo (in-memory, zero external services)",
        "",
        f"Scene: {result['scene_id']} ({_VECTOR_DIM}-d deterministic embeddings, cosine distance)",
        f"  Baseline pass  ({sq_base['label']}):   {result['baseline_count']} observations indexed",
        f"  Follow-up pass ({sq_follow['label']}): {result['followup_count']} observations indexed",
        "",
        f"4D spatial query — desk zone x:{bounds['x']} y:{bounds['y']} z:{bounds['z']}",
        (
            f"  {sq_base['label']}   ({sq_base['latency_ms']:.2f} ms): "
            + ", ".join(sq_base["objects"])
        ),
        (
            f"  {sq_follow['label']} ({sq_follow['latency_ms']:.2f} ms): "
            + ", ".join(sq_follow["objects"])
        ),
        "",
        (
            f"Predict-then-retrieve novelty (vs {sq_base['label']} baseline, "
            f"radius={nov['radius']:.2f})"
        ),
        (
            f"  {familiar['object']:<12} @{_format_pos(familiar['position'])}  "
            f"novelty={familiar['novelty']:.2f}  {familiar['status']}"
        ),
        (
            f"  {added_nov['object']:<12} @{_format_pos(added_nov['position'])}  "
            f"novelty={added_nov['novelty']:.2f}  {added_nov['status']}"
        ),
        (
            f"  {moved_nov['object']:<12} @{_format_pos(moved_nov['to'])}  "
            f"novelty={moved_nov['novelty']:.2f}  MOVED (was @{_format_pos(moved_nov['from'])})"
        ),
        "",
        f"Temporal diff ({sq_base['label']} -> {sq_follow['label']})",
        f"  UNCHANGED ({len(diff['unchanged'])}): {unchanged_list}",
    ]

    for item in diff["moved"]:
        lines.append(
            f"  MOVED     ({len(diff['moved'])}): {item['object']} "
            f"{_format_pos(item['from'])} -> {_format_pos(item['to'])}"
        )
    for item in diff["added"]:
        lines.append(
            f"  ADDED     ({len(diff['added'])}): {item['object']} {_format_pos(item['position'])}"
        )

    lines.extend(
        [
            "",
            f"Done in {result['elapsed_ms']:.2f} ms.",
            "",
            "Next steps:",
            "  1. Embed in Python: from loci import LocalLociClient, WorldState",
            "  2. Connect agents:  loci-mcp",
            "  3. Scale out:       swap LocalLociClient for LociClient (Qdrant)",
        ]
    )
    return "\n".join(lines)


def run_demo(*, as_json: bool = False) -> dict[str, Any]:
    """Execute the in-memory room-patrol demo and print its output.

    Args:
        as_json: When True, emit formatted JSON to stdout instead of the
            human-readable terminal report.

    Returns:
        Structured result dictionary containing scene metadata, query
        results, novelty scores, temporal diff, and elapsed time.
    """
    started = time.perf_counter()
    # Anchor t0 to the current wall clock so LocalLociClient's temporal decay
    # keeps scores crisp and realistic.
    t0 = int(time.time() * 1000)
    t1 = t0 + _PASS_INTERVAL_MS

    client = LocalLociClient(
        epoch_size_ms=_EPOCH_SIZE_MS,
        vector_size=_VECTOR_DIM,
        distance="cosine",
    )

    # 1. Index baseline room patrol (t=0s).
    for obs in _BASELINE_OBSERVATIONS:
        client.insert(_to_world_state(obs, t0))

    # 2. Score follow-up candidates against the baseline pass BEFORE inserting
    #    t=+10s so new or moved objects are never compared against themselves.
    followup_by_label = {obs.label: obs for obs in _FOLLOWUP_OBSERVATIONS}
    chair_obs = followup_by_label["desk_chair"]
    toolbox_obs = followup_by_label["red_toolbox"]
    mug_obs = followup_by_label["mug"]

    chair_novelty = _score_observation_novelty(client, chair_obs, baseline_ts=t0, current_ts=t1)
    toolbox_novelty = _score_observation_novelty(client, toolbox_obs, baseline_ts=t0, current_ts=t1)
    mug_novelty = _score_observation_novelty(client, mug_obs, baseline_ts=t0, current_ts=t1)

    prior_mug_hits = client.query(
        vector=_basis_vector(mug_obs.vector_index),
        time_window_ms=(t0, t0),
        limit=1,
    )
    mug_old_pos = (
        [prior_mug_hits[0].x, prior_mug_hits[0].y, prior_mug_hits[0].z]
        if prior_mug_hits
        else list(mug_obs.position)
    )

    # 3. Index follow-up room patrol (t=+10s).
    for obs in _FOLLOWUP_OBSERVATIONS:
        client.insert(_to_world_state(obs, t1))

    # 4. 4D spatiotemporal query over the desk zone at t=0s vs t=+10s.
    q0_start = time.perf_counter()
    desk_t0 = client.query_scored(
        vector=_UNIFORM_QUERY,
        spatial_bounds=_DESK_BOUNDS,
        time_window_ms=(t0, t0),
        limit=10,
    )
    q0_ms = (time.perf_counter() - q0_start) * 1000

    q1_start = time.perf_counter()
    desk_t1 = client.query_scored(
        vector=_UNIFORM_QUERY,
        spatial_bounds=_DESK_BOUNDS,
        time_window_ms=(t1, t1),
        limit=10,
    )
    q1_ms = (time.perf_counter() - q1_start) * 1000

    # 5. Compute temporal diff across the full room from stored memory.
    base_states = client.query(
        vector=_UNIFORM_QUERY,
        time_window_ms=(t0, t0),
        limit=20,
    )
    follow_states = client.query(
        vector=_UNIFORM_QUERY,
        time_window_ms=(t1, t1),
        limit=20,
    )
    diff = _compute_diff(base_states, follow_states)

    elapsed_ms = (time.perf_counter() - started) * 1000

    result: dict[str, Any] = {
        "scene_id": _SCENE_ID,
        "baseline_count": len(_BASELINE_OBSERVATIONS),
        "followup_count": len(_FOLLOWUP_OBSERVATIONS),
        "elapsed_ms": round(elapsed_ms, 2),
        "spatial_query": {
            "bounds": {
                "x": [_DESK_BOUNDS["x_min"], _DESK_BOUNDS["x_max"]],
                "y": [_DESK_BOUNDS["y_min"], _DESK_BOUNDS["y_max"]],
                "z": [_DESK_BOUNDS["z_min"], _DESK_BOUNDS["z_max"]],
            },
            "baseline": {
                "label": "t=0s",
                "objects": sorted(str(hit.state.metadata["label"]) for hit in desk_t0),
                "latency_ms": round(q0_ms, 2),
            },
            "followup": {
                "label": "t=+10s",
                "objects": sorted(str(hit.state.metadata["label"]) for hit in desk_t1),
                "latency_ms": round(q1_ms, 2),
            },
        },
        "novelty": {
            "radius": _NOVELTY_RADIUS,
            "familiar": {
                "object": chair_obs.label,
                "position": list(chair_obs.position),
                "novelty": chair_novelty,
                "status": "familiar" if chair_novelty < 0.5 else "NEW",
            },
            "added": {
                "object": toolbox_obs.label,
                "position": list(toolbox_obs.position),
                "novelty": toolbox_novelty,
                "status": "NEW" if toolbox_novelty >= 0.5 else "familiar",
            },
            "moved": {
                "object": mug_obs.label,
                "from": mug_old_pos,
                "to": list(mug_obs.position),
                "novelty": mug_novelty,
                # Matches the text report, which labels the moved mug MOVED.
                "status": "MOVED" if mug_novelty >= 0.5 else "familiar",
            },
        },
        "diff": diff,
    }

    if as_json:
        print(json.dumps(result, indent=2))
    else:
        print(format_demo_report(result))
    return result
