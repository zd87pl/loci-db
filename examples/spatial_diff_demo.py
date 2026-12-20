#!/usr/bin/env python3
"""Spatial diff demo — ``git diff`` for physical space.

Runs fully in-process with ``LocalLociClient`` and deterministic embeddings
(zero external services).

Usage:
    python examples/spatial_diff_demo.py
    python examples/spatial_diff_demo.py --json
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from loci import LocalLociClient, WorldState

VECTOR_DIM = 64
RESOLUTION = 4  # 16^3 = 4,096 3D Hilbert cells
THRESHOLD = 0.1

T1 = 1_700_000_000_000
T2 = T1 + 10_000
T3 = T2 + 10_000

STATION_A = (0.15, 0.25, 0.45)
STATION_B = (0.75, 0.35, 0.45)

STATIC_LOCI: dict[str, tuple[float, float, float]] = {
    "desk": (0.20, 0.20, 0.30),
    "chair": (0.25, 0.45, 0.30),
    "shelf": (0.80, 0.80, 0.60),
    "plant": (0.85, 0.20, 0.35),
    "toolbox": (0.55, 0.80, 0.25),
}

WEST_ZONE: dict[str, float] = {
    "x_min": 0.0,
    "x_max": 0.5,
    "y_min": 0.0,
    "y_max": 0.6,
    "z_min": 0.0,
    "z_max": 1.0,
}


def _unit_vec(rng: np.random.Generator, dim: int = VECTOR_DIM) -> np.ndarray:
    vec = rng.normal(size=dim)
    return vec / np.linalg.norm(vec)


def _jitter(vec: np.ndarray, rng: np.random.Generator, sigma: float = 0.01) -> list[float]:
    noisy = vec + rng.normal(scale=sigma, size=vec.shape)
    return (noisy / np.linalg.norm(noisy)).tolist()


def _make_state(
    pos: tuple[float, float, float],
    timestamp_ms: int,
    vector: list[float],
    label: str,
) -> WorldState:
    return WorldState(
        x=pos[0],
        y=pos[1],
        z=pos[2],
        timestamp_ms=timestamp_ms,
        vector=vector,
        scene_id="room",
        metadata={"label": label},
    )


def build_scene() -> LocalLociClient:
    """Populate a deterministic room across three timestamps (T1, T2, T3)."""
    rng = np.random.default_rng(42)
    client = LocalLociClient(
        epoch_size_ms=5_000,
        spatial_resolution=RESOLUTION,
        vector_size=VECTOR_DIM,
    )

    embeddings = {name: _unit_vec(rng) for name in (*STATIC_LOCI, "mug")}
    toolbox_opened = _unit_vec(rng)

    states: list[WorldState] = []

    # t1: baseline room with the mug at station A
    for name, pos in STATIC_LOCI.items():
        states.append(_make_state(pos, T1, embeddings[name].tolist(), name))
    states.append(_make_state(STATION_A, T1, embeddings["mug"].tolist(), "mug"))

    # t2: static loci keep tiny sensor noise (< threshold); mug moves A -> B
    for name, pos in STATIC_LOCI.items():
        states.append(_make_state(pos, T2, _jitter(embeddings[name], rng), name))
    states.append(_make_state(STATION_B, T2, _jitter(embeddings["mug"], rng), "mug"))

    # t3: toolbox changes in place (~); everything else remains stable
    for name, pos in STATIC_LOCI.items():
        if name == "toolbox":
            states.append(_make_state(pos, T3, toolbox_opened.tolist(), "toolbox (open)"))
        else:
            states.append(_make_state(pos, T3, _jitter(embeddings[name], rng), name))
    states.append(_make_state(STATION_B, T3, _jitter(embeddings["mug"], rng), "mug"))

    client.insert_batch(states)
    return client


def main() -> None:
    parser = argparse.ArgumentParser(description="Spatial diff demo (in-process, deterministic).")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON using SpatialDiffResult.to_dict().",
    )
    args = parser.parse_args()

    client = build_scene()

    move_diff = client.diff(T1, T2, threshold=THRESHOLD)
    region_diff = client.diff(T1, T2, threshold=THRESHOLD, region=WEST_ZONE)
    inplace_diff = client.diff(T2, T3, threshold=THRESHOLD)

    if args.json:
        payload: dict[str, Any] = {
            "moved_object": move_diff.to_dict(),
            "region_scoped": region_diff.to_dict(),
            "in_place_change": inplace_diff.to_dict(),
        }
        print(json.dumps(payload, indent=2))
        return

    print("1) Mug moved from station A to station B (t1 -> t2, full room):")
    print(move_diff.format())
    print(f"Latency: {move_diff.summary.elapsed_ms:.3f} ms\n")

    print("2) Same window scoped to west zone x:[0.0, 0.5] y:[0.0, 0.6] z:[0.0, 1.0]:")
    print(region_diff.format())
    print(f"Latency: {region_diff.summary.elapsed_ms:.3f} ms\n")

    print("3) In-place change at toolbox (t2 -> t3):")
    print(inplace_diff.format())
    print(f"Latency: {inplace_diff.summary.elapsed_ms:.3f} ms")


if __name__ == "__main__":
    main()
