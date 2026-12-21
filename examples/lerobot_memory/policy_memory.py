#!/usr/bin/env python3
"""Policy-memory example: load LeRobot-shaped frames into LOCI and query them.

Default path uses a tiny synthetic fixture (no downloads, no ``lerobot``).
Pass ``--dataset lerobot/pusht`` after installing ``loci-stdb[lerobot]`` to
index a public Hub dataset.

    python examples/lerobot_memory/policy_memory.py
    python -m examples.lerobot_memory.policy_memory --dataset lerobot/pusht --episodes 0 1 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.lerobot_memory.embeddings import DESCRIPTOR_DIM  # noqa: E402
from examples.lerobot_memory.fixture import build_synthetic_dataset  # noqa: E402
from examples.lerobot_memory.loader import (  # noqa: E402
    load_world_states,
    open_lerobot_dataset,
)
from loci import LocalLociClient  # noqa: E402
from loci.schema import WorldState  # noqa: E402


def _split_memory_and_holdout(
    states: list[WorldState],
) -> tuple[list[WorldState], list[WorldState]]:
    """Hold out the last episode so queries cannot retrieve the query frame itself."""
    if not states:
        return [], []
    last_scene = states[-1].scene_id
    memory = [state for state in states if state.scene_id != last_scene]
    holdout = [state for state in states if state.scene_id == last_scene]
    if not memory:
        # Single-episode dataset: store the first half, query the second.
        mid = max(1, len(states) // 2)
        return states[:mid], states[mid:]
    return memory, holdout


def _probe_frames(holdout: list[WorldState], limit: int) -> list[WorldState]:
    if not holdout:
        return []
    if len(holdout) <= limit:
        return list(holdout)
    if limit <= 1:
        return [holdout[0]]
    last = len(holdout) - 1
    indexes = sorted({round(i * last / (limit - 1)) for i in range(limit)})
    return [holdout[i] for i in indexes]


def _print_match(rank: int, state: WorldState, score: float) -> None:
    episode = state.metadata.get("episode_index", state.scene_id)
    frame = state.metadata.get("frame_index", "?")
    print(
        f"    {rank}. episode={episode}  t={state.timestamp_ms} ms  "
        f"frame={frame}  score={score:.3f}  "
        f"xyz=({state.x:.2f}, {state.y:.2f}, {state.z:.2f})  scene={state.scene_id}"
    )


def _resolve_encoder(name: str) -> tuple[Any | None, int]:
    if name == "offline":
        return None, DESCRIPTOR_DIM
    if name == "dinov2":
        from loci.encoders import DINOv2Encoder

        encoder = DINOv2Encoder()
        return encoder, int(encoder.dim)
    if name == "siglip":
        from loci.encoders import SigLIPEncoder

        encoder = SigLIPEncoder()
        return encoder, int(encoder.dim)
    raise ValueError(f"unknown encoder {name!r}")


def run_policy_memory(
    *,
    dataset: Any,
    encoder_name: str = "offline",
    query_limit: int = 3,
    probe_count: int = 3,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Insert dataset frames and query held-out observations. Returns a summary dict."""
    encoder, vector_size = _resolve_encoder(encoder_name)
    states = load_world_states(
        dataset,
        encoder=encoder,
        vector_size=vector_size,
        max_frames=max_frames,
    )
    memory_states, holdout = _split_memory_and_holdout(states)
    if not memory_states or not holdout:
        raise RuntimeError("need at least one memory frame and one held-out frame")

    client = LocalLociClient(
        epoch_size_ms=5000,
        spatial_resolution=4,
        vector_size=vector_size,
        decay_lambda=0.0,
    )
    ids = client.insert_batch(memory_states)
    print(
        f"Inserted {len(ids)} frames from "
        f"{len({s.scene_id for s in memory_states})} episode(s) "
        f"via LocalLociClient.insert_batch"
    )

    probes = _probe_frames(holdout, probe_count)
    summaries: list[dict[str, Any]] = []
    print(f"Querying {len(probes)} held-out frame(s) with query_scored + predict_and_retrieve")

    for probe in probes:
        print(
            f"\nHeld-out episode={probe.metadata.get('episode_index')}  "
            f"frame={probe.metadata.get('frame_index')}  t={probe.timestamp_ms} ms  "
            f"xyz=({probe.x:.2f}, {probe.y:.2f}, {probe.z:.2f})"
        )
        scored = client.query_scored(vector=probe.vector, limit=query_limit)
        print("  query_scored top matches:")
        if not scored:
            print("    (no matches)")
        for rank, hit in enumerate(scored, start=1):
            _print_match(rank, hit.state, hit.score)

        prediction = client.predict_and_retrieve(
            context_vector=probe.vector,
            predictor_fn=lambda vector: list(vector),
            future_horizon_ms=1000,
            current_position=(probe.x, probe.y, probe.z),
            current_timestamp_ms=probe.timestamp_ms,
            spatial_search_radius=0.5,
            limit=query_limit,
        )
        novelty = float(prediction.prediction_novelty)
        print(f"  predict_and_retrieve novelty={novelty:.3f}")
        print("  predicted-situation matches:")
        if not prediction.results:
            print("    (no matches)")
        for rank, hit in enumerate(prediction.results, start=1):
            # predict_and_retrieve returns WorldState; reuse query_scored score when possible.
            score = next((item.score for item in scored if item.state.id == hit.id), float("nan"))
            _print_match(rank, hit, score)

        summaries.append(
            {
                "episode_index": probe.metadata.get("episode_index"),
                "frame_index": probe.metadata.get("frame_index"),
                "timestamp_ms": probe.timestamp_ms,
                "novelty": novelty,
                "top_matches": [
                    {
                        "episode_index": hit.state.metadata.get("episode_index"),
                        "timestamp_ms": hit.state.timestamp_ms,
                        "score": hit.score,
                        "scene_id": hit.state.scene_id,
                    }
                    for hit in scored
                ],
            }
        )

    # Replay one stored episode through causal scene_id links.
    traj = client.get_trajectory(ids[0], steps_back=0, steps_forward=max(len(memory_states), 1))
    print(
        f"\nget_trajectory replay of {memory_states[0].scene_id}: "
        f"{len(traj)} state(s), "
        f"t={traj[0].timestamp_ms}..{traj[-1].timestamp_ms} ms"
        if traj
        else "\nget_trajectory returned no states"
    )
    return {
        "inserted": len(ids),
        "holdout": len(holdout),
        "probes": summaries,
        "trajectory_len": len(traj),
    }


def _load_dataset(args: argparse.Namespace) -> Any:
    if args.dataset:
        print(f"Opening LeRobot dataset {args.dataset!r} (requires optional lerobot)")
        episodes = args.episodes if args.episodes else None
        return open_lerobot_dataset(args.dataset, episodes=episodes, root=args.root)
    print("Using synthetic LeRobot-shaped fixture (offline, no downloads)")
    return build_synthetic_dataset()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="",
        help="Hub repo id or local LeRobot dataset path. Empty = synthetic fixture.",
    )
    parser.add_argument(
        "--episodes",
        nargs="*",
        type=int,
        default=None,
        help="Episode indices to load from a real LeRobot dataset.",
    )
    parser.add_argument("--root", default=None, help="Optional local LeRobot dataset root.")
    parser.add_argument(
        "--encoder",
        choices=("offline", "dinov2", "siglip"),
        default="offline",
        help="offline = deterministic descriptor; dinov2/siglip need loci[vision].",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Cap frames loaded.")
    parser.add_argument("--probes", type=int, default=3, help="Held-out frames to query.")
    parser.add_argument("--limit", type=int, default=3, help="Top matches to print.")
    args = parser.parse_args(argv)

    dataset = _load_dataset(args)
    run_policy_memory(
        dataset=dataset,
        encoder_name=args.encoder,
        query_limit=args.limit,
        probe_count=args.probes,
        max_frames=args.max_frames,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
