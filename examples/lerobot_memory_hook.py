#!/usr/bin/env python3
"""LeRobot / PyTorch episode-memory hook: tensors in, novelty + recall out.

Accepts torch tensors or NumPy arrays from a policy loop. Runs standalone
when ``torch`` / ``lerobot`` are not installed::

    python examples/lerobot_memory_hook.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np

from loci import Loci, NoveltyResult

WORLD_BOUNDS = ((-2.0, 2.0), (-2.0, 2.0), (0.0, 1.5))
DEFAULT_RADIUS_M = 0.25


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)


class LeRobotMemoryHook:
    """Episode memory for a LeRobot policy loop.

    Typical use::

        hook = LeRobotMemoryHook(vector_size=obs_dim)
        for step in episode:
            novelty = hook.on_policy_step(
                step.observation.state[:3],
                step.observation.environment_state,
            )
            if novelty.is_novel:
                ...  # explore / request a heavier perception pass
    """

    def __init__(
        self,
        vector_size: int,
        *,
        radius_m: float = DEFAULT_RADIUS_M,
        novelty_threshold: float = 0.5,
    ) -> None:
        self.memory = Loci(
            vector_size=vector_size,
            world_bounds=WORLD_BOUNDS,
            radius=radius_m,
            novelty_threshold=novelty_threshold,
        )
        self.vector_size = vector_size

    def on_policy_step(
        self,
        xyz: Any,
        embedding: Any,
        t_ms: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> NoveltyResult:
        position = _to_numpy(xyz).reshape(-1)
        vector = _to_numpy(embedding).reshape(-1)
        if vector.size != self.vector_size:
            raise ValueError(f"embedding dim {vector.size} != {self.vector_size}")
        pose = (float(position[0]), float(position[1]), float(position[2]))
        result = self.memory.novelty(pose, t=t_ms, embedding=vector)
        self.memory.observe(pose, t=t_ms, embedding=vector, metadata=metadata)
        return result

    def recall_episode(
        self,
        xyz: Any | None = None,
        embedding: Any | None = None,
        limit: int = 8,
    ) -> list[Any]:
        pose = None if xyz is None else tuple(float(v) for v in _to_numpy(xyz).reshape(-1)[:3])
        vector = None if embedding is None else _to_numpy(embedding).reshape(-1)
        return self.memory.recall(pose, embedding=vector, limit=limit)


def _maybe_torch_vector(values: np.ndarray) -> Any:
    try:
        import torch
    except ImportError:
        return values
    return torch.as_tensor(values, dtype=torch.float32)


def run_dry_run(steps: int = 6) -> list[float]:
    dim = 8
    hook = LeRobotMemoryHook(vector_size=dim)
    scores: list[float] = []
    print("LeRobot LOCI memory hook  |  dry-run (torch / lerobot optional)")
    for i in range(steps):
        xyz = np.array([-0.6 + 0.2 * i, 0.1, 0.25], dtype=np.float64)
        embedding = np.zeros(dim, dtype=np.float64)
        embedding[i % dim] = 1.0
        if i == steps - 1:
            xyz = np.array([-0.6, 0.1, 0.25], dtype=np.float64)
            embedding = np.zeros(dim, dtype=np.float64)
            embedding[0] = 1.0
        result = hook.on_policy_step(
            _maybe_torch_vector(xyz),
            _maybe_torch_vector(embedding),
            t_ms=1_700_000_000_000 + i * 50,
            metadata={"step": i},
        )
        scores.append(result.score)
        print(
            f"  step={i}  novelty={result.score:.3f}  {result.latency_ms:.3f} ms  "
            f"novel={result.is_novel}"
        )
    hits = hook.recall_episode(xyz=np.array([-0.6, 0.1, 0.25]), limit=4)
    print(f"  recall near episode start: {len(hits)} state(s)")
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Run without LeRobot.")
    args = parser.parse_args(argv)
    if not args.dry_run:
        try:
            import lerobot as _lerobot  # noqa: F401
        except ImportError:
            print("lerobot is not installed; running standalone dry-run.", file=sys.stderr)
        else:
            print(
                "lerobot is installed; this example still runs the standalone hook dry-run. "
                "Call LeRobotMemoryHook.on_policy_step(...) from your policy loop "
                "for a live integration.",
                file=sys.stderr,
            )
    run_dry_run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
