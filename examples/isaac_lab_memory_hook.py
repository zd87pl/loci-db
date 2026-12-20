#!/usr/bin/env python3
"""Drop-in Isaac Lab hook: feed env-step poses into LOCI observe / novelty / recall.

Use this inside an Isaac Lab environment after each ``step`` to score
curiosity / novelty for navigation. Isaac Sim is not required for the
standalone dry-run::

    python examples/isaac_lab_memory_hook.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np

from loci import Loci, NoveltyResult

WORLD_BOUNDS = ((-5.0, 5.0), (-5.0, 5.0), (0.0, 2.5))
DEFAULT_RADIUS_M = 0.40


class IsaacLabMemoryHook:
    """Call :meth:`on_step` from an Isaac Lab env loop.

    ``root_pos_w`` is the robot (or object) world position ``(x, y, z)`` in
    metres. ``observation`` is any 1-D embedding: proprioception, a camera
    encoder vector, or a compact state slice.
    """

    def __init__(
        self,
        vector_size: int,
        *,
        radius_m: float = DEFAULT_RADIUS_M,
        world_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
        | None = WORLD_BOUNDS,
        novelty_threshold: float = 0.5,
    ) -> None:
        self.memory = Loci(
            vector_size=vector_size,
            world_bounds=world_bounds,
            radius=radius_m,
            novelty_threshold=novelty_threshold,
        )

    def on_step(
        self,
        root_pos_w: Any,
        observation: Any,
        t_ms: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> NoveltyResult:
        xyz = _as_xyz(root_pos_w)
        result = self.memory.novelty(xyz, t=t_ms, embedding=observation)
        self.memory.observe(xyz, t=t_ms, embedding=observation, metadata=metadata)
        return result

    def recall_near(self, xyz: Any, radius_m: float | None = None, limit: int = 5) -> list[Any]:
        return self.memory.recall(_as_xyz(xyz), radius=radius_m, limit=limit)


def _as_xyz(value: Any) -> tuple[float, float, float]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size < 3:
        raise ValueError(f"expected at least 3 position values, got shape {array.shape}")
    return (float(array[0]), float(array[1]), float(array[2]))


def run_dry_run(steps: int = 8) -> list[float]:
    """Simulate an Isaac Lab rollout with NumPy poses and observations."""
    dim = 16
    hook = IsaacLabMemoryHook(vector_size=dim)
    scores: list[float] = []
    print("Isaac Lab LOCI memory hook  |  dry-run (Isaac Sim not required)")
    rng = np.random.default_rng(0)
    for i in range(steps):
        # First half explores; second half revisits the start pose.
        if i < steps // 2:
            pos = np.array([-1.5 + 0.4 * i, 0.2, 0.35], dtype=np.float64)
            obs = rng.normal(size=dim)
        else:
            pos = np.array([-1.5, 0.2, 0.35], dtype=np.float64)
            obs = np.zeros(dim)
            obs[0] = 1.0
            if i == steps // 2:
                hook.memory.observe(
                    (-1.5, 0.2, 0.35),
                    t=1_700_000_000_000,
                    embedding=obs,
                    metadata={"label": "start"},
                )
        obs = obs / max(float(np.linalg.norm(obs)), 1e-9)
        t_ms = 1_700_000_000_000 + i * 100
        result = hook.on_step(pos, obs, t_ms=t_ms, metadata={"step": i})
        scores.append(result.score)
        flag = "NOVEL" if result.is_novel else "familiar"
        print(f"  step={i}  novelty={result.score:.3f}  {result.latency_ms:.3f} ms  {flag}")
    hits = hook.recall_near((-1.5, 0.2, 0.35), radius_m=0.4, limit=3)
    print(f"  recall near start: {len(hits)} state(s)")
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Run without Isaac Sim.")
    args = parser.parse_args(argv)
    if not args.dry_run:
        try:
            import isaaclab as _isaaclab  # noqa: F401
        except ImportError:
            print("Isaac Lab is not installed; running standalone dry-run.", file=sys.stderr)
        else:
            print(
                "Isaac Lab is installed; this example still runs the standalone hook dry-run. "
                "Call IsaacLabMemoryHook.on_step(...) from your env loop for a live integration.",
                file=sys.stderr,
            )
    run_dry_run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
