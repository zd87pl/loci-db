#!/usr/bin/env python3
"""60-second local quickstart: 4D memory, a moved object, novelty in <1 ms.

Zero extra services. From a clone: ``pip install -e . && python examples/quickstart_60s.py``
"""

from __future__ import annotations

import time

import numpy as np

from loci import Loci

DIM = 16
ROOM = ((0.0, 5.0), (0.0, 4.0), (0.0, 2.5))  # metres
T0 = 1_700_000_000_000


def embed(index: int) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float64)
    vector[index] = 1.0
    return vector


def main() -> None:
    started = time.perf_counter()
    memory = Loci(vector_size=DIM, world_bounds=ROOM, radius=0.40)
    stations = (
        ("dock", (0.6, 0.5, 0.20), 0),
        ("bench", (2.1, 0.8, 0.90), 1),
        ("shelf", (3.8, 3.2, 1.40), 2),
        ("mug", (2.2, 0.9, 0.85), 3),
    )

    print("LOCI 60-second quickstart  |  in-process, no Docker / Qdrant / GPU")
    print("Act 1  explore stations")
    for name, xyz, idx in stations:
        memory.observe(xyz, t=T0, embedding=embed(idx), metadata={"label": name})
        print(f"  observe {name:<5} @ {xyz}")

    print("Act 2  mug moves bench → shelf")
    mug_now = (3.70, 3.10, 1.35)
    t1 = T0 + 10_000

    print("Act 3  novelty + recall")
    for _ in range(8):  # warmup so the timed call is the steady-state path
        memory.novelty((2.1, 0.8, 0.90), t=t1, embedding=embed(1))
    familiar = memory.novelty((2.1, 0.8, 0.90), t=t1, embedding=embed(1))
    moved = memory.novelty(mug_now, t=t1, embedding=embed(3))
    print(
        f"  bench familiar   novelty={familiar.score:.2f}  "
        f"{familiar.latency_ms:.3f} ms  novel={familiar.is_novel}"
    )
    print(
        f"  mug at shelf     novelty={moved.score:.2f}  "
        f"{moved.latency_ms:.3f} ms  novel={moved.is_novel}"
    )
    remembered = memory.recall(embedding=embed(3), limit=1)
    if remembered:
        hit = remembered[0]
        where = hit.metadata.get("xyz_world", (hit.x, hit.y, hit.z))
        print(f"  recall mug last seen at {tuple(round(float(c), 2) for c in where)}")
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(f"Done in {elapsed_ms:.2f} ms.")


if __name__ == "__main__":
    main()
