#!/usr/bin/env python3
"""Observe RGB frames and recall by text with loci[vision].

Default path uses SigLIP (``pip install "loci-stdb[vision]"``). Pass
``--stub`` to run the same 4D loop with a deterministic colour encoder and
no model downloads.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from loci import Loci
from loci.encoders.base import BaseVisualEncoder, l2_normalize


class ColorStubEncoder(BaseVisualEncoder):
    """Tiny open-vocabulary stand-in: RGB mean plus a hashed text cue."""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim
        self._name = "stub:color"

    def encode_image(self, image: Any) -> np.ndarray:
        array = np.asarray(image, dtype=np.float32)
        if array.ndim == 3:
            mean = array.reshape(-1, array.shape[-1]).mean(axis=0)
        else:
            mean = np.asarray([float(array.mean())], dtype=np.float32)
        padded = np.zeros(self._dim, dtype=np.float32)
        padded[: min(3, self._dim)] = mean[: min(3, self._dim)] / 255.0
        return l2_normalize(padded)

    def encode_text(self, text: str) -> np.ndarray:
        key = text.strip().lower()
        palette = {
            "mug": np.array([0.8, 0.1, 0.1], dtype=np.float32),
            "keys": np.array([0.7, 0.7, 0.2], dtype=np.float32),
            "glasses": np.array([0.2, 0.3, 0.8], dtype=np.float32),
        }
        rgb = palette.get(key, np.array([0.3, 0.3, 0.3], dtype=np.float32))
        padded = np.zeros(self._dim, dtype=np.float32)
        padded[:3] = rgb
        return l2_normalize(padded)


def _solid(color: tuple[int, int, int], size: int = 32) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stub", action="store_true", help="use the download-free colour encoder")
    args = parser.parse_args()

    if args.stub:
        encoder: Any = ColorStubEncoder()
    else:
        from loci.encoders import SigLIPEncoder

        encoder = SigLIPEncoder()

    memory = Loci(encoder=encoder)
    memory.observe_image((0.22, 0.30, 0.45), _solid((210, 30, 30)), metadata={"label": "mug"})
    memory.observe_image((0.74, 0.62, 0.45), _solid((180, 180, 40)), metadata={"label": "keys"})
    hits = memory.recall_text("keys", limit=1)
    hit = hits[0]
    print(
        f"recall_text('keys') -> ({hit.x:.2f}, {hit.y:.2f}, {hit.z:.2f}) "
        f"t={hit.timestamp_ms} label={hit.metadata.get('label')}"
    )


if __name__ == "__main__":
    main()
