"""Deterministic offline image descriptor and optional ``loci[vision]`` encoders.

The default path reuses the 96-d NumPy descriptor from
``examples/mujoco_benchmark/embeddings.py`` so the node runs with zero model
downloads. DINOv2 / SigLIP / ONNX stay optional and are imported lazily.
"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from loci.encoders.base import BaseVisualEncoder, l2_normalize
from loci.encoders.images import load_rgb_hwc

OFFLINE_ENCODER_NAME = "offline"
VISION_ENCODER_NAMES = ("dinov2", "siglip", "openclip", "onnx")


@lru_cache(maxsize=1)
def _mujoco_embeddings() -> ModuleType:
    """Load the MuJoCo descriptor module without importing the MuJoCo env."""
    path = Path(__file__).resolve().parent.parent / "mujoco_benchmark" / "embeddings.py"
    spec = importlib.util.spec_from_file_location("_loci_ros2_mujoco_embeddings", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load offline descriptor from {path}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks up cls.__module__ in sys.modules during class creation.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def offline_embedding_dim() -> int:
    """Dimensionality of the download-free visual descriptor."""
    return int(_mujoco_embeddings().EMBEDDING_DIM)


class OfflineDescriptorEncoder(BaseVisualEncoder):
    """Wrap the MuJoCo 96-d RGB descriptor as a :class:`VisualEncoder`."""

    def __init__(self) -> None:
        self._dim = offline_embedding_dim()
        self._name = "offline:mujoco-descriptor"

    def encode_image(self, image: Any) -> np.ndarray:
        rgb = load_rgb_hwc(image)
        vector = _mujoco_embeddings().extract_visual_embedding(rgb)
        return l2_normalize(vector)


def make_encoder(
    kind: str = OFFLINE_ENCODER_NAME,
    *,
    onnx_path: str | Path | None = None,
) -> BaseVisualEncoder:
    """Build the default offline encoder or an optional ``loci[vision]`` encoder.

    Args:
        kind: ``offline`` (default), ``dinov2``, ``siglip`` / ``openclip``, or ``onnx``.
        onnx_path: Required when *kind* is ``onnx``.
    """
    name = kind.strip().lower()
    if name in {OFFLINE_ENCODER_NAME, "descriptor", "default", ""}:
        return OfflineDescriptorEncoder()
    if name == "dinov2":
        from loci.encoders.dinov2 import DINOv2Encoder

        return DINOv2Encoder()
    if name in {"siglip", "clip", "openclip"}:
        from loci.encoders.siglip import SigLIPEncoder

        return SigLIPEncoder()
    if name == "onnx":
        if onnx_path is None:
            raise ValueError("onnx encoder requires onnx_path")
        from loci.encoders.onnx import OnnxEncoder

        return OnnxEncoder(onnx_path)
    supported = ", ".join((OFFLINE_ENCODER_NAME, *VISION_ENCODER_NAMES))
    raise ValueError(f"unknown encoder {kind!r}; expected one of: {supported}")
