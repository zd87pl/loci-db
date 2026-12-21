"""Optional visual encoders for ``loci[vision]``.

Importing this package does not import torch, timm, OpenCLIP, transformers,
or ONNX Runtime. Those libraries load on first encoder construction and
raise an actionable ``ImportError`` naming the matching extra.
"""

from loci.encoders.base import BaseVisualEncoder, VisualEncoder, as_embedding_list, l2_normalize
from loci.encoders.dinov2 import DEFAULT_DINOV2_MODEL, DINOv2Encoder
from loci.encoders.images import load_rgb_hwc
from loci.encoders.memory import (
    observe_anchor_image,
    observe_gate_image,
    observe_image,
    recall_text,
    world_state_from_image,
)
from loci.encoders.onnx import OnnxEncoder
from loci.encoders.siglip import OpenCLIPEncoder, SigLIPEncoder

__all__ = [
    "DEFAULT_DINOV2_MODEL",
    "BaseVisualEncoder",
    "DINOv2Encoder",
    "OnnxEncoder",
    "OpenCLIPEncoder",
    "SigLIPEncoder",
    "VisualEncoder",
    "as_embedding_list",
    "l2_normalize",
    "load_rgb_hwc",
    "observe_anchor_image",
    "observe_gate_image",
    "observe_image",
    "recall_text",
    "world_state_from_image",
]
