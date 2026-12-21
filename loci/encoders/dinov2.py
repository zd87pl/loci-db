"""DINOv2 visual encoder (timm / torch) for lighting-robust spatial novelty."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from loci.encoders.base import BaseVisualEncoder, ImageInput, l2_normalize, require_module
from loci.encoders.images import IMAGENET_MEAN, IMAGENET_STD, batch_nchw, rgb_to_nchw

DEFAULT_DINOV2_MODEL = "vit_small_patch14_dinov2.lvd142m"
DEFAULT_DINOV2_SIZE = 518


def _resolve_device(torch: Any, device: str | None) -> str:
    if device:
        return device
    if bool(getattr(torch, "cuda", None)) and torch.cuda.is_available():
        return "cuda"
    return "cpu"


class DINOv2Encoder(BaseVisualEncoder):
    """Self-supervised DINOv2 encoder via ``timm``.

    Args:
        model_name: ``timm`` model id. Default is the ViT-S/14 DINOv2
            checkpoint, a good trade-off for onboard novelty.
        device: Torch device string. ``None`` picks CUDA when available.
        image_size: Square input size. DINOv2 patch-14 models default to 518.
        pretrained: Load pretrained weights. Tests can pass ``False`` and
            inject *model* to avoid downloads.
        model: Optional already-constructed torch module. When set, ``timm``
            is not imported.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_DINOV2_MODEL,
        *,
        device: str | None = None,
        image_size: int = DEFAULT_DINOV2_SIZE,
        pretrained: bool = True,
        model: Any | None = None,
    ) -> None:
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        self.model_name = model_name
        self.image_size = int(image_size)
        self._torch = require_module("torch", "vision", "DINOv2Encoder")
        self.device = _resolve_device(self._torch, device)
        if model is None:
            timm = require_module("timm", "vision", "DINOv2Encoder")
            model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self._model = model.to(self.device) if hasattr(model, "to") else model
        if hasattr(self._model, "eval"):
            self._model.eval()
        blank = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        probe = self._forward(rgb_to_nchw(blank, image_size))
        self._dim = int(probe.shape[-1])
        self._name = f"dinov2:{model_name}"

    def _forward(self, batch: np.ndarray) -> np.ndarray:
        torch = self._torch
        tensor = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
        with torch.inference_mode():
            features = self._model(tensor)
        if hasattr(features, "detach"):
            features = features.detach()
        if hasattr(features, "cpu"):
            features = features.cpu()
        array = np.asarray(features.numpy() if hasattr(features, "numpy") else features)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim > 2:
            array = array.reshape(array.shape[0], -1)
        return array.astype(np.float32, copy=False)

    def encode_image(self, image: ImageInput) -> np.ndarray:
        batch = rgb_to_nchw(image, self.image_size, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return l2_normalize(self._forward(batch)[0])

    def encode_images(self, images: Sequence[ImageInput]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = batch_nchw(images, self.image_size, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        features = self._forward(batch)
        return np.stack([l2_normalize(row) for row in features], axis=0)
