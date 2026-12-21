"""Normalise camera frames into RGB arrays for visual encoders.

Accepted inputs: ``PIL.Image``, ``numpy.ndarray`` (HWC or CHW, uint8 or
float), filesystem path, or ``torch.Tensor``. Pillow is imported lazily so
base ``loci-stdb`` stays free of vision extras; path and PIL inputs need
``pip install "loci-stdb[vision]"`` or ``"loci-stdb[vision-onnx]"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _try_pil() -> Any | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    return Image


def _require_pil() -> Any:
    image_mod = _try_pil()
    if image_mod is None:
        raise ImportError(
            "Loading image files or PIL.Image inputs requires Pillow. "
            'Install it with: pip install "loci-stdb[vision]" '
            'or pip install "loci-stdb[vision-onnx]"'
        )
    return image_mod


def _is_pil_image(image: Any) -> bool:
    image_mod = _try_pil()
    return image_mod is not None and isinstance(image, image_mod.Image)


def _from_torch(image: Any) -> np.ndarray:
    tensor = image.detach() if hasattr(image, "detach") else image
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    if hasattr(tensor, "numpy"):
        return np.asarray(tensor.numpy())
    return np.asarray(tensor)


def _looks_like_path(image: Any) -> bool:
    if isinstance(image, Path):
        return True
    return isinstance(image, str)


def load_rgb_hwc(image: Any) -> np.ndarray:
    """Return a contiguous ``HxWx3`` uint8 RGB array from a supported input."""
    if image is None:
        raise ValueError("image is required")

    if _looks_like_path(image):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"image path does not exist: {path}")
        pil_image = _require_pil()
        with pil_image.open(path) as handle:
            rgb = handle.convert("RGB")
            array = np.asarray(rgb, dtype=np.uint8)
        return np.ascontiguousarray(array)

    if _is_pil_image(image):
        rgb = image.convert("RGB")
        return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))

    if hasattr(image, "detach") or type(image).__module__.startswith("torch"):
        array = _from_torch(image)
    else:
        array = np.asarray(image)

    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    elif array.ndim == 3:
        if array.shape[-1] in (1, 3, 4):
            pass
        elif array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
            array = np.transpose(array, (1, 2, 0))
        else:
            raise ValueError(f"expected HWC or CHW image, got shape {array.shape}")
    else:
        raise ValueError(f"expected a 2-D or 3-D image, got shape {array.shape}")

    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    elif array.shape[-1] == 4:
        array = array[..., :3]
    elif array.shape[-1] != 3:
        raise ValueError(f"expected 1, 3, or 4 channels, got shape {array.shape}")

    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"expected a non-empty image, got shape {array.shape}")

    if np.issubdtype(array.dtype, np.floating):
        finite = array[np.isfinite(array)]
        peak = float(np.max(finite)) if finite.size else 0.0
        scaled = array * 255.0 if peak <= 1.0 + 1e-6 else array
        array = np.clip(scaled, 0, 255).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(array)


def resize_rgb(image: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    """Resize an HWC uint8 RGB image to ``(height, width)``."""
    if isinstance(size, int):
        height = width = int(size)
    else:
        height, width = int(size[0]), int(size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"resize size must be positive, got {size}")
    if image.shape[0] == height and image.shape[1] == width:
        return image

    pil_image = _try_pil()
    if pil_image is not None:
        resample = getattr(pil_image, "Resampling", pil_image).BILINEAR
        resized = pil_image.fromarray(image, mode="RGB").resize((width, height), resample)
        return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))

    return _resize_nearest(image, height, width)


def _resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    row_idx = np.clip((np.arange(height) + 0.5) * src_h / height, 0, src_h - 1).astype(np.int64)
    col_idx = np.clip((np.arange(width) + 0.5) * src_w / width, 0, src_w - 1).astype(np.int64)
    return np.ascontiguousarray(image[row_idx][:, col_idx])


def rgb_to_nchw(
    image: Any,
    size: int | tuple[int, int],
    *,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Load, resize, scale to ``[0, 1]``, normalise, and return ``1x3xHxW``."""
    rgb = resize_rgb(load_rgb_hwc(image), size)
    tensor = rgb.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    if np.any(std_arr == 0):
        raise ValueError("normalization std must be non-zero")
    tensor = (tensor - mean_arr) / std_arr
    chw = np.transpose(tensor, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def batch_nchw(
    images: Sequence[Any],
    size: int | tuple[int, int],
    *,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Stack :func:`rgb_to_nchw` outputs into an ``Nx3xHxW`` batch."""
    if not images:
        raise ValueError("images must be a non-empty sequence")
    tensors = [rgb_to_nchw(image, size, mean=mean, std=std) for image in images]
    return np.concatenate(tensors, axis=0)


def pil_from_rgb(image: Any) -> Any:
    """Convert any supported image input to a Pillow RGB image."""
    pil_image = _require_pil()
    return pil_image.fromarray(load_rgb_hwc(image), mode="RGB")
