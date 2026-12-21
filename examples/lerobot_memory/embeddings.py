"""Image embeddings for the LeRobot → LOCI loader.

The default path is a deterministic NumPy descriptor so the example runs
offline with no weight downloads. Pass a ``loci.encoders`` visual encoder
(``pip install "loci-stdb[vision]"``) to store learned embeddings instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from loci.encoders.base import l2_normalize

DESCRIPTOR_DIM = 32
_GRID = 2
_LUMA_BINS = 8


def as_numpy(value: Any) -> np.ndarray:
    """Convert a NumPy array, torch tensor, or nested sequence to ``ndarray``."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def rgb_hwc(image: Any) -> np.ndarray:
    """Return a contiguous ``HxWx3`` uint8 RGB array from HWC, CHW, or gray input."""
    array = as_numpy(image)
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


def offline_image_descriptor(image: Any, dim: int = DESCRIPTOR_DIM) -> np.ndarray:
    """Deterministic L2-normalised descriptor: 2×2 RGB means, stats, luma histogram.

    Layout (32-D before optional truncation / zero-pad):
    - ``[0:12]`` 2×2 spatial RGB means
    - ``[12:15]`` global RGB mean
    - ``[15:18]`` global RGB std
    - ``[18:26]`` 8-bin luminance histogram
    - ``[26:32]`` per-quadrant luminance mean and a simple gradient energy
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    rgb = rgb_hwc(image).astype(np.float32) / 255.0
    height, width, _ = rgb.shape
    cells: list[np.ndarray] = []
    for row in range(_GRID):
        r0 = (row * height) // _GRID
        r1 = ((row + 1) * height) // _GRID
        for col in range(_GRID):
            c0 = (col * width) // _GRID
            c1 = ((col + 1) * width) // _GRID
            patch = rgb[r0:r1, c0:c1]
            if patch.size == 0:
                cells.append(np.zeros(3, dtype=np.float32))
            else:
                cells.append(patch.reshape(-1, 3).mean(axis=0))
    spatial = np.concatenate(cells).astype(np.float32)
    mean = rgb.reshape(-1, 3).mean(axis=0).astype(np.float32)
    std = rgb.reshape(-1, 3).std(axis=0).astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hist, _ = np.histogram(luma, bins=_LUMA_BINS, range=(0.0, 1.0))
    hist = hist.astype(np.float32)
    hist_sum = float(hist.sum())
    if hist_sum > 0:
        hist /= hist_sum
    quad_means = spatial.reshape(_GRID * _GRID, 3).mean(axis=1)
    gy, gx = np.gradient(luma)
    grad = float(np.mean(np.hypot(gx, gy)))
    tail = np.concatenate([quad_means, np.array([grad, float(luma.std())], dtype=np.float32)])
    raw = np.concatenate([spatial, mean, std, hist, tail]).astype(np.float32)
    if raw.size < dim:
        padded = np.zeros(dim, dtype=np.float32)
        padded[: raw.size] = raw
        raw = padded
    elif raw.size > dim:
        raw = raw[:dim]
    return l2_normalize(raw)


def state_descriptor(state: Any, dim: int = DESCRIPTOR_DIM) -> np.ndarray:
    """Fallback descriptor when a frame has no camera image: pad / hash the state."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    values = as_numpy(state).astype(np.float32).reshape(-1)
    raw = np.zeros(dim, dtype=np.float32)
    if values.size:
        n = min(dim, values.size)
        raw[:n] = values[:n]
        if values.size > dim:
            raw += float(values.mean()) * 0.01
    return l2_normalize(raw)


def encode_image(
    image: Any,
    *,
    encoder: Any | None = None,
    dim: int = DESCRIPTOR_DIM,
) -> np.ndarray:
    """Encode one frame. ``encoder`` is an optional ``VisualEncoder``."""
    if encoder is None:
        return offline_image_descriptor(image, dim=dim)
    vector = encoder.encode_image(image)
    return l2_normalize(vector)
