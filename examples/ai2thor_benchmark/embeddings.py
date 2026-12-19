"""Deterministic visual embeddings for AI2-THOR patrol and 4D recall benchmarks.

Zero downloads, pure NumPy + OpenCV. Produces L2-normalized float32 embeddings
(default ``VECTOR_DIM = 512``) designed for two distinct tasks:

1. ``encode_frame`` — Change-sensitive viewpoint descriptor for patrol novelty
   gating. Downsamples in float32 (avoiding uint8 LAB quantization noise) to
   64x48 with ``INTER_AREA``, computes mean-centered opponent-color channels
   (``L``, ``R-G``, ``(R+G)/2-B``) paired with signed high-pass residuals
   (difference-of-Gaussian) that highlight small localized objects (including
   neutral/metallic pots, kettles, and mugs) against walls and counters, then
   applies a deterministic O(D) CountSketch (Weinberger et al. 2009) projection
   to ``dim`` dimensions and L2-normalizes.

2. ``encode_patch`` — Discriminative appearance+layout descriptor for zero-cheat
   4D visual recall of cropped household objects against multi-scale overlapping
   patrol patches. Combines a center-weighted 12x12 float32 opponent-color and
   high-pass layout map with mean-centered Hellinger (sqrt) HSV and LAB color
   histograms (removing the shared neutral-beige DC bias across indoor rooms),
   projected deterministically to ``dim`` dimensions via CountSketch.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import cv2
import numpy as np

VECTOR_DIM = 512

# Frame encoder parameters (64x48 float32 opponent color + DoG -> CountSketch).
_FRAME_RESIZE_WH = (64, 48)
_FRAME_HP_KSIZE = (7, 7)
_FRAME_HP_SIGMA = 1.6
_FRAME_LOW_L_WEIGHT = 0.50
_FRAME_LOW_C_WEIGHT = 0.50
_FRAME_HP_L_WEIGHT = 3.00
_FRAME_HP_C_WEIGHT = 2.00
_FRAME_PROJECTION_SEED = 20260401

# Patch encoder parameters (12x12 center-weighted layout + centered HSV/LAB hists).
_PATCH_GRID_SIZE = 12
_PATCH_BLUR_SIGMA = 0.5
_PATCH_HP_KSIZE = (3, 3)
_PATCH_HP_SIGMA = 0.9
_PATCH_HP_WEIGHT = 0.80
_PATCH_CENTER_SIGMA = 0.45
_PATCH_HIST_MAX_SIDE = 64
_PATCH_HIST_SCALE = 1.30
_PATCH_PROJECTION_SEED = 20260402


def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
    """Validate and coerce an input image to a contiguous uint8 HxWx3 RGB array."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty RGB image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return float32 unit L2-normalized vector (zero vector stays zero)."""
    v = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(v, dtype=np.float32)
    return (v / np.float32(norm)).astype(np.float32, copy=False)


@lru_cache(maxsize=16)
def _count_sketch_params(in_dim: int, out_dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached deterministic CountSketch bucket indices and +/-1 signs."""
    if out_dim <= 0:
        raise ValueError(f"dim must be positive, got {out_dim}")
    rng = np.random.default_rng(seed)
    bucket_idx = rng.integers(0, out_dim, size=in_dim, dtype=np.int64)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=in_dim)
    return bucket_idx, signs


@lru_cache(maxsize=4)
def _patch_center_window(size: int, sigma_frac: float) -> np.ndarray:
    """Cached isotropic Gaussian spatial window favoring the foreground center."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    center = (size - 1) * 0.5
    denom = 2.0 * (sigma_frac * size) ** 2
    return np.exp(-((yy - center) ** 2 + (xx - center) ** 2) / denom).astype(np.float32)


def _count_sketch(features: np.ndarray, dim: int, seed: int) -> np.ndarray:
    """Project *features* to length *dim* via O(D) CountSketch and L2-normalize."""
    vec = np.asarray(features, dtype=np.float32).ravel()
    if vec.shape[0] == dim:
        return _l2_normalize(vec)
    bucket_idx, signs = _count_sketch_params(vec.shape[0], dim, seed)
    projected = np.bincount(bucket_idx, weights=vec * signs, minlength=dim).astype(np.float32)
    return _l2_normalize(projected)


def _opponent_channels(rgb_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert [0, 1] float32 RGB image into (luminance, red-green, yellow-blue)."""
    r = rgb_f32[:, :, 0]
    g = rgb_f32[:, :, 1]
    b = rgb_f32[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rg = r - g
    yb = 0.5 * (r + g) - b
    return lum, rg, yb


def encode_frame(rgb: np.ndarray, dim: int = VECTOR_DIM) -> list[float]:
    """Encode an RGB frame into a localized-change-sensitive L2-normalized vector.

    Args:
        rgb: uint8 RGB image array of shape ``(H, W, 3)``.
        dim: Output embedding dimensionality (default ``512``).

    Returns:
        L2-normalized float32 vector as ``list[float]`` of length ``dim``.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    img = _validate_rgb(rgb)

    w_target, h_target = _FRAME_RESIZE_WH
    interp = (
        cv2.INTER_AREA
        if (img.shape[1] >= w_target and img.shape[0] >= h_target)
        else cv2.INTER_LINEAR
    )
    # Resize in float32 to eliminate uint8 quantization noise during averaging/color conversion.
    small = cv2.resize(
        img.astype(np.float32) * (1.0 / 255.0), (w_target, h_target), interpolation=interp
    )
    lum, rg, yb = _opponent_channels(small)
    # Subtract mean luminance for robustness to uniform exposure drift.
    lum = lum - float(lum.mean())

    lum_hp = lum - cv2.GaussianBlur(lum, _FRAME_HP_KSIZE, _FRAME_HP_SIGMA)
    rg_hp = rg - cv2.GaussianBlur(rg, _FRAME_HP_KSIZE, _FRAME_HP_SIGMA)
    yb_hp = yb - cv2.GaussianBlur(yb, _FRAME_HP_KSIZE, _FRAME_HP_SIGMA)

    raw = np.concatenate(
        [
            (lum * _FRAME_LOW_L_WEIGHT).ravel(),
            (rg * _FRAME_LOW_C_WEIGHT).ravel(),
            (yb * _FRAME_LOW_C_WEIGHT).ravel(),
            (lum_hp * _FRAME_HP_L_WEIGHT).ravel(),
            (rg_hp * _FRAME_HP_C_WEIGHT).ravel(),
            (yb_hp * _FRAME_HP_C_WEIGHT).ravel(),
        ]
    )
    out = _count_sketch(raw, dim, _FRAME_PROJECTION_SEED)
    return [float(x) for x in out]


def _aspect_safe_resize(img: np.ndarray, max_side: int) -> np.ndarray:
    """Resize preserving aspect ratio so ``max(h, w) <= max_side``."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_w = max(4, int(round(w * scale)))
    new_h = max(4, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _centered_hellinger_hist(
    values: np.ndarray,
    bins: int,
    val_range: tuple[float, float],
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a mean-centered Hellinger (sqrt) histogram as float32.

    Subtracting the bin mean suppresses shared indoor neutral/beige DC peaks so
    distinctive household objects separate cleanly under cosine similarity.
    """
    hist, _ = np.histogram(values, bins=bins, range=val_range, weights=weights)
    hist = hist.astype(np.float32, copy=False)
    total = float(hist.sum())
    if total > 1e-12:
        hist /= np.float32(total)
    root = np.sqrt(hist)
    return root - float(root.mean())


def encode_patch(rgb: np.ndarray, dim: int = VECTOR_DIM) -> list[float]:
    """Encode an object crop or view patch for zero-cheat 4D visual recall.

    Args:
        rgb: uint8 RGB image array of shape ``(H, W, 3)``.
        dim: Output embedding dimensionality (default ``512``).

    Returns:
        L2-normalized float32 vector as ``list[float]`` of length ``dim``.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    img = _validate_rgb(rgb)

    # Center-weighted spatial opponent-color + DoG layout map.
    sz = _PATCH_GRID_SIZE
    win = _patch_center_window(sz, _PATCH_CENTER_SIGMA)
    interp = cv2.INTER_AREA if (img.shape[1] >= sz and img.shape[0] >= sz) else cv2.INTER_LINEAR
    spatial = cv2.resize(img.astype(np.float32) * (1.0 / 255.0), (sz, sz), interpolation=interp)
    if _PATCH_BLUR_SIGMA > 0.0:
        spatial = cv2.GaussianBlur(spatial, (3, 3), _PATCH_BLUR_SIGMA)

    lum, rg, yb = _opponent_channels(spatial)
    lum = lum - float(lum.mean())
    rg = rg - float(rg.mean()) * 0.5
    yb = yb - float(yb.mean()) * 0.5

    spatial_parts = [
        (lum * win).ravel(),
        (rg * win * 1.4).ravel(),
        (yb * win * 1.4).ravel(),
    ]
    for ch, weight in ((lum, 1.0), (rg, 1.4), (yb, 1.4)):
        hp = ch - cv2.GaussianBlur(ch, _PATCH_HP_KSIZE, _PATCH_HP_SIGMA)
        spatial_parts.append((hp * win * weight * _PATCH_HP_WEIGHT).ravel())
    spatial_vec = np.concatenate(spatial_parts)

    # Mean-centered Hellinger HSV + LAB histograms on aspect-safe thumbnail.
    thumb = _aspect_safe_resize(img, _PATCH_HIST_MAX_SIDE)
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(thumb, cv2.COLOR_RGB2LAB)
    sat_weights = np.clip(hsv[:, :, 1].astype(np.float32) / 255.0, 0.05, 1.0)
    hist_vec = np.concatenate(
        [
            _centered_hellinger_hist(hsv[:, :, 0], 24, (0.0, 180.0), weights=sat_weights),
            _centered_hellinger_hist(hsv[:, :, 1], 16, (0.0, 256.0)),
            _centered_hellinger_hist(hsv[:, :, 2], 24, (0.0, 256.0)),
            _centered_hellinger_hist(lab[:, :, 1], 16, (0.0, 256.0)) * 1.2,
            _centered_hellinger_hist(lab[:, :, 2], 16, (0.0, 256.0)) * 1.2,
        ]
    )

    # Balance histogram energy against spatial layout energy before CountSketch.
    hist_norm = float(np.linalg.norm(hist_vec))
    spatial_norm = float(np.linalg.norm(spatial_vec))
    if hist_norm > 1e-8 and spatial_norm > 1e-8:
        hist_vec = hist_vec * np.float32(spatial_norm * _PATCH_HIST_SCALE / hist_norm)

    raw = np.concatenate([spatial_vec, hist_vec])
    out = _count_sketch(raw, dim, _PATCH_PROJECTION_SEED)
    return [float(x) for x in out]


def extract_view_patches(
    rgb: np.ndarray,
    grid: tuple[int, int] = (3, 3),
    overlap: float = 0.25,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Extract overlapping spatial patches from an RGB view.

    Args:
        rgb: uint8 RGB image array of shape ``(H, W, 3)``.
        grid: ``(rows, cols)`` patch grid dimensions.
        overlap: Fraction of a base cell width/height added as overlap margin
            (split evenly across both sides of each cell). Must satisfy ``0 <= overlap < 1``.

    Returns:
        List of ``((x1, y1, x2, y2), patch_rgb)`` tuples with pixel bounds
        clipped strictly inside ``[0, W] x [0, H]``.
    """
    img = _validate_rgb(rgb)
    rows, cols = grid
    if rows <= 0 or cols <= 0:
        raise ValueError(f"grid dimensions must be positive, got {grid}")
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0.0, 1.0), got {overlap}")

    h, w = img.shape[:2]
    cell_h = h / float(rows)
    cell_w = w / float(cols)
    pad_y = cell_h * overlap * 0.5
    pad_x = cell_w * overlap * 0.5

    patches: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for r in range(rows):
        y1 = max(0, int(np.floor(r * cell_h - pad_y)))
        y2 = min(h, int(np.ceil((r + 1) * cell_h + pad_y)))
        if y2 <= y1:
            y2 = min(h, y1 + 1)
        for c in range(cols):
            x1 = max(0, int(np.floor(c * cell_w - pad_x)))
            x2 = min(w, int(np.ceil((c + 1) * cell_w + pad_x)))
            if x2 <= x1:
                x2 = min(w, x1 + 1)
            crop = np.ascontiguousarray(img[y1:y2, x1:x2])
            patches.append(((x1, y1, x2, y2), crop))
    return patches


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors.

    Returns ``0.0`` for empty, mismatched, zero-norm, or non-finite inputs.
    """
    if len(a) == 0 or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if not (np.isfinite(na) and np.isfinite(nb)) or na <= 0.0 or nb <= 0.0:
        return 0.0
    sim = float(np.dot(va, vb) / (na * nb))
    if not np.isfinite(sim):
        return 0.0
    return float(max(-1.0, min(1.0, sim)))
