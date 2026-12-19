"""A 128-value int8 appearance embedding for a detection crop, with no model to download.

What the firmware needs from the vector (see pt_engine.c):
  - RECALL and WHERE rank by the raw int8 dot product, so every vector must have the same length;
  - NOVELTY uses the cosine, so features are centred (an all-positive histogram could never look
    "opposite").

This descriptor is a placeholder with known limits: it tells a red cup from a blue one, not two
similar cups, and it shifts with lighting. It is blended with a per-label code so that things of
different classes never look alike. Records carry EMB_MODEL so a better embedder can replace it
later; vectors from different embedders must not be compared.
"""
from __future__ import annotations

import hashlib

import numpy as np

EMB_MODEL = 1          # this method, stored in each record's emb_model field
NORM = 400.0           # L2 length of every vector: components of about +/-35, 3 sigma about +/-106
DIM = 128


def _hash_matrix(rows: int, cols: int, tag: bytes) -> np.ndarray:
    """A fixed +/-1 matrix made from blake2 output: the same on every machine and numpy version."""
    need = rows * cols
    bits = np.unpackbits(np.frombuffer(b"".join(
        hashlib.blake2b(tag + i.to_bytes(4, "little"), digest_size=64).digest() for i in range(need // 512 + 1)), np.uint8))
    return (bits[:need].astype(np.float32) * 2 - 1).reshape(rows, cols)


def label_code(label: int) -> np.ndarray:
    v = _hash_matrix(1, DIM, b"locus-label" + int(label).to_bytes(4, "little"))[0]
    return v / np.linalg.norm(v)


def _hsv(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    rm, gm, bm = m & (mx == r), m & (mx == g) & (mx != r), m & (mx == b) & (mx != r) & (mx != g)
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = (b - r)[gm] / d[gm] + 2
    h[bm] = (r - g)[bm] / d[bm] + 4
    return h / 6.0, np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0), mx


def _resize(img: np.ndarray, n: int = 32) -> np.ndarray:
    ys = (np.arange(n) + 0.5) * img.shape[0] / n
    xs = (np.arange(n) + 0.5) * img.shape[1] / n
    return img[ys.astype(int).clip(0, img.shape[0] - 1)][:, xs.astype(int).clip(0, img.shape[1] - 1)]


def features(crop_rgb: np.ndarray, size_mm=(0.0, 0.0)) -> np.ndarray:
    """crop_rgb: H x W x 3, uint8 or float, RGB. size_mm: the object's width and height from depth."""
    img = np.asarray(crop_rgb, dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    h, w = img.shape[:2]
    my, mx = int(h * 0.1), int(w * 0.1)                    # the inner 80%: less background
    img = _resize(img[my:h - my or h, mx:w - mx or w])
    hue, sat, val = _hsv(img)
    wgt = sat * val                                         # grey pixels have no meaningful hue
    hs = np.histogram2d(hue.ravel(), sat.ravel(), bins=(12, 4), range=((0, 1), (0, 1)), weights=wgt.ravel())[0].ravel()
    rel = val / max(float(np.median(val)), 1e-3)            # brightness relative to the crop: a dimmer room is the same thing
    vh = np.histogram(rel.ravel(), bins=8, range=(0, 2))[0].astype(np.float32)
    hs = np.sqrt(hs / max(hs.sum(), 1e-6))                  # Hellinger: tames the big bins
    vh = np.sqrt(vh / max(vh.sum(), 1e-6))
    chroma = img / np.maximum(img.sum(-1, keepdims=True), 1e-3)                  # colour without brightness
    grid = chroma.reshape(2, 16, 2, 16, 3).mean((1, 3)).ravel()                  # 2x2 mean colour
    gray = img.mean(-1)
    gy, gx = np.gradient(gray)
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi) / np.pi
    hog = []
    for cy in range(2):
        for cx in range(2):
            sl = (slice(cy * 16, cy * 16 + 16), slice(cx * 16, cx * 16 + 16))
            hh = np.histogram(ang[sl].ravel(), bins=8, range=(0, 1), weights=mag[sl].ravel())[0]
            hog.append(np.sqrt(hh / max(hh.sum(), 1e-6)))
    size = np.tanh(np.asarray(size_mm, dtype=np.float32) / 1000.0)
    f = np.concatenate([hs - hs.mean(), vh - vh.mean(), grid - grid.mean(), np.concatenate(hog) - 0.35, size])
    return f.astype(np.float32)


_PROJ: np.ndarray | None = None


def embed(crop_rgb, label: int, size_mm=(0.0, 0.0), *, label_weight: float = 0.6) -> list:
    """128 int8 values, always the same length. label_weight 0.6 leaves 0.8 for appearance."""
    global _PROJ
    f = features(crop_rgb, size_mm)
    if _PROJ is None or _PROJ.shape[1] != f.size:
        _PROJ = _hash_matrix(DIM, f.size, b"locus-proj")
    a = _PROJ @ f
    a = a / max(float(np.linalg.norm(a)), 1e-6)
    v = label_weight * label_code(label) + float(np.sqrt(1 - label_weight ** 2)) * a
    v = v / np.linalg.norm(v) * NORM
    return np.clip(np.rint(v), -127, 127).astype(np.int8).tolist()


def label_only(label: int) -> list:
    """The weakest fallback, when there is no image: every thing of a class gets the same vector."""
    return np.clip(np.rint(label_code(label) * NORM), -127, 127).astype(np.int8).tolist()


class CropEmbedder:
    """A Bridge embedder: uses detection.crop (RGB array) when there is one, else the label alone."""

    def __call__(self, det) -> list:
        if det.crop is None:
            return label_only(det.label)
        return embed(det.crop, det.label, getattr(det, "size_mm", (0.0, 0.0)))
