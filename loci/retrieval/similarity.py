"""Vectorised cosine similarity shared by novelty scoring, re-ranking and MCP tools.

Every helper treats a missing, empty, length-mismatched, zero-norm or
non-finite comparison as a similarity of ``0.0`` so a malformed vector can
never make an observation look familiar.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

# Below this many candidate elements a plain loop beats NumPy's conversion overhead.
_SCALAR_MAX_ELEMENTS = 1024


def _scalar_cosine(a: Sequence[Any], b: Sequence[Any]) -> float:
    dot = norm_a = norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    # Square roots taken separately: their product cannot underflow to zero.
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if not denom > 0.0:
        return 0.0
    similarity = dot / denom
    return similarity if math.isfinite(similarity) else 0.0


def _as_matrix(rows: Sequence[Any] | np.ndarray, dim: int) -> np.ndarray:
    # Stored vectors are usually Python lists; fromiter converts them faster than asarray.
    if isinstance(rows, np.ndarray) or isinstance(rows[0], np.ndarray):
        return np.asarray(rows, dtype=np.float64).reshape(len(rows), dim)
    flat = np.fromiter(itertools.chain.from_iterable(rows), dtype=np.float64, count=len(rows) * dim)
    return flat.reshape(len(rows), dim)


def cosine_many(query: Any, vectors: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Cosine similarity of *query* to each of *vectors*, unclamped, as float64.

    Rows that are ``None``, empty or a different length from *query* score
    ``0.0`` instead of raising, matching the scalar helpers they replace.
    """
    out = np.zeros(len(vectors), dtype=np.float64)
    if query is None or len(query) == 0 or len(vectors) == 0:
        return out
    dim = len(query)
    rows = [i for i, v in enumerate(vectors) if v is not None and len(v) == dim]
    if not rows:
        return out
    # One row gains nothing from a matrix product but still pays the conversion.
    if len(rows) == 1 or len(rows) * dim <= _SCALAR_MAX_ELEMENTS:
        q_seq = query.tolist() if isinstance(query, np.ndarray) else query
        for i in rows:
            out[i] = _scalar_cosine(q_seq, vectors[i])
        return out
    q = np.asarray(query, dtype=np.float64)
    matrix = _as_matrix([vectors[i] for i in rows] if len(rows) < len(vectors) else vectors, dim)
    with np.errstate(all="ignore"):
        dots = matrix @ q
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix)) * math.sqrt(float(q @ q))
        sims = np.where(norms > 0.0, dots / norms, 0.0)
    sims[~np.isfinite(sims)] = 0.0
    out[rows] = sims
    return out


def best_clamped_cosine(query: Any, vectors: Sequence[Any] | np.ndarray) -> float:
    """Highest cosine similarity of *query* to *vectors*, clamped to ``[0, 1]``.

    Returns ``0.0`` when *vectors* is empty.
    """
    if len(vectors) == 1:
        return clamped_cosine(query, vectors[0])
    sims = cosine_many(query, vectors)
    if sims.size == 0:
        return 0.0
    return float(np.clip(sims.max(), 0.0, 1.0))


def clamped_cosine(a: Any, b: Any) -> float:
    """Cosine similarity of one pair, clamped to ``[0, 1]``."""
    if a is None or b is None or len(a) != len(b) or len(a) == 0:
        return 0.0
    a_seq = a.tolist() if isinstance(a, np.ndarray) else a
    return max(0.0, min(1.0, _scalar_cosine(a_seq, b)))
