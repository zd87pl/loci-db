"""Visual encoder protocol and shared embedding helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

ImageInput = Any
EmbeddingArray = np.ndarray


def l2_normalize(vector: Any) -> np.ndarray:
    """Return a 1-D float32 unit vector. A near-zero input stays zeros."""
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.size == 0:
        raise ValueError("embedding must be a non-empty vector")
    if not np.all(np.isfinite(array)):
        raise ValueError("embedding must contain only finite floats")
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(array, dtype=np.float32)
    return (array / np.float32(norm)).astype(np.float32, copy=False)


def as_embedding_list(vector: Any) -> list[float]:
    """Convert an encoder output to a JSON-serialisable ``list[float]``."""
    return [float(v) for v in l2_normalize(vector).tolist()]


def require_module(module: str, extra: str, feature: str) -> Any:
    """Import *module* or raise an actionable optional-dependency error."""
    try:
        return __import__(module)
    except ImportError as exc:
        raise ImportError(
            f"{feature} requires the optional '{module}' package. "
            f'Install it with: pip install "loci-stdb[{extra}]"'
        ) from exc


@runtime_checkable
class VisualEncoder(Protocol):
    """L2-normalised image encoder used by ``observe_image`` / ``recall_text``.

    Implementations must expose :attr:`dim` and :attr:`name`, and return
    float32 unit vectors from :meth:`encode_image` / :meth:`encode_images`.
    Open-vocabulary encoders also implement :meth:`encode_text`.
    """

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""

    @property
    def name(self) -> str:
        """Stable encoder identifier stored in observation metadata."""

    def encode_image(self, image: ImageInput) -> np.ndarray:
        """Encode one image as an L2-normalised ``(dim,)`` float32 vector."""

    def encode_images(self, images: Sequence[ImageInput]) -> np.ndarray:
        """Encode a batch of images as an L2-normalised ``(N, dim)`` array."""

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a text query. Open-vocabulary encoders only."""


class BaseVisualEncoder:
    """Shared batching and text-encoding defaults for concrete encoders."""

    _dim: int
    _name: str

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return self._name

    def encode_image(self, image: ImageInput) -> np.ndarray:
        raise NotImplementedError

    def encode_images(self, images: Sequence[ImageInput]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        stacked = np.stack([self.encode_image(image) for image in images], axis=0)
        return np.asarray(stacked, dtype=np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        raise NotImplementedError(
            f"{self.name} does not support encode_text; use an open-vocabulary "
            "encoder such as SigLIPEncoder for recall_text()"
        )
