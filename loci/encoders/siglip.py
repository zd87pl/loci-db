"""Open-vocabulary SigLIP / OpenCLIP encoder for image and text recall."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from loci.encoders.base import BaseVisualEncoder, ImageInput, l2_normalize, require_module
from loci.encoders.images import CLIP_MEAN, CLIP_STD, batch_nchw, pil_from_rgb, rgb_to_nchw

DEFAULT_SIGLIP_MODEL = "ViT-B-16-SigLIP"
DEFAULT_SIGLIP_PRETRAINED = "webli"
DEFAULT_SIGLIP_HF = "google/siglip-base-patch16-224"
DEFAULT_SIGLIP_SIZE = 224


class SigLIPEncoder(BaseVisualEncoder):
    """Open-vocabulary image + text encoder.

    Prefers ``open_clip`` and falls back to Hugging Face ``transformers``.
    Both backends share a joint embedding space so ``recall_text("keys")``
    can query observations stored with :meth:`encode_image`.

    Args:
        model_name: ``open_clip`` model id, or a Hugging Face model id when
            *backend* is ``"transformers"``.
        pretrained: ``open_clip`` pretrained tag.
        device: Torch device. ``None`` picks CUDA when available.
        image_size: Square input size used by the numpy fallback preprocess.
        backend: ``"auto"``, ``"open_clip"``, or ``"transformers"``.
        model / preprocess / tokenizer: Optional injected objects for tests.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_SIGLIP_MODEL,
        *,
        pretrained: str = DEFAULT_SIGLIP_PRETRAINED,
        device: str | None = None,
        image_size: int = DEFAULT_SIGLIP_SIZE,
        backend: str = "auto",
        model: Any | None = None,
        preprocess: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        if backend not in {"auto", "open_clip", "transformers"}:
            raise ValueError("backend must be 'auto', 'open_clip', or 'transformers'")
        self.model_name = model_name
        self.image_size = int(image_size)
        self._torch = require_module("torch", "vision", "SigLIPEncoder")
        self.device = device or ("cuda" if self._torch.cuda.is_available() else "cpu")
        self._backend = backend
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        self._model: Any = model
        self._processor: Any = None

        if model is None:
            self._load_backend(backend, model_name, pretrained)
        elif preprocess is None:
            self._backend = "injected"

        if self._model is None:
            raise RuntimeError("SigLIPEncoder failed to load a model")
        probe = self.encode_image(np.zeros((image_size, image_size, 3), dtype=np.uint8))
        self._dim = int(probe.shape[0])
        self._name = f"siglip:{model_name}"

    def _load_backend(self, backend: str, model_name: str, pretrained: str) -> None:
        errors: list[str] = []
        if backend in {"auto", "open_clip"}:
            try:
                self._load_open_clip(model_name, pretrained)
                return
            except ImportError as exc:
                errors.append(str(exc))
                if backend == "open_clip":
                    raise
        if backend in {"auto", "transformers"}:
            try:
                hf_name = model_name if "/" in model_name else DEFAULT_SIGLIP_HF
                self._load_transformers(hf_name)
                return
            except ImportError as exc:
                errors.append(str(exc))
                if backend == "transformers":
                    raise
        detail = "; ".join(errors) if errors else "no backend available"
        raise ImportError(
            "SigLIPEncoder requires open_clip or transformers. "
            'Install with: pip install "loci-stdb[vision]". '
            f"({detail})"
        )

    def _load_open_clip(self, model_name: str, pretrained: str) -> None:
        open_clip = require_module("open_clip", "vision", "SigLIPEncoder")
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self._model = model.to(self.device)
        self._model.eval()
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(model_name)
        self._backend = "open_clip"

    def _load_transformers(self, model_name: str) -> None:
        transformers = require_module("transformers", "vision", "SigLIPEncoder")
        self._processor = transformers.AutoProcessor.from_pretrained(model_name)
        self._model = transformers.AutoModel.from_pretrained(model_name).to(self.device)
        self._model.eval()
        self._backend = "transformers"

    def _image_tensor(self, image: ImageInput) -> Any:
        torch = self._torch
        if self._backend == "transformers":
            inputs = self._processor(images=pil_from_rgb(image), return_tensors="pt")
            pixel_values = inputs["pixel_values"]
            return pixel_values.to(self.device)
        if callable(self._preprocess):
            tensor = self._preprocess(pil_from_rgb(image))
            if getattr(tensor, "ndim", 0) == 3:
                tensor = tensor.unsqueeze(0)
            return tensor.to(self.device)
        batch = rgb_to_nchw(image, self.image_size, mean=CLIP_MEAN, std=CLIP_STD)
        return torch.from_numpy(batch).to(self.device)

    def _encode_image_tensor(self, tensor: Any) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            if self._backend == "transformers":
                features = self._model.get_image_features(pixel_values=tensor)
            elif hasattr(self._model, "encode_image"):
                features = self._model.encode_image(tensor)
            else:
                features = self._model(tensor)
        return _as_numpy(features)

    def encode_image(self, image: ImageInput) -> np.ndarray:
        features = self._encode_image_tensor(self._image_tensor(image))
        return l2_normalize(features[0] if features.ndim == 2 else features)

    def encode_images(self, images: Sequence[ImageInput]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._backend == "transformers":
            tensors = [self._image_tensor(image) for image in images]
            batch = self._torch.cat(tensors, dim=0)
            features = self._encode_image_tensor(batch)
            return np.stack([l2_normalize(row) for row in features], axis=0)
        if callable(self._preprocess):
            tensors = [self._image_tensor(image) for image in images]
            batch = self._torch.cat(tensors, dim=0)
            features = self._encode_image_tensor(batch)
            return np.stack([l2_normalize(row) for row in features], axis=0)
        batch = batch_nchw(images, self.image_size, mean=CLIP_MEAN, std=CLIP_STD)
        tensor = self._torch.from_numpy(batch).to(self.device)
        features = self._encode_image_tensor(tensor)
        return np.stack([l2_normalize(row) for row in features], axis=0)

    def encode_text(self, text: str) -> np.ndarray:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text query must be a non-empty string")
        torch = self._torch
        with torch.inference_mode():
            if self._backend == "transformers":
                inputs = self._processor(text=[text], padding="max_length", return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                features = self._model.get_text_features(**inputs)
            else:
                if self._tokenizer is None:
                    raise RuntimeError("SigLIPEncoder tokenizer is not configured")
                tokens = self._tokenizer([text])
                if hasattr(tokens, "to"):
                    tokens = tokens.to(self.device)
                if hasattr(self._model, "encode_text"):
                    features = self._model.encode_text(tokens)
                else:
                    features = self._model(tokens)
        array = _as_numpy(features)
        return l2_normalize(array[0] if array.ndim == 2 else array)


# Back-compat alias: issue #107 and OpenCLIP users look for this name.
OpenCLIPEncoder = SigLIPEncoder


def _as_numpy(features: Any) -> np.ndarray:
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
