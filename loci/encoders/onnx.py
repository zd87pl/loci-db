"""ONNX Runtime visual encoder for CPU, Jetson, and Raspberry Pi."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from loci.encoders.base import BaseVisualEncoder, ImageInput, l2_normalize, require_module
from loci.encoders.images import IMAGENET_MEAN, IMAGENET_STD, batch_nchw, rgb_to_nchw


class OnnxEncoder(BaseVisualEncoder):
    """Zero-PyTorch image encoder around a local ``.onnx`` model.

    Args:
        model_path: Filesystem path to an ONNX image encoder.
        input_size: Square spatial size, or ``(height, width)``.
        mean / std: Per-channel normalisation applied after scaling to ``[0, 1]``.
        providers: Optional ONNX Runtime execution providers.
        session: Optional injected inference session for tests.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: int | tuple[int, int] = 224,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        providers: Sequence[str] | None = None,
        session: Any | None = None,
    ) -> None:
        path = Path(model_path)
        if session is None and not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        if isinstance(input_size, int):
            if input_size <= 0:
                raise ValueError(f"input_size must be positive, got {input_size}")
        elif len(input_size) != 2 or input_size[0] <= 0 or input_size[1] <= 0:
            raise ValueError(f"input_size must be (height, width) > 0, got {input_size}")

        self.model_path = path
        self.input_size = input_size
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        if session is None:
            ort = require_module("onnxruntime", "vision-onnx", "OnnxEncoder")
            sess_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
            session = ort.InferenceSession(str(path), providers=sess_providers)
        self._session = session
        inputs = session.get_inputs()
        if not inputs:
            raise ValueError("ONNX model has no inputs")
        self._input_name = inputs[0].name
        outputs = session.get_outputs()
        if not outputs:
            raise ValueError("ONNX model has no outputs")
        self._output_name = outputs[0].name
        probe = self._run(rgb_to_nchw(_blank(input_size), input_size, mean=self.mean, std=self.std))
        self._dim = int(probe.shape[-1])
        self._name = f"onnx:{path.name}"

    def _run(self, batch: np.ndarray) -> np.ndarray:
        outputs = self._session.run([self._output_name], {self._input_name: batch})
        array = np.asarray(outputs[0], dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim > 2:
            array = array.reshape(array.shape[0], -1)
        return array

    def encode_image(self, image: ImageInput) -> np.ndarray:
        batch = rgb_to_nchw(image, self.input_size, mean=self.mean, std=self.std)
        return l2_normalize(self._run(batch)[0])

    def encode_images(self, images: Sequence[ImageInput]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = batch_nchw(images, self.input_size, mean=self.mean, std=self.std)
        features = self._run(batch)
        return np.stack([l2_normalize(row) for row in features], axis=0)


def _blank(input_size: int | tuple[int, int]) -> np.ndarray:
    if isinstance(input_size, int):
        height = width = input_size
    else:
        height, width = input_size
    return np.zeros((height, width, 3), dtype=np.uint8)
