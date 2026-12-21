"""Tests for optional visual encoders and observe_image / recall_text."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from loci import AnchorMemory, AnchorPolicy, LocalLociClient, Loci, NoveltyVLMGate
from loci.encoders import (
    DINOv2Encoder,
    OnnxEncoder,
    SigLIPEncoder,
    VisualEncoder,
    load_rgb_hwc,
    observe_anchor_image,
    observe_gate_image,
    observe_image,
    recall_text,
    world_state_from_image,
)
from loci.encoders.base import BaseVisualEncoder, l2_normalize
from loci.encoders.dinov2 import DINOv2Encoder as DINOv2EncoderDirect
from loci.encoders.onnx import OnnxEncoder as OnnxEncoderDirect
from loci.encoders.siglip import SigLIPEncoder as SigLIPEncoderDirect

T0 = 1_700_000_000_000
DIM = 8
# Tiny GlobalAveragePool ONNX graph: NCHW 8x8 RGB -> 3-d channel means.
_TINY_ONNX = bytes.fromhex(
    "080a3a91010a230a06696d616765731206706f6f6c65642211476c6f62616c41766572616765506f6f"
    "6c0a290a06706f6f6c65641209656d62656464696e672207466c617474656e2a0b0a04617869731801"
    "a00102120474696e795a1e0a06696d6167657312140a120801120e0a000a0208030a0208080a020808"
    "62190a09656d62656464696e67120c0a0a080112060a000a02080342040a00100d"
)


class ColorEncoder(BaseVisualEncoder):
    """Deterministic RGB-mean encoder with a matching text palette."""

    def __init__(self, dim: int = DIM) -> None:
        self._dim = dim
        self._name = "stub:color"

    def encode_image(self, image: Any) -> np.ndarray:
        rgb = load_rgb_hwc(image).astype(np.float32)
        mean = rgb.reshape(-1, 3).mean(axis=0) / 255.0
        vector = np.zeros(self._dim, dtype=np.float32)
        vector[:3] = mean
        return l2_normalize(vector)

    def encode_text(self, text: str) -> np.ndarray:
        palette = {
            "mug": np.array([0.82, 0.12, 0.10], dtype=np.float32),
            "keys": np.array([0.70, 0.70, 0.18], dtype=np.float32),
            "glasses": np.array([0.15, 0.25, 0.80], dtype=np.float32),
        }
        rgb = palette.get(text.strip().lower(), np.array([0.3, 0.3, 0.3], dtype=np.float32))
        vector = np.zeros(self._dim, dtype=np.float32)
        vector[:3] = rgb
        return l2_normalize(vector)


class ImageOnlyEncoder(BaseVisualEncoder):
    def __init__(self) -> None:
        self._dim = DIM
        self._name = "stub:image-only"

    def encode_image(self, image: Any) -> np.ndarray:
        return ColorEncoder().encode_image(image)


def _solid(color: tuple[int, int, int], size: int = 16) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


def _hide_imports(monkeypatch: pytest.MonkeyPatch, *blocked: str) -> None:
    real_import = builtins.__import__

    def _guard(name: str, *args: Any, **kwargs: Any) -> Any:
        for prefix in blocked:
            if name == prefix or name.startswith(prefix + "."):
                raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guard)


class TestImageNormalization:
    def test_numpy_hwc_uint8(self) -> None:
        rgb = load_rgb_hwc(_solid((10, 20, 30)))
        assert rgb.shape == (16, 16, 3)
        assert rgb.dtype == np.uint8
        assert tuple(rgb[0, 0]) == (10, 20, 30)

    def test_numpy_float_unit_interval(self) -> None:
        frame = np.ones((8, 8, 3), dtype=np.float32)
        rgb = load_rgb_hwc(frame)
        assert rgb.dtype == np.uint8
        assert int(rgb[0, 0, 0]) == 255

    def test_chw_layout(self) -> None:
        chw = np.zeros((3, 6, 5), dtype=np.uint8)
        chw[0] = 9
        rgb = load_rgb_hwc(chw)
        assert rgb.shape == (6, 5, 3)
        assert int(rgb[0, 0, 0]) == 9

    def test_pil_and_path(self, tmp_path: Path) -> None:
        image = Image.fromarray(_solid((1, 2, 3), size=10), mode="RGB")
        path = tmp_path / "frame.png"
        image.save(path)
        from_pil = load_rgb_hwc(image)
        from_path = load_rgb_hwc(path)
        from_str = load_rgb_hwc(str(path))
        assert from_pil.shape == (10, 10, 3)
        np.testing.assert_array_equal(from_pil, from_path)
        np.testing.assert_array_equal(from_path, from_str)

    def test_grayscale_and_rgba(self) -> None:
        gray = np.full((4, 4), 40, dtype=np.uint8)
        rgba = np.zeros((4, 4, 4), dtype=np.uint8)
        rgba[..., 0] = 7
        rgba[..., 3] = 255
        assert load_rgb_hwc(gray).shape == (4, 4, 3)
        assert int(load_rgb_hwc(rgba)[0, 0, 0]) == 7

    def test_torch_tensor_if_available(self) -> None:
        torch = pytest.importorskip("torch")
        tensor = torch.zeros(3, 5, 4)
        tensor[1] = 1.0
        rgb = load_rgb_hwc(tensor)
        assert rgb.shape == (5, 4, 3)
        assert int(rgb[0, 0, 1]) == 255


class TestEncoderProtocol:
    def test_stub_matches_protocol(self) -> None:
        encoder = ColorEncoder()
        assert isinstance(encoder, VisualEncoder)
        vector = encoder.encode_image(_solid((255, 0, 0)))
        assert vector.shape == (DIM,)
        assert vector.dtype == np.float32
        assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)
        batch = encoder.encode_images([_solid((255, 0, 0)), _solid((0, 255, 0))])
        assert batch.shape == (2, DIM)
        text = encoder.encode_text("mug")
        assert text.shape == (DIM,)

    def test_image_only_text_raises(self) -> None:
        with pytest.raises(NotImplementedError, match="encode_text"):
            ImageOnlyEncoder().encode_text("keys")


class TestLazyImports:
    def test_dinov2_missing_torch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _hide_imports(monkeypatch, "torch")
        with pytest.raises(ImportError, match=r"loci-stdb\[vision\]"):
            DINOv2Encoder(pretrained=False)

    def test_siglip_missing_backends(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _hide_imports(monkeypatch, "torch")
        with pytest.raises(ImportError, match=r"loci-stdb\[vision\]"):
            SigLIPEncoder()

    def test_onnx_missing_runtime(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        model = tmp_path / "encoder.onnx"
        model.write_bytes(b"not-a-real-model")
        _hide_imports(monkeypatch, "onnxruntime")
        with pytest.raises(ImportError, match=r"loci-stdb\[vision-onnx\]"):
            OnnxEncoder(model)

    def test_package_import_does_not_load_torch(self) -> None:
        import loci.encoders as encoders

        assert encoders.DINOv2Encoder is DINOv2EncoderDirect
        assert encoders.SigLIPEncoder is SigLIPEncoderDirect
        assert encoders.OnnxEncoder is OnnxEncoderDirect


class _FakeOrtInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeOrtSession:
    def get_inputs(self) -> list[_FakeOrtInput]:
        return [_FakeOrtInput("images")]

    def get_outputs(self) -> list[_FakeOrtInput]:
        return [_FakeOrtInput("embedding")]

    def run(self, _outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch = np.asarray(feeds["images"], dtype=np.float32)
        pooled = batch.mean(axis=(2, 3))
        pad = np.zeros((pooled.shape[0], DIM), dtype=np.float32)
        pad[:, :3] = pooled
        return [pad]


class TestOnnxEncoder:
    def test_injected_session_encodes_batch(self, tmp_path: Path) -> None:
        encoder = OnnxEncoder(tmp_path / "unused.onnx", input_size=8, session=_FakeOrtSession())
        assert encoder.dim == DIM
        vector = encoder.encode_image(_solid((255, 0, 0), size=8))
        assert vector.shape == (DIM,)
        assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)
        batch = encoder.encode_images([_solid((255, 0, 0), size=8), _solid((0, 0, 255), size=8)])
        assert batch.shape == (2, DIM)
        assert float(np.dot(batch[0], batch[1])) < 0.99

    def test_missing_model_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="ONNX model not found"):
            OnnxEncoder(tmp_path / "missing.onnx")

    def test_synthetic_onnx_graph(self, tmp_path: Path) -> None:
        pytest.importorskip("onnxruntime")
        path = tmp_path / "tiny.onnx"
        path.write_bytes(_TINY_ONNX)
        encoder = OnnxEncoder(path, input_size=8, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
        vector = encoder.encode_image(_solid((255, 0, 0), size=8))
        assert vector.shape == (3,)
        assert vector[0] > vector[1]
        batch = encoder.encode_images([_solid((255, 0, 0), size=8), _solid((0, 255, 0), size=8)])
        assert batch.shape == (2, 3)


class _DummyTorchTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._array = np.asarray(array, dtype=np.float32)

    def to(self, _device: str) -> _DummyTorchTensor:
        return self

    def detach(self) -> _DummyTorchTensor:
        return self

    def cpu(self) -> _DummyTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array

    def unsqueeze(self, _dim: int) -> _DummyTorchTensor:
        return _DummyTorchTensor(self._array[None, ...])

    @property
    def ndim(self) -> int:
        return int(self._array.ndim)


class _DummyTorch:
    class cuda:
        @staticmethod
        def is_available() -> bool:
            return False

    class inference_mode:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    @staticmethod
    def from_numpy(array: np.ndarray) -> _DummyTorchTensor:
        return _DummyTorchTensor(array)

    @staticmethod
    def cat(tensors: list[_DummyTorchTensor], dim: int = 0) -> _DummyTorchTensor:
        return _DummyTorchTensor(np.concatenate([t.numpy() for t in tensors], axis=dim))


class _DummyDinoModel:
    def to(self, _device: str) -> _DummyDinoModel:
        return self

    def eval(self) -> _DummyDinoModel:
        return self

    def __call__(self, tensor: _DummyTorchTensor) -> _DummyTorchTensor:
        batch = tensor.numpy()
        pooled = batch.mean(axis=(2, 3))
        out = np.zeros((pooled.shape[0], DIM), dtype=np.float32)
        out[:, :3] = pooled
        return _DummyTorchTensor(out)


class _DummySiglipModel:
    def to(self, _device: str) -> _DummySiglipModel:
        return self

    def eval(self) -> _DummySiglipModel:
        return self

    def encode_image(self, tensor: _DummyTorchTensor) -> _DummyTorchTensor:
        batch = tensor.numpy()
        if batch.ndim == 3:
            batch = batch[None, ...]
        pooled = batch.mean(axis=(2, 3))
        out = np.zeros((pooled.shape[0], DIM), dtype=np.float32)
        out[:, :3] = pooled
        return _DummyTorchTensor(out)

    def encode_text(self, tokens: Any) -> _DummyTorchTensor:
        text = tokens[0] if isinstance(tokens, list) else "mug"
        return _DummyTorchTensor(ColorEncoder().encode_text(str(text))[None, :])


class TestInjectedTorchEncoders:
    def test_dinov2_injected_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dummy_torch = _DummyTorch()
        monkeypatch.setattr(
            "loci.encoders.dinov2.require_module",
            lambda module, extra, feature: dummy_torch if module == "torch" else None,
        )
        encoder = DINOv2Encoder(image_size=8, pretrained=False, model=_DummyDinoModel())
        vector = encoder.encode_image(_solid((0, 255, 0), size=8))
        assert encoder.dim == DIM
        assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)
        batch = encoder.encode_images([_solid((0, 255, 0), size=8)])
        assert batch.shape == (1, DIM)

    def test_siglip_injected_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dummy_torch = _DummyTorch()
        monkeypatch.setattr(
            "loci.encoders.siglip.require_module",
            lambda module, extra, feature: dummy_torch if module == "torch" else None,
        )
        encoder = SigLIPEncoder(
            image_size=8,
            model=_DummySiglipModel(),
            preprocess=lambda image: _DummyTorchTensor(
                np.transpose(np.asarray(image, dtype=np.float32) / 255.0, (2, 0, 1))
            ),
            tokenizer=lambda texts: texts,
        )
        image_vec = encoder.encode_image(_solid((200, 20, 20), size=8))
        text_vec = encoder.encode_text("mug")
        assert image_vec.shape == (DIM,)
        assert text_vec.shape == (DIM,)
        batch = encoder.encode_images([_solid((200, 20, 20), size=8)])
        assert batch.shape == (1, DIM)


class TestObserveAndRecall:
    def test_loci_observe_image_and_recall_text(self) -> None:
        encoder = ColorEncoder()
        memory = Loci(encoder=encoder)
        memory.observe_image(
            (0.22, 0.30, 0.45), _solid((210, 30, 25)), t=T0, metadata={"label": "mug"}
        )
        memory.observe_image(
            (0.74, 0.62, 0.45), _solid((180, 180, 40)), t=T0 + 10, metadata={"label": "keys"}
        )
        hits = memory.recall_text("keys", limit=1)
        assert hits[0].metadata["label"] == "keys"
        assert hits[0].metadata["encoder"] == "stub:color"
        seen = encoder.encode_image(_solid((210, 30, 25)))
        novelty = memory.novelty((0.22, 0.30, 0.45), embedding=seen)
        assert novelty.score < 0.2

    def test_local_client_helpers(self) -> None:
        encoder = ColorEncoder()
        client = LocalLociClient(vector_size=DIM, decay_lambda=0.0)
        state_id = client.observe_image(
            (0.2, 0.3, 0.4), Image.fromarray(_solid((20, 40, 200))), t=T0, encoder=encoder
        )
        assert isinstance(state_id, str)
        hits = client.recall_text("glasses", encoder=encoder, limit=1)
        assert len(hits) == 1
        via_helper = recall_text(client, "glasses", encoder=encoder, limit=1)
        assert via_helper[0].id == hits[0].id

    def test_observe_image_helper_dispatches(self) -> None:
        encoder = ColorEncoder()
        memory = Loci(encoder=encoder)
        observe_image(memory, (0.5, 0.5, 0.5), _solid((10, 10, 10)), t=T0)
        assert memory.recall((0.5, 0.5, 0.5), limit=1)

    def test_recall_text_rejects_image_only_encoder(self) -> None:
        memory = Loci(encoder=ImageOnlyEncoder())
        memory.observe_image((0.1, 0.1, 0.1), _solid((1, 2, 3)), t=T0)
        with pytest.raises(TypeError, match="encode_text"):
            memory.recall_text("keys")

    def test_world_state_from_image(self) -> None:
        state = world_state_from_image(
            ColorEncoder(), (0.3, 0.4, 0.5), _solid((9, 8, 7)), t=T0, scene_id="lab"
        )
        assert state.scale_level == "frame"
        assert len(state.vector) == DIM
        assert state.scene_id == "lab"

    def test_anchor_memory_and_vlm_gate(self) -> None:
        encoder = ColorEncoder()
        anchors = AnchorMemory(AnchorPolicy(min_hits=2, min_persist_ms=0, novelty_threshold=0.35))
        first = observe_anchor_image(
            anchors, (0.25, 0.25, 0.25), _solid((200, 20, 20)), t=T0, encoder=encoder
        )
        second = observe_anchor_image(
            anchors, (0.25, 0.25, 0.25), _solid((200, 20, 20)), t=T0 + 1000, encoder=encoder
        )
        assert first is not None and second is not None
        state = world_state_from_image(
            encoder, (0.25, 0.25, 0.25), _solid((200, 20, 20)), t=T0 + 2000
        )
        scored = anchors.novelty(state)
        assert scored.score < 0.5

        calls: list[str] = []
        gate = NoveltyVLMGate(
            on_novelty=lambda *_args: calls.append("vlm") or "ok",
            trigger_threshold=0.25,
            reset_threshold=0.15,
            warmup_frames=1,
            vector_size=DIM,
        )
        warm = observe_gate_image(
            gate, _solid((200, 20, 20)), (0.25, 0.25, 0.25), T0, encoder=encoder
        )
        assert warm.triggered is False
        familiar = observe_gate_image(
            gate, _solid((200, 20, 20)), (0.25, 0.25, 0.25), T0 + 1000, encoder=encoder
        )
        assert familiar.triggered is False
        novel = observe_gate_image(
            gate, _solid((20, 20, 200)), (0.25, 0.25, 0.25), T0 + 2000, encoder=encoder
        )
        assert novel.triggered is True
        assert calls == ["vlm"]

    def test_backward_compatible_observe_embedding(self) -> None:
        memory = Loci(vector_size=4)
        memory.observe((0.2, 0.3, 0.4), t=T0, embedding=[1.0, 0.0, 0.0, 0.0])
        assert memory.recall((0.2, 0.3, 0.4), limit=1)
