"""COCO-80 object detector on the Pi CPU: YOLOv8n exported to ONNX, onnxruntime.

Export (on a machine with ultralytics): ``YOLO("yolov8n.pt").export(format="onnx", imgsz=416,
opset=17)``; on the Pi 5 one 416 px frame takes ~64 ms.  Output ``(1, 84, N)``: 4 box values
(cx, cy, w, h in input pixels) + 80 class scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

COCO80 = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


@dataclass
class Box:
    label: str
    label_id: int
    score: float
    x0: float
    y0: float
    x1: float
    y1: float


class YoloOnnx:
    def __init__(self, path: str, *, conf: float = 0.4, iou: float = 0.5, threads: int = 3) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shp = self.sess.get_inputs()[0].shape
        self.size = int(shp[2]) if isinstance(shp[2], int) else 416
        self.conf = conf
        self.iou = iou
        self.allowed: set[int] | None = None

    def set_classes(self, names: list[str] | None) -> None:
        if not names:
            self.allowed = None
            return
        want = {n.strip().lower() for n in names}
        self.allowed = {i for i, n in enumerate(COCO80) if n in want}

    def __call__(self, bgr: np.ndarray) -> list[Box]:
        h, w = bgr.shape[:2]
        s = self.size
        r = min(s / w, s / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        px, py = (s - nw) // 2, (s - nh) // 2
        canvas = np.full((s, s, 3), 114, np.uint8)
        canvas[py : py + nh, px : px + nw] = cv2.resize(
            bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: x})[0][0]  # (84, N)
        scores = out[4:]
        cls = scores.argmax(axis=0)
        conf = scores[cls, np.arange(scores.shape[1])]
        keep = conf >= self.conf
        if self.allowed is not None:
            keep &= np.isin(cls, list(self.allowed))
        if not keep.any():
            return []
        b = out[:4, keep].T
        conf, cls = conf[keep], cls[keep]
        x0 = (b[:, 0] - b[:, 2] / 2 - px) / r
        y0 = (b[:, 1] - b[:, 3] / 2 - py) / r
        bw, bh = b[:, 2] / r, b[:, 3] / r
        rects = np.stack([x0, y0, bw, bh], axis=1)
        idx = cv2.dnn.NMSBoxesBatched(
            rects.tolist(), conf.tolist(), cls.tolist(), self.conf, self.iou
        )
        boxes = []
        for i in np.array(idx).reshape(-1):
            rx, ry, rw, rh = (float(v) for v in rects[i])
            X0, Y0 = max(0.0, rx), max(0.0, ry)
            X1, Y1 = min(float(w), rx + rw), min(float(h), ry + rh)
            boxes.append(Box(COCO80[int(cls[i])], int(cls[i]), float(conf[i]), X0, Y0, X1, Y1))
        return boxes
