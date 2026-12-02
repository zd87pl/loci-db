"""Angstrong HP60C (MentorPi "3D depth camera", USB 3482:6723) over plain V4L2, no vendor SDK.

The 640x642 MJPG mode is a composite buffer, verified on our unit (2026-12-01):

* bytes ``0..2559``: header.  float32 words 2-5 = depth fx, fy, cx, cy; words 11-14 = colour
  fx, fy, cx, cy; words 20-28 = R, 29-31 = t (mm), ``P_colour = R P_depth + t``; u32 word 274
  (byte 1096) = JPEG length ``L``.
* bytes ``2560 .. 2560+L``: 640x480 colour JPEG.
* the next 614,400 bytes: uint16 depth stored as 640 rows x 480 columns; on this unit
  ``np.rot90(d, 1)`` makes it upright (480x640) and aligned with the colour image.  Units are
  1/16 mm: ``mm = (v + 8) >> 4``; 0 = no data.  Every frame is exactly ``L + 617472`` bytes.

OpenCV returns the raw buffer when ``CAP_PROP_CONVERT_RGB`` is 0.
"""

from __future__ import annotations

import glob
import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)

HEADER = 2560
DEPTH_BYTES = 640 * 480 * 2
FRAME_EXTRA = 617472  # frame length - JPEG length


@dataclass
class RgbdFrame:
    t: float  # host monotonic s at capture
    unix_ms: int
    seq: int
    bgr: np.ndarray  # 480x640x3
    depth_mm: np.ndarray  # 480x640 int32, 0 = none
    K_color: np.ndarray  # 3x3
    K_depth: np.ndarray  # 3x3
    jpeg: bytes


def _K(w: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = (float(v) for v in w)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def decode(
    buf: bytes, *, depth_rot: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bytes] | None:
    if len(buf) < HEADER + DEPTH_BYTES:
        return None
    L = int(np.frombuffer(buf[1096:1100], "<u4")[0])
    if L <= 0 or len(buf) < HEADER + L + DEPTH_BYTES:
        return None
    w = np.frombuffer(buf[:1024], "<f4")
    jpeg = bytes(buf[HEADER : HEADER + L])
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    raw = np.frombuffer(buf[HEADER + L : HEADER + L + DEPTH_BYTES], "<u2").reshape(640, 480)
    d = np.rot90(raw, depth_rot)
    mm = (d.astype(np.int32) + 8) >> 4
    return bgr, np.ascontiguousarray(mm), _K(w[11:15]), _K(w[2:6]), jpeg


def find_device() -> str | None:
    for dev in sorted(
        glob.glob("/dev/video*"), key=lambda p: int(p.replace("/dev/video", "") or 0)
    ):
        try:
            with open(f"/sys/class/video4linux/{dev.rsplit('/', 1)[1]}/name") as f:
                name = f.read()
        except OSError:
            continue
        if "ZNX" in name or "ASJ" in name:
            return dev
    return None


class Hp60cCamera:
    """Capture thread keeping the newest decoded frame."""

    def __init__(self, device: str | None = None, *, depth_rot: int = 1) -> None:
        self.device = device or find_device() or "/dev/video0"
        self.depth_rot = depth_rot
        self.latest: RgbdFrame | None = None
        self.frames = 0
        self.errors = 0
        self.reconnects = 0
        self.fps = 0.0
        self.error: str | None = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name="hp60c", daemon=True)

    def start(self) -> None:
        self._th.start()

    def _open(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 642)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self) -> None:
        cap = None
        t_fps, n_fps = time.monotonic(), 0
        while not self._stop.is_set():
            if cap is None or not cap.isOpened():
                dev = find_device() or self.device
                self.device = dev
                cap = self._open()
                if not cap.isOpened():
                    self.error = f"cannot open {dev}"
                    time.sleep(1.0)
                    continue
                self.reconnects += 1
            ok, raw = cap.read()
            if not ok or raw is None:
                self.errors += 1
                self.error = "read failed"
                cap.release()
                cap = None
                time.sleep(0.5)
                continue
            t = time.monotonic()
            out = decode(raw.tobytes(), depth_rot=self.depth_rot)
            if out is None:
                self.errors += 1
                continue
            bgr, mm, Kc, Kd, jpeg = out
            self.frames += 1
            n_fps += 1
            if t - t_fps >= 2.0:
                self.fps = n_fps / (t - t_fps)
                t_fps, n_fps = t, 0
            self.error = None
            fr = RgbdFrame(t, int(time.time() * 1000), self.frames, bgr, mm, Kc, Kd, jpeg)
            with self._cond:
                self.latest = fr
                self._cond.notify_all()
        if cap is not None:
            cap.release()

    def wait(self, after_seq: int, timeout: float = 1.0) -> RgbdFrame | None:
        with self._cond:
            self._cond.wait_for(
                lambda: self.latest is not None and self.latest.seq > after_seq, timeout
            )
            fr = self.latest
        return fr if fr is not None and fr.seq > after_seq else None

    def stop(self) -> None:
        self._stop.set()


def box_xyz(
    fr: RgbdFrame,
    box_px: tuple[float, float, float, float],
    *,
    shrink: float = 0.5,
    min_mm: int = 200,
    max_mm: int = 5000,
) -> tuple[float, float, float] | None:
    """Metric centre of a colour-image box in the OpenCV colour camera frame (m), or None.

    The box is mapped into the depth image through both intrinsics (the depth camera sits
    ~12 mm from the colour camera with R ~ I; the parallax is ignored), its central
    ``shrink`` fraction is sampled, and the median valid depth is used.
    """
    x0, y0, x1, y1 = box_px
    Kc, Kd = fr.K_color, fr.K_depth
    cxm, cym = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) * shrink / 2, (y1 - y0) * shrink / 2

    def to_depth(u, v):
        xn, yn = (u - Kc[0, 2]) / Kc[0, 0], (v - Kc[1, 2]) / Kc[1, 1]
        return xn * Kd[0, 0] + Kd[0, 2], yn * Kd[1, 1] + Kd[1, 2]

    u0, v0 = to_depth(cxm - hw, cym - hh)
    u1, v1 = to_depth(cxm + hw, cym + hh)
    H, W = fr.depth_mm.shape
    a, b = max(0, int(u0)), min(W, int(np.ceil(u1)) + 1)
    c, d = max(0, int(v0)), min(H, int(np.ceil(v1)) + 1)
    if a >= b or c >= d:
        return None
    patch = fr.depth_mm[c:d, a:b]
    vals = patch[(patch >= min_mm) & (patch <= max_mm)]
    if vals.size < max(6, patch.size * 0.08):
        return None
    z = float(np.median(vals)) / 1000.0
    x = (cxm - Kc[0, 2]) / Kc[0, 0] * z
    y = (cym - Kc[1, 2]) / Kc[1, 1] * z
    return (x, y, z)
