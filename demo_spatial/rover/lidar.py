"""Oradar MS200 (and LD06/LD19-compatible) 2D lidar reader, pure pyserial.

Wire format (Oradar MS200 manual A0 / ``ordlidar_protocol.h``; identical to LDROBOT LD06):
47-byte frames ``54 2C | speed u16 deg/s | start u16 0.01deg | 12 x (dist u16 mm, intensity u8)
| end u16 0.01deg | timestamp u16 ms | crc8`` at 230400 baud; CRC-8 poly 0x4D, init 0.
Angles grow clockwise seen from above with 0 deg at the housing arrow.  :class:`Scan`
converts to the robot convention (counter-clockwise radians) and bins every revolution into
a fixed number of beams, which scan matching and the web view both expect.
"""

from __future__ import annotations

import contextlib
import logging
import math
import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

BAUD = 230400
FRAME_LEN = 47
N_BEAMS = 450  # 0.8 deg at 10 Hz


def _table() -> list[int]:
    t = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c << 1) ^ 0x4D) & 0xFF if c & 0x80 else (c << 1) & 0xFF
        t.append(c)
    return t


_T = _table()


def crc8(data: bytes) -> int:
    c = 0
    for x in data:
        c = _T[c ^ x]
    return c


@dataclass
class Scan:
    """One revolution.  ``ranges[i]`` is metres at angle ``angle_min + i*angle_inc`` (CCW,
    radians, laser frame: x forward, y left); ``inf`` where there was no return."""

    t: float  # host monotonic seconds at revolution end
    ranges: np.ndarray
    intensities: np.ndarray
    rate_hz: float
    angle_min: float = 0.0
    angle_inc: float = 2 * math.pi / N_BEAMS
    points: int = 0

    def xy(self, max_range: float = 8.0) -> np.ndarray:
        """Valid returns as an (N, 2) array in the laser frame."""
        ok = np.isfinite(self.ranges) & (self.ranges < max_range)
        a = self.angle_min + np.arange(len(self.ranges))[ok] * self.angle_inc
        r = self.ranges[ok]
        return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


@dataclass
class _Acc:
    ranges: np.ndarray = field(default_factory=lambda: np.full(N_BEAMS, np.inf))
    inten: np.ndarray = field(default_factory=lambda: np.zeros(N_BEAMS))
    points: int = 0


class FrameDecoder:
    """Bytes -> revolutions.  ``feed`` returns a list of finished ``(ranges, intensities,
    speed_dps, points)`` tuples."""

    def __init__(
        self,
        n_beams: int = N_BEAMS,
        min_range: float = 0.05,
        max_range: float = 12.0,
        yaw_offset_rad: float = 0.0,
        clockwise: bool = True,
    ) -> None:
        self.n = n_beams
        self.min_r = min_range
        self.max_r = max_range
        self.yaw_offset = yaw_offset_rad
        self.cw = clockwise
        self.buf = bytearray()
        self.acc = _Acc(np.full(n_beams, np.inf), np.zeros(n_beams), 0)
        self.last_deg: float | None = None
        self.frames = 0
        self.bad_crc = 0

    def feed(self, chunk: bytes):
        out = []
        b = self.buf
        b += chunk
        while True:
            i = b.find(b"\x54\x2c")
            if i < 0:
                if len(b) > 1:
                    del b[:-1]
                break
            if len(b) - i < FRAME_LEN:
                if i:
                    del b[:i]
                break
            f = bytes(b[i : i + FRAME_LEN])
            if crc8(f[:46]) != f[46]:
                self.bad_crc += 1
                del b[: i + 1]
                continue
            del b[: i + FRAME_LEN]
            self.frames += 1
            speed, start = struct.unpack_from("<HH", f, 2)
            end, _ts = struct.unpack_from("<HH", f, 42)
            step = ((end + 36000 - start) % 36000) / 11.0
            for k in range(12):
                d, q = struct.unpack_from("<HB", f, 6 + 3 * k)
                deg = ((start + k * step) / 100.0) % 360.0
                if self.last_deg is not None and deg < self.last_deg - 180.0:
                    a = self.acc
                    out.append((a.ranges, a.inten, speed, a.points))
                    self.acc = _Acc(np.full(self.n, np.inf), np.zeros(self.n), 0)
                self.last_deg = deg
                r = d / 1000.0
                if q <= 15 or not (self.min_r <= r <= self.max_r):
                    continue
                th = (-math.radians(deg) if self.cw else math.radians(deg)) + self.yaw_offset
                j = int(round((th % (2 * math.pi)) / (2 * math.pi) * self.n)) % self.n
                a = self.acc
                if r < a.ranges[j]:
                    a.ranges[j] = r
                    a.inten[j] = q
                a.points += 1
        return out


class Lidar:
    """Reader thread; ``latest`` is the newest :class:`Scan`, listeners get every scan."""

    def __init__(self, port: str, *, yaw_offset_rad: float = 0.0, baud: int = BAUD) -> None:
        import serial

        self._s = serial.Serial(port, baud, timeout=0.1)
        self.port_name = port
        self.dec = FrameDecoder(yaw_offset_rad=yaw_offset_rad)
        self.latest: Scan | None = None
        self.scans = 0
        self.listeners: list = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name="lidar", daemon=True)
        self._th.start()

    def start_motor(self) -> None:
        self._s.write(bytes.fromhex("a5f5a2c10181b331f2"))

    def standby(self) -> None:
        self._s.write(bytes.fromhex("a5f5a2c10180b231f2"))

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                chunk = self._s.read(1024)
            except Exception as exc:
                logger.error("lidar read failed: %s", exc)
                time.sleep(0.5)
                continue
            if not chunk:
                continue
            for ranges, inten, speed, pts in self.dec.feed(chunk):
                sc = Scan(time.monotonic(), ranges, inten, speed / 360.0, points=pts)
                self.latest = sc
                self.scans += 1
                for fn in self.listeners:
                    try:
                        fn(sc)
                    except Exception:
                        logger.exception("lidar listener failed")

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(Exception):
            self._s.close()
