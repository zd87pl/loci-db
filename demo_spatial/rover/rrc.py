"""Driver for the HiWonder RRC Lite controller board (MentorPi chassis), pure pyserial.

Protocol (HiWonder ``ros_robot_controller_sdk.py``, MentorPi-ROS branch ``MentorPi-M1``):
``0xAA 0x55 | func u8 | len u8 | data[len] | crc8``, little-endian, CRC-8/MAXIM
(reflected poly 0x8C, init 0) over ``func, len, data``.  1 Mbaud 8N1 over a CH9102
USB-serial (``1a86:55d4``, ``/dev/ttyACM*``).

Safety facts that shape this driver:

* DTR/RTS drive the STM32's BOOT0/RESET lines: both are forced low *before* ``open()``,
  otherwise a reset during motor start-up lands the board in its ROM bootloader.
* The firmware has no command watchdog: the last motor setpoint runs forever.  So
  :class:`Chassis` re-sends the setpoint at 20 Hz and sends stop-all when commands go
  stale, on ``close()``, and at interpreter exit.
* The board reports IMU (func 7, ~50 Hz: accel g, gyro deg/s) and battery (func 0,
  sub 0x04, mV, ~1 Hz) but no wheel encoder counts; odometry is commanded velocity +
  gyro (see :mod:`demo_spatial.rover.odometry`).
"""

from __future__ import annotations

import atexit
import contextlib
import glob
import logging
import math
import os
import struct
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

FUNC_SYS = 0
FUNC_LED = 1
FUNC_BUZZER = 2
FUNC_MOTOR = 3
FUNC_KEY = 6
FUNC_IMU = 7

MOTOR_TYPE_JGA27 = 0x02  # the profile HiWonder uses for Mecanum/Acker MentorPi

BAUD = 1_000_000


def _crc8_table() -> list[int]:
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x8C if c & 1 else c >> 1
        table.append(c)
    return table


_CRC = _crc8_table()


def crc8(data: bytes) -> int:
    c = 0
    for b in data:
        c = _CRC[c ^ b]
    return c


def frame(func: int, data: bytes) -> bytes:
    body = bytes([func, len(data)]) + data
    return b"\xaa\x55" + body + bytes([crc8(body)])


def motor_speeds_frame(rps: list[float]) -> bytes:
    """Sub-command 0x01: set several motors; ``rps[i]`` is motor id ``i`` (wire ids 0..3)."""
    data = bytearray([0x01, len(rps)])
    for i, v in enumerate(rps):
        data += struct.pack("<Bf", i, float(v))
    return frame(FUNC_MOTOR, bytes(data))


STOP_ALL = frame(FUNC_MOTOR, bytes([0x03, 0x0F]))


@dataclass
class ImuSample:
    t: float  # host monotonic seconds
    accel_g: tuple[float, float, float]
    gyro_dps: tuple[float, float, float]


class FrameParser:
    """Byte-stream state machine; yields ``(func, data)`` for CRC-valid frames."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.bad_crc = 0

    def feed(self, chunk: bytes):
        self.buf += chunk
        out = []
        b = self.buf
        while True:
            i = b.find(b"\xaa\x55")
            if i < 0:
                if len(b) > 1:
                    del b[:-1]
                break
            if i:
                del b[:i]
            if len(b) < 5:
                break
            func, n = b[2], b[3]
            if func >= 12:
                del b[:1]
                continue
            if len(b) < 5 + n:
                break
            body = bytes(b[2 : 4 + n])
            if crc8(body) != b[4 + n]:
                self.bad_crc += 1
                del b[:1]
                continue
            out.append((func, body[2:]))
            del b[: 5 + n]
        return out


class RRCBoard:
    """Serial link + reader thread.  Keeps only the newest IMU / battery report."""

    def __init__(self, port: str, baud: int = BAUD) -> None:
        self.baud = baud
        self.port_name = port
        self._s = self._open(port)
        self.link_ok = True
        self.reconnects = 0
        self._wlock = threading.Lock()
        self._parser = FrameParser()
        self.imu: ImuSample | None = None
        self.imu_count = 0
        self.battery_mv: int | None = None
        self.func_counts: dict[int, int] = {}
        self.keys: list[tuple[int, int]] = []
        self._imu_listeners: list = []
        self._stop = threading.Event()
        self._rx = threading.Thread(target=self._read_loop, name="rrc-rx", daemon=True)
        self._rx.start()

    def _open(self, port: str):
        import serial  # pyserial

        s = serial.Serial(None, self.baud, timeout=0.05)
        s.rts = False  # BOOT0/RESET: low *before* open, or a reset lands in the bootloader
        s.dtr = False
        s.port = port
        s.open()
        return s

    @staticmethod
    def find_port() -> str | None:
        """The board by USB id (CH9102 1a86:55d4 "USB Single Serial"), wherever it re-enumerated."""
        for p in sorted(glob.glob("/dev/serial/by-id/*USB_Single_Serial*")):
            return os.path.realpath(p)
        espressif = {os.path.realpath(p) for p in glob.glob("/dev/serial/by-id/*Espressif*")}
        return next((p for p in sorted(glob.glob("/dev/ttyACM*")) if p not in espressif), None)

    def _reconnect(self) -> bool:
        """Reopen after a USB drop and stop the motors at once: the firmware keeps running the
        last setpoint, so nothing else can stop the wheels until the link is back."""
        with contextlib.suppress(Exception):
            self._s.close()
        port = self.find_port() or self.port_name
        try:
            s = self._open(port)
        except Exception as exc:
            logger.warning("rrc reopen %s failed: %s", port, exc)
            return False
        with self._wlock:
            self._s = s
            self.port_name = port
            for _ in range(3):
                s.write(STOP_ALL)
            s.write(frame(FUNC_MOTOR, bytes([0x05, MOTOR_TYPE_JGA27])))
        self.reconnects += 1
        self.link_ok = True
        logger.warning("rrc link back on %s (reconnect %d), motors stopped", port, self.reconnects)
        return True

    # -- write side -------------------------------------------------------------------
    def write(self, raw: bytes) -> None:
        with self._wlock:
            try:
                self._s.write(raw)
            except Exception:
                self.link_ok = False  # the reader thread reopens the port
                raise

    def set_motor_type(self, motor_type: int = MOTOR_TYPE_JGA27) -> None:
        self.write(frame(FUNC_MOTOR, bytes([0x05, motor_type])))

    def set_motor_rps(self, rps: list[float]) -> None:
        self.write(motor_speeds_frame(rps))

    def stop_motors(self) -> None:
        self.write(STOP_ALL)

    def buzzer(
        self, freq: int = 1900, on_s: float = 0.05, off_s: float = 0.01, repeat: int = 1
    ) -> None:
        self.write(
            frame(
                FUNC_BUZZER,
                struct.pack("<HHHH", int(freq), int(on_s * 1000), int(off_s * 1000), int(repeat)),
            )
        )

    def on_imu(self, fn) -> None:
        self._imu_listeners.append(fn)

    # -- read side --------------------------------------------------------------------
    def _read_loop(self) -> None:
        while not self._stop.is_set():
            if not self.link_ok:
                if not self._reconnect():
                    time.sleep(0.5)
                continue
            try:
                chunk = self._s.read(256)
            except Exception as exc:  # unplugged / re-enumerated
                logger.error("rrc read failed: %s", exc)
                self.link_ok = False
                continue
            if not chunk:
                continue
            for func, data in self._parser.feed(chunk):
                self.func_counts[func] = self.func_counts.get(func, 0) + 1
                if func == FUNC_IMU and len(data) >= 24:
                    ax, ay, az, gx, gy, gz = struct.unpack("<6f", data[:24])
                    s = ImuSample(time.monotonic(), (ax, ay, az), (gx, gy, gz))
                    self.imu = s
                    self.imu_count += 1
                    for fn in self._imu_listeners:
                        try:
                            fn(s)
                        except Exception:
                            logger.exception("imu listener failed")
                elif func == FUNC_SYS and len(data) >= 3 and data[0] == 0x04:
                    self.battery_mv = struct.unpack("<H", data[1:3])[0]
                elif func == FUNC_KEY and len(data) >= 2:
                    self.keys.append((data[0], data[1]))
                    del self.keys[:-20]

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(Exception):  # best effort: the link may already be gone
            self.stop_motors()
            time.sleep(0.02)
            self.stop_motors()
        with contextlib.suppress(Exception):
            self._s.close()


# ---------------------------------------------------------------------------------------
# Mecanum kinematics (HiWonder controller/mecanum.py, live-path dimensions)
# ---------------------------------------------------------------------------------------
WHEELBASE_M = 0.1368
TRACK_M = 0.1446
WHEEL_D_M = 0.065

MAX_VX = 0.35
MAX_VY = 0.35
MAX_WZ = 1.2


def mecanum_rps(vx: float, vy: float, wz: float) -> list[float]:
    """Body twist (m/s, m/s, rad/s; x forward, y left, z up) -> wire motor rps M1..M4.

    M1 front-left, M2 rear-left, M3 front-right, M4 rear-right; left side mirrored.
    """
    k = (WHEELBASE_M + TRACK_M) / 2.0
    m1 = vx - vy - wz * k
    m2 = vx + vy - wz * k
    m3 = vx + vy + wz * k
    m4 = vx - vy + wz * k
    circ = math.pi * WHEEL_D_M
    return [v / circ for v in (-m1, -m2, m3, m4)]


def _clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


class Chassis:
    """Velocity interface with a 20 Hz keep-alive and a dead-man timeout.

    ``drive(vx, vy, wz)`` must be called again within ``timeout_s`` or the car stops.
    ``listeners`` get ``(t_monotonic, vx, vy, wz)`` of what is actually commanded, which
    is what odometry integrates.
    """

    def __init__(
        self,
        board: RRCBoard,
        *,
        timeout_s: float = 0.6,
        rate_hz: float = 20.0,
        max_vx: float = MAX_VX,
        max_vy: float = MAX_VY,
        max_wz: float = MAX_WZ,
    ) -> None:
        self.board = board
        self.timeout_s = timeout_s
        self.period = 1.0 / rate_hz
        self.limits = (max_vx, max_vy, max_wz)
        self._cmd = (0.0, 0.0, 0.0)
        self._cmd_t = 0.0
        self._applied = (0.0, 0.0, 0.0)
        self._lock = threading.Lock()
        self.listeners: list = []
        self.estopped = False
        self._stop = threading.Event()
        board.set_motor_type(MOTOR_TYPE_JGA27)
        board.stop_motors()
        self._th = threading.Thread(target=self._loop, name="chassis", daemon=True)
        self._th.start()
        atexit.register(self.close)

    def drive(self, vx: float, vy: float, wz: float) -> None:
        mx, my, mw = self.limits
        with self._lock:
            self._cmd = (_clamp(vx, mx), _clamp(vy, my), _clamp(wz, mw))
            self._cmd_t = time.monotonic()

    def stop(self) -> None:
        with self._lock:
            self._cmd = (0.0, 0.0, 0.0)
            self._cmd_t = time.monotonic()

    def estop(self, on: bool = True) -> None:
        self.estopped = bool(on)
        self.stop()

    @property
    def commanded(self) -> tuple[float, float, float]:
        return self._applied

    def _loop(self) -> None:
        was_moving = False
        while not self._stop.is_set():
            t = time.monotonic()
            with self._lock:
                cmd = self._cmd
                stale = t - self._cmd_t > self.timeout_s
            if stale or self.estopped:
                cmd = (0.0, 0.0, 0.0)
            moving = any(abs(c) > 1e-4 for c in cmd)
            try:
                if moving:
                    self.board.set_motor_rps(mecanum_rps(*cmd))
                elif was_moving or int(t * 2) % 2 == 0:
                    self.board.stop_motors()
            except Exception as exc:
                logger.error("chassis write failed: %s", exc)
            was_moving = moving
            self._applied = cmd
            for fn in self.listeners:
                try:
                    fn(t, *cmd)
                except Exception:
                    logger.exception("chassis listener failed")
            time.sleep(max(0.0, self.period - (time.monotonic() - t)))

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        with contextlib.suppress(Exception):
            self.board.stop_motors()
