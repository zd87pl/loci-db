"""The MentorPi rover: chassis + lidar + odometry + SLAM + gamepad, one object.

Odometry has no wheel encoders (the RRC Lite firmware reports none): translation is the
commanded body velocity integrated at 20 Hz, yaw rate is the board gyro (bias removed at
start-up) when it is available, else the commanded yaw rate.  The scan matcher corrects both.
"""

from __future__ import annotations

import bisect
import contextlib
import fcntl
import glob
import logging
import math
import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .lidar import Lidar, Scan
from .rrc import Chassis, RRCBoard
from .slam import GridSlam, SlamConfig, wrap

logger = logging.getLogger(__name__)


def _env_float(env, key, default):
    try:
        return float(env.get(key, default))
    except (TypeError, ValueError):
        return float(default)


@dataclass
class RoverConfig:
    rrc_port: str = "auto"
    lidar_port: str = "auto"
    lidar_yaw_deg: float = 0.0  # added to every beam angle (housing arrow vs robot forward)
    lidar_x_m: float = 0.0
    lin_scale: float = 1.0
    ang_scale: float = 1.0
    use_gyro: bool = True
    gyro_sign: float = 1.0
    max_vx: float = 0.30
    max_wz: float = 1.0
    gamepad: bool = True
    map_path: str = ""
    cam_xyz_m: tuple[float, float, float] = (0.09, 0.0, 0.12)
    cam_pitch_deg: float = 0.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, env) -> RoverConfig:
        cam = tuple(
            float(v)
            for v in (env.get("LOCI_ROVER_CAM_XYZ", "0.09,0,0.12") or "0.09,0,0.12").split(",")
        )
        return cls(
            rrc_port=env.get("LOCI_ROVER_RRC_PORT", "auto") or "auto",
            lidar_port=env.get("LOCI_ROVER_LIDAR_PORT", "auto") or "auto",
            lidar_yaw_deg=_env_float(env, "LOCI_ROVER_LIDAR_YAW_DEG", 0.0),
            lidar_x_m=_env_float(env, "LOCI_ROVER_LIDAR_X_M", 0.0),
            lin_scale=_env_float(env, "LOCI_ROVER_LIN_SCALE", 1.0),
            ang_scale=_env_float(env, "LOCI_ROVER_ANG_SCALE", 1.0),
            use_gyro=(env.get("LOCI_ROVER_USE_GYRO", "1") or "1") not in ("0", "false", "no"),
            gyro_sign=_env_float(env, "LOCI_ROVER_GYRO_SIGN", 1.0),
            max_vx=_env_float(env, "LOCI_ROVER_MAX_VX", 0.30),
            max_wz=_env_float(env, "LOCI_ROVER_MAX_WZ", 1.0),
            gamepad=(env.get("LOCI_ROVER_GAMEPAD", "1") or "1") not in ("0", "false", "no"),
            map_path=env.get("LOCI_ROVER_MAP", "") or "",
            cam_xyz_m=(cam + (0.0, 0.0, 0.0))[:3],  # type: ignore[arg-type]
            cam_pitch_deg=_env_float(env, "LOCI_ROVER_CAM_PITCH_DEG", 0.0),
        )


def find_ports() -> tuple[str | None, str | None]:
    """(rrc, lidar) by USB id: the RRC Lite is a CH9102 (1a86:55d4, ttyACM); the MentorPi
    lidar adapter is a CH340 (1a86:7523, ttyUSB).  Falls back to probing nothing."""
    rrc = lidar = None
    for p in sorted(glob.glob("/dev/serial/by-id/*")):
        if "USB_Single_Serial" in p:
            rrc = rrc or os.path.realpath(p)
        elif "USB_Serial" in p:
            lidar = lidar or os.path.realpath(p)
    # never the LOCUS board (Espressif USB Serial/JTAG is a ttyACM too)
    espressif = {os.path.realpath(p) for p in glob.glob("/dev/serial/by-id/*Espressif*")}
    rrc = rrc or next((p for p in sorted(glob.glob("/dev/ttyACM*")) if p not in espressif), None)
    lidar = lidar or next(iter(sorted(glob.glob("/dev/ttyUSB*"))), None)
    return rrc, lidar


class Odometry:
    """Accumulates the body-frame motion since the last :meth:`take`."""

    def __init__(self, cfg: RoverConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._dx = self._dy = self._dth = 0.0
        self._t: float | None = None
        self._cmd = (0.0, 0.0, 0.0)
        self.gyro_bias = 0.0
        self._gyro_wz: float | None = None
        self._gyro_t = 0.0
        self._bias_samples: list[float] = []
        self.calibrated = False

    def on_imu(self, s) -> None:
        gz = math.radians(s.gyro_dps[2]) * self.cfg.gyro_sign
        if not self.calibrated:
            self._bias_samples.append(gz)
            if len(self._bias_samples) >= 60:
                self.gyro_bias = float(np.median(self._bias_samples))
                self.calibrated = True
                logger.info("gyro bias %.4f rad/s", self.gyro_bias)
            return
        with self._lock:
            self._gyro_wz = gz - self.gyro_bias
            self._gyro_t = s.t

    def on_cmd(self, t: float, vx: float, vy: float, wz: float) -> None:
        with self._lock:
            if self._t is not None:
                dt = min(0.2, t - self._t)
                cvx, cvy, cwz = self._cmd
                gyro_ok = self.cfg.use_gyro and self._gyro_wz is not None and t - self._gyro_t < 0.3
                w = self._gyro_wz if gyro_ok else cwz * self.cfg.ang_scale
                if not any(abs(c) > 1e-4 for c in self._cmd) and gyro_ok and abs(w) < 0.02:
                    w = 0.0  # parked: ignore gyro noise
                th = self._dth + 0.5 * w * dt
                c, s_ = math.cos(th), math.sin(th)
                vxs, vys = cvx * self.cfg.lin_scale, cvy * self.cfg.lin_scale
                self._dx += (c * vxs - s_ * vys) * dt
                self._dy += (s_ * vxs + c * vys) * dt
                self._dth += w * dt
            self._t = t
            self._cmd = (vx, vy, wz)

    def take(self) -> tuple[float, float, float]:
        with self._lock:
            d = (self._dx, self._dy, self._dth)
            self._dx = self._dy = self._dth = 0.0
            return d


class Gamepad:
    """Raw evdev reader (no python-evdev needed).  Left stick drives and strafes; the right stick
    X turns (ABS_RX on XInput pads, ABS_Z on the MentorPi's SHANWAN pad).  Start/Select/Mode
    toggle the e-stop via ``on_button``.

    Safety rules (the board has no watchdog, so this loop *is* the dead-man for the pad):

    * the turn axis is chosen once per device from its capabilities, never from which axes have
      reported so far, so a trigger (ABS_Z on XInput pads) is never read as a turn;
    * a deflected stick is re-sent at 10 Hz only while input keeps arriving: after
      ``STALE_S`` without any event (pad asleep, out of range, battery dead while the USB
      receiver stays plugged in) the car is stopped and nothing is sent until a fresh event;
    * returning the sticks to centre sends one explicit stop instead of coasting to the
      chassis timeout.
    """

    EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
    ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RZ = 0, 1, 2, 3, 5
    STALE_S = 2.0

    def __init__(self, on_twist, on_button=None, name_hint: str = "") -> None:
        self.on_twist = on_twist
        self.on_button = on_button
        self.name_hint = name_hint.lower()
        self.axes: dict[int, float] = {}
        self.info: dict[int, tuple[int, int]] = {}
        self.turn_code: int | None = None
        self.device: str | None = None
        self.name: str | None = None
        self.last_event = 0.0
        self.stale_stops = 0
        self.buttons: deque = deque(maxlen=20)
        self.active = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._loop, name="gamepad", daemon=True).start()
        threading.Thread(target=self._tick, name="gamepad-tick", daemon=True).start()

    @staticmethod
    def _abs_caps(ev_dir: str) -> set[int]:
        """ABS codes the device declares (sysfs bitmask, 64-bit words, most significant first)."""
        try:
            with open(ev_dir + "/device/capabilities/abs") as f:
                words = f.read().split()
        except OSError:
            return set()
        bits = 0
        for w in words:
            bits = (bits << 64) | int(w, 16)
        return {i for i in range(64) if bits >> i & 1}

    @classmethod
    def _find(cls) -> tuple[str, str, set[int]] | None:
        for ev in sorted(glob.glob("/sys/class/input/event*")):
            try:
                with open(ev + "/device/name") as f:
                    name = f.read().strip()
            except OSError:
                continue
            caps = cls._abs_caps(ev)
            if {cls.ABS_X, cls.ABS_Y} <= caps and any(
                k in name.lower()
                for k in ("gamepad", "joystick", "controller", "x-box", "xbox", "shanwan", "pad")
            ):
                return "/dev/input/" + ev.rsplit("/", 1)[1], name, caps
        return None

    @classmethod
    def pick_turn_axis(cls, caps: set[int]) -> int | None:
        """XInput layout (ABS_RX present): right stick X = ABS_RX, ABS_Z is a trigger.
        Android/DirectInput layout (no ABS_RX): right stick X = ABS_Z, Y = ABS_RZ."""
        if cls.ABS_RX in caps:
            return cls.ABS_RX
        if cls.ABS_Z in caps:
            return cls.ABS_Z
        return None

    def _absinfo(self, fd: int, code: int) -> tuple[int, int]:
        buf = bytearray(24)
        req = (2 << 30) | (24 << 16) | (ord("E") << 8) | (0x40 + code)  # EVIOCGABS
        try:
            fcntl.ioctl(fd, req, buf)
            _v, lo, hi, *_ = struct.unpack("6i", buf)
            if hi > lo:
                return lo, hi
        except OSError:
            pass
        return 0, 255

    def norm(self, code: int | None) -> float:
        if code is None:
            return 0.0
        v = self.axes.get(code)
        if v is None:
            return 0.0
        lo, hi = self.info.get(code, (0, 255))
        x = (2.0 * (v - lo) / (hi - lo)) - 1.0
        return 0.0 if abs(x) < 0.12 else max(-1.0, min(1.0, x))

    def twist(self) -> tuple[float, float, float]:
        return (-self.norm(self.ABS_Y), -self.norm(self.ABS_X), -self.norm(self.turn_code))

    def _loop(self) -> None:
        fmt = "llHHi"
        size = struct.calcsize(fmt)
        while not self._stop.is_set():
            found = self._find()
            if not found:
                self.active = False
                time.sleep(2.0)
                continue
            self.device, self.name, caps = found
            try:
                fd = os.open(self.device, os.O_RDONLY)
            except OSError as exc:
                logger.warning("gamepad %s: %s", self.device, exc)
                time.sleep(2.0)
                continue
            with self._lock:
                self.info = {c: self._absinfo(fd, c) for c in caps if c < 8}
                self.turn_code = self.pick_turn_axis(caps)
                self.axes.clear()
            self.active = True
            logger.info("gamepad %s (%s), turn axis %s", self.device, self.name, self.turn_code)
            try:
                while not self._stop.is_set():
                    data = os.read(fd, size * 16)
                    if not data:
                        break
                    for i in range(0, len(data) - size + 1, size):
                        _s, _us, typ, code, val = struct.unpack_from(fmt, data, i)
                        if typ == self.EV_ABS:
                            with self._lock:
                                self.axes[code] = val
                        elif typ == self.EV_KEY and val == 1:
                            self.buttons.append(code)
                            if self.on_button:
                                self.on_button(code)
                        self.last_event = time.monotonic()
            except OSError:
                pass
            finally:
                os.close(fd)
                self.active = False
                with self._lock:
                    self.axes.clear()
                self.on_twist(0.0, 0.0, 0.0, source="gamepad")

    def _tick(self) -> None:
        moving = False  # we are the ones keeping the car moving
        while not self._stop.is_set():
            time.sleep(0.1)
            if not self.active:
                moving = False
                continue
            with self._lock:
                vx, vy, wz = self.twist()
            deflected = bool(vx or vy or wz)
            stale = time.monotonic() - self.last_event > self.STALE_S
            if deflected and not stale:
                self.on_twist(vx, vy, wz, source="gamepad")
                moving = True
            elif moving:
                # sticks back to centre, or the pad went silent mid-drive: stop now
                self.on_twist(0.0, 0.0, 0.0, source="gamepad")
                if stale and deflected:
                    self.stale_stops += 1
                    logger.warning(
                        "gamepad silent for %.1f s with a stick deflected: stopped", self.STALE_S
                    )
                moving = False

    def stop(self) -> None:
        self._stop.set()


class Rover:
    def __init__(self, cfg: RoverConfig) -> None:
        self.cfg = cfg
        rrc, lidar = find_ports()
        rrc = rrc if cfg.rrc_port == "auto" else cfg.rrc_port
        lidar = lidar if cfg.lidar_port == "auto" else cfg.lidar_port
        if not rrc or not lidar:
            raise RuntimeError(f"rover hardware not found (rrc={rrc}, lidar={lidar})")
        self.board = RRCBoard(rrc)
        self.chassis = Chassis(self.board, max_vx=cfg.max_vx, max_vy=cfg.max_vx, max_wz=cfg.max_wz)
        self.odom = Odometry(cfg)
        self.board.on_imu(self.odom.on_imu)
        self.chassis.listeners.append(self.odom.on_cmd)
        self.slam = GridSlam(SlamConfig(laser_x_m=cfg.lidar_x_m))
        if cfg.map_path and os.path.exists(cfg.map_path):
            try:
                self.slam.load(cfg.map_path)
                logger.info("loaded map %s", cfg.map_path)
            except Exception as exc:
                logger.error("map load failed: %s", exc)
        self._pose_hist: deque = deque(maxlen=600)  # (t, x, y, yaw)
        self._pose_lock = threading.Lock()
        self._scan_lock = threading.Lock()  # one scan at a time vs reset_map()
        self.scan_ms = 0.0
        self.last_cmd_source = "none"
        self._last_cmd_t = 0.0
        self.lidar = Lidar(lidar, yaw_offset_rad=math.radians(cfg.lidar_yaw_deg))
        self.lidar.listeners.append(self._on_scan)
        self.gamepad = Gamepad(self.drive, self._on_button) if cfg.gamepad else None
        self.board.buzzer(2400, 0.06, 0.04, 2)
        self._stop = threading.Event()
        if cfg.map_path:
            threading.Thread(target=self._autosave, name="map-save", daemon=True).start()

    def _autosave(self) -> None:
        """Map + pose every 20 s, so a restart resumes in the same frame as the memory."""
        last = -1
        while not self._stop.wait(20.0):
            if self.slam.updates != last and self.slam.updates > 0:
                try:
                    self.slam.save(self.cfg.map_path)
                    last = self.slam.updates
                except Exception as exc:
                    logger.error("map save failed: %s", exc)

    # -- control -------------------------------------------------------------------
    def drive(self, vx: float, vy: float, wz: float, *, source: str = "web") -> None:
        """Normalised (-1..1) or metric?  Metric: m/s and rad/s, clamped by the chassis."""
        if source == "gamepad":
            vx, vy, wz = vx * self.cfg.max_vx, vy * self.cfg.max_vx, wz * self.cfg.max_wz
        self.chassis.drive(vx, vy, wz)
        self.last_cmd_source = source
        self._last_cmd_t = time.monotonic()

    def stop(self) -> None:
        self.chassis.stop()

    def estop(self, on: bool = True) -> None:
        self.chassis.estop(on)
        if on:
            self.board.buzzer(800, 0.3, 0.1, 1)

    def _on_button(self, code: int) -> None:
        # BTN_START / BTN_SELECT / BTN_MODE: e-stop toggle
        if code in (0x13B, 0x13A, 0x13C, 315, 314, 316):
            self.estop(not self.chassis.estopped)

    # -- localisation --------------------------------------------------------------
    def _on_scan(self, scan: Scan) -> None:
        with self._scan_lock:
            t0 = time.monotonic()
            d = self.odom.take()
            x, y, th = self.slam.process(scan, d)
            self.scan_ms = (time.monotonic() - t0) * 1000.0
            with self._pose_lock:
                self._pose_hist.append((scan.t, x, y, th))

    def reset_map(self) -> None:
        """Fresh map whose origin is where the robot stands now; drops the old pose history.

        Holds the scan lock, so no scan matched against the old map can land in the new
        history."""
        with self._scan_lock:
            self.slam = GridSlam(self.slam.cfg)
            self.odom.take()
            with self._pose_lock:
                self._pose_hist.clear()

    def pose(self) -> tuple[float, float, float]:
        with self._pose_lock:
            if not self._pose_hist:
                return (0.0, 0.0, 0.0)
            return tuple(self._pose_hist[-1][1:])  # type: ignore[return-value]

    def pose_at(self, t: float) -> tuple[tuple[float, float, float], float] | None:
        """Pose of base_link at host monotonic ``t`` (interpolated) and its age vs the
        nearest scan, or None before the first scan."""
        with self._pose_lock:
            h = list(self._pose_hist)
        if not h:
            return None
        ts = [p[0] for p in h]
        i = bisect.bisect_left(ts, t)
        if i <= 0:
            return h[0][1:], abs(t - ts[0])
        if i >= len(h):
            return h[-1][1:], abs(t - ts[-1])
        a, b = h[i - 1], h[i]
        f = (t - a[0]) / max(1e-6, b[0] - a[0])
        yaw = a[3] + f * wrap(b[3] - a[3])
        return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), wrap(yaw)), 0.0

    def angular_speed(self) -> float:
        return abs(self.chassis.commanded[2])

    def status(self) -> dict:
        x, y, th = self.pose()
        lat = self.lidar.latest
        return {
            "pose": {"x": round(x, 3), "y": round(y, 3), "yaw_deg": round(math.degrees(th), 1)},
            "battery_v": None
            if self.board.battery_mv is None
            else round(self.board.battery_mv / 1000.0, 2),
            "lidar": {
                "scans": self.lidar.scans,
                "rate_hz": round(lat.rate_hz, 1) if lat else None,
                "bad_crc": self.lidar.dec.bad_crc,
                "port": self.lidar.port_name,
            },
            "slam": {
                "score": round(self.slam.last_score, 3),
                "lost": self.slam.lost,
                "updates": self.slam.updates,
                "scan_ms": round(self.scan_ms, 1),
            },
            "imu": {
                "count": self.board.imu_count,
                "gyro_bias": round(self.odom.gyro_bias, 4),
                "calibrated": self.odom.calibrated,
            },
            "chassis": {
                "commanded": [round(v, 3) for v in self.chassis.commanded],
                "estop": self.chassis.estopped,
                "source": self.last_cmd_source,
            },
            "gamepad": None
            if self.gamepad is None
            else {
                "active": self.gamepad.active,
                "name": self.gamepad.name,
                "axes": dict(self.gamepad.axes),
                "turn_axis": self.gamepad.turn_code,
                "stale_stops": self.gamepad.stale_stops,
            },
            "link": {"rrc_ok": self.board.link_ok, "reconnects": self.board.reconnects},
        }

    def save_map(self, path: str | None = None) -> str | None:
        p = path or self.cfg.map_path
        if not p:
            return None
        self.slam.save(p)
        return p

    def close(self) -> None:
        self._stop.set()
        if self.cfg.map_path and self.slam.updates > 0:
            with contextlib.suppress(Exception):
                self.slam.save(self.cfg.map_path)
        try:
            self.chassis.close()
        finally:
            self.lidar.close()
            if self.gamepad:
                self.gamepad.stop()
            self.board.close()
