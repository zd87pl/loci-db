"""A small synthetic world for testing the bridge without a robot: objects at known places in the
map, a robot driving a path, and a camera model that reports what would be in view, in the camera
frame, with noise. The inverse of the bridge's own geometry is deliberately written out separately
here, so a sign error in one of them shows up as a test failure."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .core import CameraMount, Detection, Pose


@dataclass
class Thing:
    name: str
    label: int
    pos_mm: tuple                     # in the map
    emb: list                         # its true appearance, 128 int8


def unit_emb(rnd: random.Random) -> list:
    """A random appearance: 128 int8 values with a typical size of 40."""
    return [max(-127, min(127, int(round(rnd.gauss(0, 40))))) for _ in range(128)]


class World:
    def __init__(self, seed=1, *, mount: CameraMount | None = None, hfov_deg=70.0, max_range_mm=5000.0,
                 pos_noise_mm=15.0, emb_noise=6.0):
        self.rnd = random.Random(seed)
        self.mount = mount or CameraMount()
        self.hfov = math.radians(hfov_deg)
        self.max_range = max_range_mm
        self.pos_noise = pos_noise_mm
        self.emb_noise = emb_noise
        self.things: list[Thing] = []

    def add(self, name, label, pos_mm, emb=None) -> Thing:
        t = Thing(name, label, tuple(pos_mm), emb or unit_emb(self.rnd))
        self.things.append(t)
        return t

    def _to_camera(self, pose: Pose, pos_mm):
        """Map -> base -> camera, written independently of core.CameraMount.to_base."""
        dx, dy, dz = pos_mm[0] - pose.x_mm, pos_mm[1] - pose.y_mm, pos_mm[2] - pose.z_mm
        c, s = math.cos(-pose.yaw_rad), math.sin(-pose.yaw_rad)
        bx, by, bz = dx * c - dy * s, dx * s + dy * c, dz               # base: forward, left, up
        bx, by, bz = bx - self.mount.x_mm, by - self.mount.y_mm, bz - self.mount.z_mm
        c, s = math.cos(-self.mount.yaw_rad), math.sin(-self.mount.yaw_rad)
        bx, by = bx * c - by * s, bx * s + by * c
        c, s = math.cos(self.mount.pitch_rad), math.sin(self.mount.pitch_rad)
        fx, fz = bx * c - bz * s, bx * s + bz * c                       # undo the downward tip
        up = fz if self.mount.axes == "ruf" else -fz
        return (-by, up, fx)                                            # camera: right, up or down, forward

    def see(self, pose: Pose) -> list[Detection]:
        out = []
        for t in self.things:
            cx, cy, cz = self._to_camera(pose, t.pos_mm)
            if cz <= 150 or math.sqrt(cx * cx + cy * cy + cz * cz) > self.max_range:
                continue
            if abs(math.atan2(cx, cz)) > self.hfov / 2:
                continue
            n = self.pos_noise
            cam = (cx + self.rnd.gauss(0, n), cy + self.rnd.gauss(0, n), cz + self.rnd.gauss(0, n))
            emb = [max(-127, min(127, int(round(e + self.rnd.gauss(0, self.emb_noise))))) for e in t.emb]
            out.append(Detection(t.label, self.rnd.uniform(0.6, 0.95), cam, emb))
        return out


def drive(waypoints, step_mm=100.0, t0_ns=1_700_000_000 * 10**9, dt_ns=100_000_000):
    """Poses along straight segments between (x, y) waypoints, facing the direction of travel."""
    t = t0_ns
    for (x0, y0), (x1, y1) in zip(waypoints, waypoints[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        n = max(1, int(dist / step_mm))
        for i in range(n):
            f = i / n
            yield Pose(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, yaw, t_ns=t)
            t += dt_ns
