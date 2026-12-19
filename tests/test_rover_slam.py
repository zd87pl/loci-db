"""Offline checks for the rover's lidar decoder and grid SLAM (no hardware)."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

pytest.importorskip("cv2")

from demo_spatial.rover.lidar import N_BEAMS, FrameDecoder, Scan, crc8  # noqa: E402
from demo_spatial.rover.rrc import STOP_ALL, frame, mecanum_rps, motor_speeds_frame  # noqa: E402
from demo_spatial.rover.slam import GridSlam  # noqa: E402

# Room: 6 x 4 m box with a pillar, robot starts near the middle.
WALLS = [
    ((-2.0, -1.5), (4.0, -1.5)),
    ((4.0, -1.5), (4.0, 2.5)),
    ((4.0, 2.5), (-2.0, 2.5)),
    ((-2.0, 2.5), (-2.0, -1.5)),
    ((1.0, 0.8), (1.4, 0.8)),
    ((1.4, 0.8), (1.4, 1.2)),
    ((1.4, 1.2), (1.0, 1.2)),
    ((1.0, 1.2), (1.0, 0.8)),
]


def raycast(pose, n=N_BEAMS, noise=0.01, rng=None):
    x, y, th = pose
    out = np.full(n, np.inf)
    for i in range(n):
        a = th + i * 2 * math.pi / n
        dx, dy = math.cos(a), math.sin(a)
        best = np.inf
        for (x1, y1), (x2, y2) in WALLS:
            ex, ey = x2 - x1, y2 - y1
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = ((x1 - x) * ey - (y1 - y) * ex) / den
            u = ((x1 - x) * dy - (y1 - y) * dx) / den
            if t > 0 and 0 <= u <= 1:
                best = min(best, t)
        out[i] = best + (rng.normal(0, noise) if rng is not None else 0)
    return Scan(0.0, out, np.full(n, 100.0), 10.0)


def test_slam_tracks_a_loop_with_noisy_odometry():
    rng = np.random.default_rng(0)
    slam = GridSlam()
    true = np.array([0.0, 0.0, 0.0])
    path = (
        [(0.05, 0.0, 0.0)] * 30
        + [(0.0, 0.0, math.radians(6))] * 15
        + [(0.05, 0.0, 0.0)] * 20
        + [(0.0, 0.03, 0.0)] * 15
    )
    worst = 0.0
    for dx, dy, dth in path:
        c, s = math.cos(true[2]), math.sin(true[2])
        true = np.array([true[0] + c * dx - s * dy, true[1] + s * dx + c * dy, true[2] + dth])
        # odometry: 15 % scale error + yaw bias, like commanded-velocity dead reckoning
        est = slam.process(raycast(true, rng=rng), (dx * 1.15, dy * 1.15, dth * 1.1 + 0.004))
        worst = max(worst, math.hypot(*(est[:2] - true[:2])))
    assert worst < 0.12, worst
    assert abs(((est[2] - true[2]) + math.pi) % (2 * math.pi) - math.pi) < math.radians(3)
    png, meta = slam.occupancy_png()
    assert png[:4] == b"\x89PNG" and meta["w"] > 50


def _lidar_frame(start_cdeg, end_cdeg, dists, q=200, speed=3600):
    body = bytearray(b"\x54\x2c") + struct.pack("<HH", speed, start_cdeg)
    for d in dists:
        body += struct.pack("<HB", d, q)
    body += struct.pack("<HH", end_cdeg, 0)
    return bytes(body) + bytes([crc8(bytes(body))])


def test_lidar_decoder_bins_a_revolution():
    dec = FrameDecoder()
    raw = b"junk"
    for k in range(40):  # 40 frames x 12 pts x 0.75 deg = 360 deg
        st = int(k * 900) % 36000
        raw += _lidar_frame(st, (st + 825) % 36000, [1000] * 12)
    raw += _lidar_frame(0, 825, [1000] * 12)  # wraps -> finishes the revolution
    revs = dec.feed(raw)
    assert dec.bad_crc == 0 and len(revs) == 1
    ranges = revs[0][0]
    assert np.isfinite(ranges).sum() > 400 and np.allclose(ranges[np.isfinite(ranges)], 1.0)


def test_rrc_frames_match_documented_bytes():
    assert frame(2, bytes.fromhex("e803640084030100")).hex() == "aa550208e8036400840301002e"
    assert STOP_ALL.hex() == "aa550302030fd3"
    assert (
        motor_speeds_frame([-0.5, -0.5, 0.5, 0.5]).hex()
        == "aa550316010400000000bf01000000bf020000003f030000003f54"
    )
    fl, rl, fr, rr = mecanum_rps(0.2, 0.0, 0.0)
    assert fl < 0 and rl < 0 and fr > 0 and rr > 0  # left side mirrored
