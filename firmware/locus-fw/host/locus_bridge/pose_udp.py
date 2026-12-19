"""Pose in, e-stop out, over UDP on the loopback interface.

On the MentorPi, ROS 2 Humble runs in a Docker container (Ubuntu 22.04, Python 3.10) while the
camera stack and this bridge run on the host (Python 3.13), so the bridge cannot import rclpy.
ros_relay.py runs inside the container and speaks this small JSON protocol with the bridge:

  relay -> bridge   {"x": m, "y": m, "yaw": rad, "t": unix seconds, "frame": "map" | "odom"}
  bridge -> relay   {"estop": true | false, "t": unix seconds}        (several times a second)
"""
from __future__ import annotations

import json
import socket
import threading
import time

from .core import FRAME_MAP, FRAME_ODOM, Pose

POSE_PORT = 47810
ESTOP_PORT = 47811


def pose_from_json(data: bytes) -> Pose:
    m = json.loads(data)
    frame = FRAME_MAP if m.get("frame", "map") == "map" else FRAME_ODOM
    return Pose(float(m["x"]) * 1000.0, float(m["y"]) * 1000.0, float(m["yaw"]),
                t_ns=int(float(m.get("t", time.time())) * 1e9), frame_id=frame)


class PoseReceiver:
    """Calls on_pose(Pose) for every datagram; malformed ones are counted and ignored."""

    def __init__(self, on_pose, host="127.0.0.1", port=POSE_PORT):
        self.on_pose = on_pose
        self.bad = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="locus-pose-rx", daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                data, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self.on_pose(pose_from_json(data))
            except (ValueError, KeyError, TypeError):
                self.bad += 1

    def close(self):
        self._stop.set()
        self._t.join(timeout=1.0)
        self.sock.close()


class EstopSender:
    """Tells the relay the device's e-stop state, repeatedly, so a lost datagram does not matter."""

    def __init__(self, get_estop, host="127.0.0.1", port=ESTOP_PORT, rate_hz=20.0):
        self.get_estop = get_estop
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._stop = threading.Event()
        self._period = 1.0 / rate_hz
        self._t = threading.Thread(target=self._run, name="locus-estop-tx", daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.wait(self._period):
            try:
                self.sock.sendto(json.dumps({"estop": bool(self.get_estop()), "t": time.time()}).encode(), self.addr)
            except OSError:
                pass

    def close(self):
        self._stop.set()
        self._t.join(timeout=1.0)
        self.sock.close()
