#!/usr/bin/env python3
"""The bridge's adapters: the crop embedder, the OAK-D message conversion and the pose/e-stop link."""
import json
import os
import socket
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import numpy as np
except ImportError:
    print("skip bridge parts: numpy is not installed")
    sys.exit(0)

from locus_bridge import FRAME_MAP, FRAME_ODOM, CameraMount, Pose  # noqa: E402
from locus_bridge.core import to_map  # noqa: E402
from locus_bridge.embed import NORM, CropEmbedder, embed, label_code, label_only  # noqa: E402
from locus_bridge.oak_adapter import to_detections  # noqa: E402
from locus_bridge.pose_udp import EstopSender, PoseReceiver  # noqa: E402


def cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def thing(rng, colour, stripes=0):
    img = np.empty((60, 44, 3), np.float32)
    img[:] = colour
    if stripes:
        img[::stripes] *= 0.5
    img[:6] = img[-6:] = 0.5                                  # some background at the edges
    return np.clip(img + rng.normal(0, 0.03, img.shape), 0, 1)


def test_embed():
    rng = np.random.default_rng(1)
    red, blue = (0.8, 0.15, 0.1), (0.1, 0.2, 0.8)
    cup, cup_again = embed(thing(rng, red), 41), embed(np.clip(thing(rng, red) * 0.8, 0, 1), 41)   # dimmer light
    blue_cup, red_chair = embed(thing(rng, blue), 41), embed(thing(rng, red), 56)
    striped = embed(thing(rng, red, stripes=6), 41)
    for v in (cup, cup_again, blue_cup, red_chair, striped, label_only(41)):
        assert len(v) == 128 and all(-127 <= x <= 127 for x in v)
        assert abs(float(np.linalg.norm(v)) - NORM) < 6, np.linalg.norm(v)     # equal length: dot products compare fairly
    same, colour, shape, klass = cos(cup, cup_again), cos(cup, blue_cup), cos(cup, striped), cos(cup, red_chair)
    assert same > 0.95, same
    assert colour < same - 0.1 and shape < same - 0.03 and klass < same - 0.15, (same, colour, shape, klass)
    # The device's NOVELTY is (1 - cosine) * 127.5: the same cup again must fall under the bridge's
    # store threshold (40), a different class in the same place must not.
    assert (1 - same) * 127.5 < 40 < (1 - klass) * 127.5, (same, klass)
    assert abs(cos(label_code(41), label_code(56))) < 0.3
    assert cup == embed(thing(np.random.default_rng(1), red), 41)                 # deterministic
    assert CropEmbedder()(SimpleNamespace(crop=None, label=41)) == label_only(41)
    print(f"ok  embedder: same red cup in dimmer light {same:.2f}, blue cup {colour:.2f}, striped {shape:.2f}, "
          f"red chair {klass:.2f} (cosine); every vector has length {NORM:.0f}")


def test_oak_adapter():
    det = lambda **kw: SimpleNamespace(label="cup", label_id=41, confidence=0.8, xmin=0.25, ymin=0.5, xmax=0.75,   # noqa: E731
                                       ymax=1.0, **kw)
    image = np.zeros((40, 80, 3), np.uint8)
    image[20:, 20:60] = (255, 0, 0)                                               # BGR: blue, in the box
    out = to_detections([det(xyz_cam_m=(0.1, 0.2, 2.0)), det(xyz_cam_m=None)], image)
    assert len(out) == 1                                                          # no depth: dropped
    d = out[0]
    assert d.label == 41 and d.cam_xyz_mm == (100.0, 200.0, 2000.0) and d.crop.shape == (20, 40, 3)
    assert tuple(d.crop[5, 5]) == (0, 0, 255)                                     # converted to RGB
    # y is DOWN in the camera frame: 200 mm down, 100 mm right, 2 m ahead of a camera 300 mm up.
    mount = CameraMount(z_mm=300)
    assert to_map(Pose(0, 0, 0), mount.to_base(d.cam_xyz_mm)) == (2000, -100, 100)
    assert to_map(Pose(1000, 0, 3.14159265 / 2), mount.to_base(d.cam_xyz_mm)) == (1100, 2000, 100)   # robot facing +y
    assert CameraMount(z_mm=300, axes="ruf").to_base(d.cam_xyz_mm)[2] == 500
    print("ok  OAK adapter: metres to millimetres, no-depth boxes dropped, crop cut and turned to RGB, y-down handled")


def test_pose_link():
    got = []
    rx = PoseReceiver(got.append, port=0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for msg in ({"x": 1.5, "y": -0.25, "yaw": 0.5, "t": 1700000000.0, "frame": "map"},
                {"x": 2.0, "y": 0.0, "yaw": 0.0, "frame": "odom"}):
        tx.sendto(json.dumps(msg).encode(), ("127.0.0.1", rx.port))
    tx.sendto(b"not json", ("127.0.0.1", rx.port))
    tx.sendto(b'{"x": 1}', ("127.0.0.1", rx.port))
    deadline = time.time() + 2
    while (len(got) < 2 or rx.bad < 2) and time.time() < deadline:
        time.sleep(0.01)
    rx.close()
    assert len(got) == 2 and rx.bad == 2
    assert (got[0].x_mm, got[0].y_mm, got[0].yaw_rad, got[0].frame_id) == (1500.0, -250.0, 0.5, FRAME_MAP)
    assert got[0].t_ns == 1700000000 * 10**9 and got[1].frame_id == FRAME_ODOM

    sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sink.bind(("127.0.0.1", 0))
    sink.settimeout(2)
    state = {"estop": False}
    es = EstopSender(lambda: state["estop"], port=sink.getsockname()[1], rate_hz=50)
    assert json.loads(sink.recvfrom(256)[0])["estop"] is False
    state["estop"] = True
    seen = False
    for _ in range(20):
        seen = seen or json.loads(sink.recvfrom(256)[0])["estop"]
    es.close()
    assert seen
    print("ok  pose link: poses arrive in millimetres with their frame, bad datagrams are counted, the e-stop state is sent out")


if __name__ == "__main__":
    test_embed()
    test_oak_adapter()
    test_pose_link()
    print("bridge part tests passed")
