#!/usr/bin/env python3
"""Run the LOCUS bridge.

  On the robot (host side, next to the camera):
      python3 -m locus_bridge.run --port /dev/serial/by-id/usb-...CH343... --loci-db ~/git/loci-db \\
          --mount 0.08,0,0.25,0,0 --hazard 900
  Dry run on any machine, no robot, no camera, no device (uses the simulator and a synthetic room):
      python3 -m locus_bridge.run --sim

Pose comes from ros_relay.py over UDP (see pose_udp.py). Open the LOCUS board by its
/dev/serial/by-id path: on the MentorPi a vendor udev rule points every ttyACM device at the motor
controller's name, and opening a port pulses its reset line.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

from . import Bridge, CameraMount, Policy, PTMuxClient
from .pose_udp import EstopSender, PoseReceiver

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_mount(s: str, axes: str) -> CameraMount:
    x, y, z, yaw, pitch = (float(v) for v in s.split(","))
    return CameraMount(x * 1000, y * 1000, z * 1000, math.radians(yaw), math.radians(pitch), axes)


def run_sim(args):
    from .world import World, drive
    sim = os.path.join(HERE, "..", "..", "sim", "build", "locus_sim")
    dev = PTMuxClient.simulator(sim, capacity=8192)
    mount = CameraMount(z_mm=250, yaw_rad=math.radians(-90))
    world = World(seed=1, mount=mount)
    for i in range(8):
        world.add(f"thing{i}", 40 + i, (-2000 + 600 * i, -4200, 500))
    bridge = Bridge(dev, mount=mount, policy=Policy(hazard_labels=frozenset(args.hazard)))
    for pose in drive([(-3000, -3000), (3000, -3000)]):
        bridge.update_pose(pose)
        bridge.observe(world.see(pose), pose)
    print("dry run:", bridge.stats)
    print("memory:", dev.memory_stats())
    dev.close()


def run_robot(args):
    sys.path.insert(0, os.path.expanduser(args.loci_db))
    from demo_spatial.app.oak_source import OakConfig, OakDetectionSource      # the pipeline that already works

    from .embed import CropEmbedder
    from .oak_adapter import to_detections

    dev = PTMuxClient.serial(args.port)
    policy = Policy(min_conf=args.min_conf, hazard_labels=frozenset(args.hazard))
    bridge = Bridge(dev, mount=parse_mount(args.mount, args.axes), policy=policy, embedder=CropEmbedder(),
                    on_estop=lambda on: print("E-STOP" if on else "e-stop cleared", flush=True))
    poses = PoseReceiver(bridge.update_pose, host=args.listen)
    estop = EstopSender(lambda: bridge.estop)
    bridge.start_heartbeat(rate_hz=25)
    source = OakDetectionSource(OakConfig.from_env())
    source.start()
    last = time.monotonic()
    try:
        for ev in source.events():                    # DetectionFrame or TagFrame
            dets = getattr(ev, "detections", None)
            if dets:
                # The source on loci-db's main branch sends no image, so there is no crop and the
                # embedding is the label alone. Its preview variant (feat/oak-investor-demo) has frames.
                bridge.observe(to_detections(dets, getattr(ev, "image", None)))
            if time.monotonic() - last > 5:
                last = time.monotonic()
                print(bridge.stats, flush=True)
    finally:
        source.stop()
        bridge.stop_heartbeat()
        estop.close()
        poses.close()
        dev.close()


def main():
    ap = argparse.ArgumentParser(description="LOCUS bridge")
    ap.add_argument("--sim", action="store_true", help="dry run against the simulator with a synthetic room")
    ap.add_argument("--port", help="the LOCUS board, by its /dev/serial/by-id path")
    ap.add_argument("--loci-db", default="~/git/loci-db", help="checkout that holds demo_spatial/app/oak_source.py")
    ap.add_argument("--mount", default="0,0,0.2,0,0", help="camera on the robot: x,y,z in metres, yaw,pitch in degrees")
    ap.add_argument("--axes", default="rdf", choices=("rdf", "ruf"), help="camera y axis: rdf = down (depthai v3), ruf = up")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--hazard", type=int, action="append", default=[], help="label id treated as a danger (repeatable)")
    ap.add_argument("--listen", default="127.0.0.1", help="address to receive poses on")
    args = ap.parse_args()
    if args.sim:
        run_sim(args)
    elif args.port:
        run_robot(args)
    else:
        ap.error("give --sim or --port")


if __name__ == "__main__":
    main()
