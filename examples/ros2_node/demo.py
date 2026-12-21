#!/usr/bin/env python3
"""Synthetic publisher / offline replay for the LOCI ROS 2 memory node.

Default path needs neither ROS 2 nor a physical robot::

    python examples/ros2_node/demo.py

With a sourced ROS 2 overlay, publish fake odometry + camera topics::

    python examples/ros2_node/demo.py --ros
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
for _path in (_REPO_ROOT, _PKG_DIR):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

try:
    from examples.ros2_node.glue import (  # noqa: E402
        LociRosMemory,
        decode_image_buffer,
        stamp_to_ms,
    )
except ImportError:  # ament py_modules layout
    from glue import LociRosMemory, decode_image_buffer, stamp_to_ms  # noqa: E402

T0_MS = 1_700_000_000_000
IMAGE_SIZE = 32


def solid_frame(color: tuple[int, int, int], size: int = IMAGE_SIZE) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


def synthetic_trajectory(steps: int = 6) -> list[dict[str, Any]]:
    """A short walk that revisits the start pose with the original camera view."""
    colors = (
        (210, 30, 30),
        (30, 180, 40),
        (40, 60, 210),
        (220, 180, 40),
        (180, 40, 180),
    )
    observations: list[dict[str, Any]] = []
    for i in range(steps):
        revisit = i == steps - 1
        xyz = (-2.0, 0.5, 0.4) if revisit else (-2.0 + 0.8 * i, 0.5, 0.4)
        color = colors[0] if revisit else colors[i % len(colors)]
        observations.append(
            {
                "xyz_m": xyz,
                "image": solid_frame(color),
                "timestamp_ms": T0_MS + i * 200,
                "step": i,
                "revisit": revisit,
            }
        )
    return observations


def run_offline(steps: int = 6) -> dict[str, Any]:
    """Replay a synthetic trajectory through the pure-Python glue."""
    memory = LociRosMemory()
    observations = synthetic_trajectory(steps)
    print("ROS 2 LOCI memory node  |  offline replay (rclpy not required)")
    novelty_scores: list[float] = []
    for obs in observations:
        result = memory.observe(
            obs["xyz_m"],
            obs["image"],
            obs["timestamp_ms"],
            metadata={"step": obs["step"], "frame": "map", "source": "synthetic"},
        )
        novelty = float(result["novelty"])
        novelty_scores.append(novelty)
        xyz = obs["xyz_m"]
        print(
            f"  t={obs['timestamp_ms']}  xyz=({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f})  "
            f"novelty={novelty:.3f}"
        )

    start = observations[0]
    hits = memory.recall(
        image=start["image"],
        spatial_bounds={"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0},
        time_window_ms=(T0_MS, T0_MS + steps * 200),
        limit=5,
        scored=True,
    )
    print(f"  recall near start view: {len(hits)} state(s)")
    if hits:
        best = hits[0].state
        print(
            f"  best hit t={best.timestamp_ms} "
            f"xyz_m=({best.metadata['x_m']:.2f}, {best.metadata['y_m']:.2f}, "
            f"{best.metadata['z_m']:.2f})"
        )

    # Decode path used by the ROS node, still without rclpy.
    rgb = start["image"]
    decoded = decode_image_buffer(
        height=rgb.shape[0],
        width=rgb.shape[1],
        encoding="rgb8",
        data=rgb.tobytes(),
        step=rgb.shape[1] * 3,
    )
    stamp_ms = stamp_to_ms(T0_MS // 1000, (T0_MS % 1000) * 1_000_000)
    print(f"  decoded rgb8 frame {decoded.shape} stamp_ms={stamp_ms}")
    return {
        "novelty": novelty_scores,
        "recall_hits": len(hits),
        "stored": len(observations),
    }


def run_ros_publisher(steps: int = 6, period_s: float = 0.2) -> None:
    """Publish synthetic ``/odom`` and ``/camera/image_raw`` messages."""
    try:
        import rclpy
        from builtin_interfaces.msg import Time
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import Image
        from std_msgs.msg import Header
    except ImportError as exc:
        raise SystemExit(
            "rclpy / ROS 2 messages are not installed. Re-run without --ros for offline replay."
        ) from exc

    class SyntheticPublisher(Node):
        def __init__(self) -> None:
            super().__init__("loci_memory_synthetic_publisher")
            self._odom_pub = self.create_publisher(Odometry, "/odom", 10)
            self._image_pub = self.create_publisher(Image, "/camera/image_raw", 10)
            self._observations = synthetic_trajectory(steps)
            self._index = 0
            self._timer = self.create_timer(period_s, self._tick)
            self.get_logger().info("publishing synthetic /odom and /camera/image_raw")

        def _stamp(self, timestamp_ms: int) -> Time:
            stamp = Time()
            stamp.sec = int(timestamp_ms // 1000)
            stamp.nanosec = int((timestamp_ms % 1000) * 1_000_000)
            return stamp

        def _tick(self) -> None:
            if self._index >= len(self._observations):
                self.get_logger().info("synthetic trajectory complete")
                self._timer.cancel()
                rclpy.shutdown()
                return
            obs = self._observations[self._index]
            stamp = self._stamp(int(obs["timestamp_ms"]))
            header = Header()
            header.stamp = stamp
            header.frame_id = "map"

            odom = Odometry()
            odom.header = header
            odom.child_frame_id = "base_link"
            odom.pose.pose.position.x = float(obs["xyz_m"][0])
            odom.pose.pose.position.y = float(obs["xyz_m"][1])
            odom.pose.pose.position.z = float(obs["xyz_m"][2])
            odom.pose.pose.orientation.w = 1.0
            self._odom_pub.publish(odom)

            rgb = obs["image"]
            image = Image()
            image.header = header
            image.header.frame_id = "camera"
            image.height = int(rgb.shape[0])
            image.width = int(rgb.shape[1])
            image.encoding = "rgb8"
            image.is_bigendian = 0
            image.step = int(rgb.shape[1] * 3)
            image.data = rgb.tobytes()
            self._image_pub.publish(image)
            self._index += 1

    rclpy.init()
    node = SyntheticPublisher()
    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6, help="synthetic trajectory length")
    parser.add_argument(
        "--ros",
        action="store_true",
        help="publish synthetic ROS 2 topics instead of offline replay",
    )
    args = parser.parse_args(argv)
    if args.ros:
        run_ros_publisher(steps=args.steps)
        return 0
    run_offline(steps=args.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
