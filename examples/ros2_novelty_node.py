#!/usr/bin/env python3
"""Minimal ROS 2 node: odometry + observation embeddings → 4D novelty events.

Copy-pasteable on ROS 2 Humble / Jazzy. Subscribes to ``nav_msgs/Odometry``
and a ``std_msgs/Float32MultiArray`` embedding, then publishes
``std_msgs/Float32`` novelty on ``/loci/novelty``.

Dry-run (no ROS install required)::

    python examples/ros2_novelty_node.py --dry-run

Live::

    python examples/ros2_novelty_node.py
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np

from loci import Loci

# Room-scale defaults from the LOCI 3D evaluations. Positions from ROS are
# metres; map a 20 m × 20 m × 3 m cell into the store with world_bounds.
WORLD_BOUNDS = ((-10.0, 10.0), (-10.0, 10.0), (0.0, 3.0))
DEFAULT_RADIUS_M = 0.50
EMBEDDING_DIM = 32


class LociNoveltyBridge:
    """Shared observe / novelty / recall path used by the ROS node and dry-run."""

    def __init__(self, dim: int = EMBEDDING_DIM, radius_m: float = DEFAULT_RADIUS_M) -> None:
        self.memory = Loci(vector_size=dim, world_bounds=WORLD_BOUNDS, radius=radius_m)
        self.dim = dim

    def step(
        self,
        xyz: tuple[float, float, float],
        embedding: Any,
        t_ms: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        result = self.memory.novelty(xyz, t=t_ms, embedding=embedding)
        self.memory.observe(xyz, t=t_ms, embedding=embedding, metadata=metadata)
        return float(result.score)


def _mock_embedding(step: int, dim: int = EMBEDDING_DIM) -> np.ndarray:
    rng = np.random.default_rng(step)
    vector = rng.normal(size=dim)
    return vector / np.linalg.norm(vector)


def run_dry_run(steps: int = 6) -> list[float]:
    """Walk a short mock trajectory and print novelty without ROS."""
    bridge = LociNoveltyBridge()
    scores: list[float] = []
    print("ROS 2 LOCI novelty node  |  dry-run (rclpy not required)")
    for i in range(steps):
        xyz = (-2.0 + 0.8 * i, 0.5, 0.4)
        # Revisit the first pose on the last step so novelty drops.
        if i == steps - 1:
            xyz = (-2.0, 0.5, 0.4)
            embedding = _mock_embedding(0)
        else:
            embedding = _mock_embedding(i)
        t_ms = 1_700_000_000_000 + i * 200
        score = bridge.step(xyz, embedding, t_ms=t_ms, metadata={"step": i, "frame": "map"})
        scores.append(score)
        print(f"  t={t_ms}  xyz=({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f})  novelty={score:.3f}")
    recalled = bridge.memory.recall((-2.0, 0.5, 0.4), radius=0.5, limit=3)
    print(f"  recall near start pose: {len(recalled)} state(s)")
    return scores


def run_ros_node() -> None:
    try:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from std_msgs.msg import Float32, Float32MultiArray
    except ImportError as exc:
        raise SystemExit(
            "rclpy / ROS 2 messages are not installed. "
            "Source a Humble or Jazzy overlay, or re-run with --dry-run."
        ) from exc

    class LociNoveltyNode(Node):
        def __init__(self) -> None:
            super().__init__("loci_novelty_node")
            self.declare_parameter("embedding_dim", EMBEDDING_DIM)
            self.declare_parameter("radius_m", DEFAULT_RADIUS_M)
            dim = int(self.get_parameter("embedding_dim").value)
            radius_m = float(self.get_parameter("radius_m").value)
            self._bridge = LociNoveltyBridge(dim=dim, radius_m=radius_m)
            self._embedding: np.ndarray | None = None
            self._novelty_pub = self.create_publisher(Float32, "/loci/novelty", 10)
            self.create_subscription(Float32MultiArray, "/loci/embedding", self._on_embedding, 10)
            self.create_subscription(Odometry, "/odom", self._on_odom, 10)
            self.get_logger().info("LOCI novelty node ready (dry-run with --dry-run)")

        def _on_embedding(self, msg: Any) -> None:
            data = np.asarray(msg.data, dtype=np.float64)
            if data.size == 0:
                return
            self._embedding = data

        def _on_odom(self, msg: Any) -> None:
            if self._embedding is None:
                return
            pose = msg.pose.pose.position
            xyz = (float(pose.x), float(pose.y), float(pose.z))
            stamp = msg.header.stamp
            t_ms = int(stamp.sec) * 1000 + int(stamp.nanosec) // 1_000_000
            score = self._bridge.step(
                xyz,
                self._embedding,
                t_ms=t_ms,
                metadata={"frame": msg.header.frame_id},
            )
            out = Float32()
            out.data = float(score)
            self._novelty_pub.publish(out)

    rclpy.init()
    node = LociNoveltyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a mock trajectory without importing rclpy.",
    )
    args = parser.parse_args(argv)
    if args.dry_run:
        run_dry_run()
        return 0
    run_ros_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
