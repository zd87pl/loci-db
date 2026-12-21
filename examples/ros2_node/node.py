#!/usr/bin/env python3
"""ROS 2 node: subscribe to pose + camera, store LOCI memories, serve recall/novelty.

``rclpy`` is imported lazily so this file can be imported without ROS 2.

Live::

    python examples/ros2_node/node.py

Offline glue / demo (no ROS)::

    python examples/ros2_node/demo.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
for _path in (_REPO_ROOT, _PKG_DIR):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

try:
    from examples.ros2_node.glue import (  # noqa: E402
        DEFAULT_MAP_EXTENTS,
        LociRosMemory,
        decode_image_buffer,
        pose_from_odometry,
        pose_from_transform,
        world_state_to_dict,
    )
except ImportError:  # ament py_modules layout
    from glue import (  # noqa: E402
        DEFAULT_MAP_EXTENTS,
        LociRosMemory,
        decode_image_buffer,
        pose_from_odometry,
        pose_from_transform,
        world_state_to_dict,
    )

DEFAULT_ODOM_TOPIC = "/odom"
DEFAULT_IMAGE_TOPIC = "/camera/image_raw"
DEFAULT_NOVELTY_TOPIC = "/loci/novelty"
DEFAULT_RECALL_REQUEST_TOPIC = "/loci/recall"
DEFAULT_RECALL_RESULT_TOPIC = "/loci/recall_result"
DEFAULT_NOVELTY_QUERY_TOPIC = "/loci/novelty_query"
DEFAULT_NOVELTY_RESULT_TOPIC = "/loci/novelty_result"


def _require_ros() -> dict[str, Any]:
    try:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_msgs.msg import Float32, String
    except ImportError as exc:
        raise SystemExit(
            "rclpy / ROS 2 messages are not installed. "
            "Source a Humble or Jazzy overlay, or run examples/ros2_node/demo.py."
        ) from exc
    return {
        "rclpy": rclpy,
        "Node": Node,
        "Odometry": Odometry,
        "Image": Image,
        "Float32": Float32,
        "String": String,
        "qos_profile_sensor_data": qos_profile_sensor_data,
    }


def _image_msg_to_rgb(msg: Any) -> Any:
    return decode_image_buffer(
        height=int(msg.height),
        width=int(msg.width),
        encoding=str(msg.encoding),
        data=msg.data,
        step=int(msg.step),
    )


def run_ros_node(args: argparse.Namespace | None = None) -> None:
    """Spin the LOCI memory node. Imports ROS 2 only when this function runs."""
    ros = _require_ros()
    rclpy = ros["rclpy"]
    Node = ros["Node"]

    class LociMemoryNode(Node):
        def __init__(self) -> None:
            super().__init__("loci_memory_node")
            self.declare_parameter("odom_topic", DEFAULT_ODOM_TOPIC)
            self.declare_parameter("image_topic", DEFAULT_IMAGE_TOPIC)
            self.declare_parameter("pose_source", "odom")
            self.declare_parameter("map_frame", "map")
            self.declare_parameter("odom_frame", "odom")
            self.declare_parameter("base_frame", "base_link")
            self.declare_parameter("encoder", "offline")
            self.declare_parameter("onnx_path", "")
            self.declare_parameter("scene_id", "ros2")
            self.declare_parameter("map_x_min", DEFAULT_MAP_EXTENTS[0][0])
            self.declare_parameter("map_x_max", DEFAULT_MAP_EXTENTS[0][1])
            self.declare_parameter("map_y_min", DEFAULT_MAP_EXTENTS[1][0])
            self.declare_parameter("map_y_max", DEFAULT_MAP_EXTENTS[1][1])
            self.declare_parameter("map_z_min", DEFAULT_MAP_EXTENTS[2][0])
            self.declare_parameter("map_z_max", DEFAULT_MAP_EXTENTS[2][1])
            self.declare_parameter("max_pose_age_ms", 500)

            extents = (
                (
                    float(self.get_parameter("map_x_min").value),
                    float(self.get_parameter("map_x_max").value),
                ),
                (
                    float(self.get_parameter("map_y_min").value),
                    float(self.get_parameter("map_y_max").value),
                ),
                (
                    float(self.get_parameter("map_z_min").value),
                    float(self.get_parameter("map_z_max").value),
                ),
            )
            onnx_path = str(self.get_parameter("onnx_path").value) or None
            self._memory = LociRosMemory(
                encoder_name=str(self.get_parameter("encoder").value),
                onnx_path=onnx_path,
                extents=extents,
                scene_id=str(self.get_parameter("scene_id").value),
            )
            self._pose_source = str(self.get_parameter("pose_source").value).strip().lower()
            self._map_frame = str(self.get_parameter("map_frame").value)
            self._odom_frame = str(self.get_parameter("odom_frame").value)
            self._base_frame = str(self.get_parameter("base_frame").value)
            self._max_pose_age_ms = int(self.get_parameter("max_pose_age_ms").value)
            self._latest_pose: tuple[tuple[float, float, float], int, str] | None = None
            self._latest_image: Any | None = None

            self._tf_buffer = None
            self._tf_listener = None
            if self._pose_source == "tf":
                try:
                    from tf2_ros import Buffer, TransformListener
                except ImportError as exc:
                    raise SystemExit(
                        "pose_source=tf requires tf2_ros. Install the ROS 2 tf2 packages."
                    ) from exc
                self._tf_buffer = Buffer()
                self._tf_listener = TransformListener(self._tf_buffer, self)

            odom_topic = str(self.get_parameter("odom_topic").value)
            image_topic = str(self.get_parameter("image_topic").value)
            qos = ros["qos_profile_sensor_data"]
            if self._pose_source != "tf":
                self.create_subscription(ros["Odometry"], odom_topic, self._on_odom, qos)
            self.create_subscription(ros["Image"], image_topic, self._on_image, qos)
            self._novelty_pub = self.create_publisher(ros["Float32"], DEFAULT_NOVELTY_TOPIC, 10)
            self._recall_pub = self.create_publisher(ros["String"], DEFAULT_RECALL_RESULT_TOPIC, 10)
            self._novelty_query_pub = self.create_publisher(
                ros["String"], DEFAULT_NOVELTY_RESULT_TOPIC, 10
            )
            self.create_subscription(
                ros["String"], DEFAULT_RECALL_REQUEST_TOPIC, self._on_recall, 10
            )
            self.create_subscription(
                ros["String"], DEFAULT_NOVELTY_QUERY_TOPIC, self._on_novelty_query, 10
            )
            self.get_logger().info(
                "LOCI memory node ready "
                f"(pose_source={self._pose_source}, encoder={self._memory.encoder.name})"
            )

        def _lookup_tf_pose(self, stamp: Any) -> tuple[tuple[float, float, float], int, str] | None:
            if self._tf_buffer is None:
                return None
            for parent in (self._map_frame, self._odom_frame):
                try:
                    transform = self._tf_buffer.lookup_transform(
                        parent,
                        self._base_frame,
                        stamp,
                    )
                except Exception as exc:
                    self.get_logger().debug(f"tf lookup {parent}->{self._base_frame} failed: {exc}")
                    continue
                return pose_from_transform(transform, transform.header.stamp, parent)
            return None

        def _on_odom(self, msg: Any) -> None:
            self._latest_pose = pose_from_odometry(msg)

        def _current_pose(
            self, image_stamp: Any
        ) -> tuple[tuple[float, float, float], int, str] | None:
            if self._pose_source == "tf":
                return self._lookup_tf_pose(image_stamp)
            return self._latest_pose

        def _on_image(self, msg: Any) -> None:
            pose = self._current_pose(msg.header.stamp)
            if pose is None:
                self.get_logger().debug("skipping image: no pose yet")
                return
            xyz, pose_t_ms, frame_id = pose
            image_t_ms = (
                int(msg.header.stamp.sec) * 1000 + int(msg.header.stamp.nanosec) // 1_000_000
            )
            if self._pose_source != "tf" and abs(image_t_ms - pose_t_ms) > self._max_pose_age_ms:
                self.get_logger().debug("skipping image: pose stamp is stale")
                return
            try:
                rgb = _image_msg_to_rgb(msg)
            except ValueError as exc:
                self.get_logger().warning(f"unsupported camera frame: {exc}")
                return
            self._latest_image = rgb
            result = self._memory.observe(
                xyz,
                rgb,
                image_t_ms,
                metadata={
                    "frame_id": frame_id,
                    "image_frame_id": str(msg.header.frame_id),
                    "encoding": str(msg.encoding),
                    "pose_timestamp_ms": pose_t_ms,
                },
            )
            novelty = result.get("novelty")
            if novelty is not None:
                out = ros["Float32"]()
                out.data = float(novelty)
                self._novelty_pub.publish(out)
            self.get_logger().info(
                f"stored {result['id'][:8]} novelty={novelty} "
                f"xyz_m=({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f})"
            )

        def _parse_json(self, msg: Any) -> dict[str, Any]:
            raw = str(msg.data).strip()
            if not raw:
                return {}
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("request JSON must be an object")
            return payload

        def _on_recall(self, msg: Any) -> None:
            try:
                request = self._parse_json(msg)
                time_window = request.get("time_window_ms")
                window = None
                if time_window is not None:
                    window = (int(time_window[0]), int(time_window[1]))
                hits = self._memory.recall(
                    image=self._latest_image if request.get("vector") is None else None,
                    vector=request.get("vector"),
                    spatial_bounds=request.get("spatial_bounds"),
                    time_window_ms=window,
                    limit=int(request.get("limit", 10)),
                    scored=bool(request.get("scored", True)),
                    bounds_in_metres=bool(request.get("bounds_in_metres", False)),
                )
                serialised = []
                for hit in hits:
                    if hasattr(hit, "state"):
                        item = world_state_to_dict(hit.state)
                        item["score"] = float(hit.score)
                        item["decayed_score"] = float(hit.decayed_score)
                    else:
                        item = world_state_to_dict(hit)
                    serialised.append(item)
                response = {"ok": True, "results": serialised}
            except Exception as exc:
                response = {"ok": False, "error": str(exc)}
            out = ros["String"]()
            out.data = json.dumps(response)
            self._recall_pub.publish(out)

        def _on_novelty_query(self, msg: Any) -> None:
            try:
                request = self._parse_json(msg)
                if self._latest_image is None or (
                    self._latest_pose is None and self._pose_source != "tf"
                ):
                    raise ValueError("no observation available yet")
                if self._pose_source == "tf":
                    pose = self._lookup_tf_pose(rclpy.time.Time())
                    if pose is None:
                        raise ValueError("tf pose is unavailable")
                else:
                    pose = self._latest_pose
                if pose is None:
                    raise ValueError("no pose available yet")
                xyz, t_ms, _frame = pose
                if "timestamp_ms" in request:
                    t_ms = int(request["timestamp_ms"])
                result = self._memory.novelty(xyz, self._latest_image, t_ms)
                response = {
                    "ok": True,
                    "prediction_novelty": float(result.prediction_novelty),
                    "matches": len(result.results),
                }
            except Exception as exc:
                response = {"ok": False, "error": str(exc)}
            out = ros["String"]()
            out.data = json.dumps(response)
            self._novelty_query_pub.publish(out)

    rclpy.init()
    node = LociMemoryNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    run_ros_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
