#!/usr/bin/env python3
"""Runs INSIDE the MentorPi's ROS 2 Humble container. Not tested: there was no robot when it was
written. Topic and frame names are from Hiwonder's MentorPi-ROS repository (branch MentorPi-A1);
check them on the car with `ros2 topic list -t` and `ros2 run tf2_tools view_frames`.

  1. Sends the robot's pose to the LOCUS bridge on the host (see pose_udp.py): map -> base_footprint
     when SLAM or AMCL provides it, else odom -> base_footprint, marked as such. On this car "odom"
     integrates the COMMANDED speed, not the wheels, so it does not notice slip or a stall.
  2. While the bridge reports an e-stop, publishes zero velocity on the chassis topic at 50 Hz.
     This is a courtesy, not a safety function: any other publisher can still command the motors,
     and the vendor driver has no stop input. The real stop is LOCUS's e-stop wire cutting motor
     power.

    ros2 run / python3 ros_relay.py --ros-args -p bridge_host:=127.0.0.1
"""
import json
import math
import socket
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

POSE_PORT, ESTOP_PORT = 47810, 47811


class LocusRelay(Node):
    def __init__(self):
        super().__init__("locus_relay")
        g = lambda n, d: self.declare_parameter(n, d).value          # noqa: E731
        self.bridge = (g("bridge_host", "127.0.0.1"), g("pose_port", POSE_PORT))
        self.map_frame, self.odom_frame = g("map_frame", "map"), g("odom_frame", "odom")
        self.base_frame = g("base_frame", "base_footprint")
        self.estop_timeout = g("estop_timeout_s", 0.5)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("0.0.0.0", g("estop_port", ESTOP_PORT)))
        self.rx.setblocking(False)
        self.cmd = self.create_publisher(Twist, g("cmd_vel_topic", "controller/cmd_vel"), 1)
        self.estop = False
        self.estop_at = 0.0
        self.create_timer(1.0 / g("pose_rate_hz", 30.0), self.send_pose)
        self.create_timer(0.02, self.gate)

    def lookup(self, parent):
        try:
            t = self.tf.lookup_transform(parent, self.base_frame, Time())
        except TransformException:
            return None
        stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        if stamp and time.time() - stamp > 1.5:
            return None                                              # too old to be where the robot is
        q = t.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return t.transform.translation.x, t.transform.translation.y, yaw

    def send_pose(self):
        frame, p = "map", self.lookup(self.map_frame)
        if p is None:
            frame, p = "odom", self.lookup(self.odom_frame)
        if p is None:
            return                                                   # no pose: the bridge withholds its heartbeat
        msg = {"x": p[0], "y": p[1], "yaw": p[2], "t": time.time(), "frame": frame}
        self.tx.sendto(json.dumps(msg).encode(), self.bridge)

    def gate(self):
        try:
            while True:
                data, _ = self.rx.recvfrom(512)
                self.estop = bool(json.loads(data).get("estop"))
                self.estop_at = time.monotonic()
        except (BlockingIOError, ValueError):
            pass
        if self.estop and time.monotonic() - self.estop_at < self.estop_timeout:
            self.cmd.publish(Twist())


def main():
    rclpy.init()
    rclpy.spin(LocusRelay())


if __name__ == "__main__":
    main()
