#!/usr/bin/env python3
"""Save real depth frames as 16-bit PNGs (mm) so the detector can be tested offline (issue #48).

Run on the robot (S4) or while playing a rosbag, then run tools/evaluate.py --folder <out>.
NOT YET TESTED: check the topic with `ros2 topic list` first.

    python3 tools/save_depth_frames.py --ros-args -p depth_topic:=/depth_cam/depth/image_raw \
        -p out:=recordings/floor_with_cable_1m -p every_n:=10 -p max_frames:=30
"""
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class Saver(Node):
    def __init__(self):
        super().__init__("save_depth_frames")
        self.declare_parameter("depth_topic", "/depth_cam/depth/image_raw")
        self.declare_parameter("out", "recordings/run")
        self.declare_parameter("every_n", 10)
        self.declare_parameter("max_frames", 30)
        self.out = Path(self.get_parameter("out").value)
        self.out.mkdir(parents=True, exist_ok=True)
        self.n = self.saved = 0
        self.bridge = CvBridge()
        self.create_subscription(Image, self.get_parameter("depth_topic").value, self.cb, qos_profile_sensor_data)

    def cb(self, msg):
        self.n += 1
        if self.n % int(self.get_parameter("every_n").value):
            return
        d = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if msg.encoding == "32FC1":
            d = np.nan_to_num(d * 1000.0).clip(0, 65535).astype(np.uint16)
        path = self.out / f"frame_{self.saved:04d}.png"
        cv2.imwrite(str(path), d)
        self.saved += 1
        self.get_logger().info(f"saved {path}")
        if self.saved >= int(self.get_parameter("max_frames").value):
            raise SystemExit


def main():
    rclpy.init()
    node = Saver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
