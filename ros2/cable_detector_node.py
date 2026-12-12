#!/usr/bin/env python3
"""ROS 2 Humble node: depth image -> cable / low-obstacle hazards for Nav2 (issue #48).

NOT YET TESTED ON THE ROBOT OR IN THE SIMULATOR (blocked by #22/#24). Check topic names
with `ros2 topic list` first; the defaults below follow Hiwonder's naming on other robots.

Run (from perception/cable_detection):
    python3 ros2/cable_detector_node.py --ros-args \
        -p depth_topic:=/depth_cam/depth/image_raw \
        -p camera_info_topic:=/depth_cam/depth/camera_info \
        -p cam_height:=0.11 -p cam_pitch_deg:=0.0 -p speed:=0.3

Subscribes:
    depth_topic        sensor_msgs/Image   16UC1 (mm) or 32FC1 (m)
    camera_info_topic  sensor_msgs/CameraInfo (intrinsics; HP60C FOV model until received)
Publishes (in the node's namespace, default /cable_detector):
    hazard_points      sensor_msgs/PointCloud2  hazards in output_frame, z = height above floor
    hazard_mask        sensor_msgs/Image mono8  0 free, 1 low hazard, 2 tall, 3 unknown, 255 not evaluated
    decision           std_msgs/String          "CLEAR|AVOID|STOP: reason"
    floor_ok           std_msgs/Bool            False = floor not trusted -> robot must stop
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Header, String

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cable_detector import CameraModel, CableDetector, DetectorConfig, PolicyConfig, decide  # noqa: E402

DETECTOR_PARAMS = ["cam_height", "cam_pitch_deg", "cam_roll_deg", "min_range", "max_range",
                   "roi_half_width", "corridor_half_width", "hazard_min_height", "noise_coeff",
                   "tall_height", "max_height", "min_blob_pixels", "unknown_as_hazard"]


class CableDetectorNode(Node):
    def __init__(self):
        super().__init__("cable_detector")
        defaults = DetectorConfig()
        self.declare_parameter("depth_topic", "/depth_cam/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/depth_cam/depth/camera_info")
        self.declare_parameter("output_frame", "base_footprint")
        self.declare_parameter("camera_x_offset", 0.10)   # camera ahead of base_footprint (measure!)
        self.declare_parameter("camera_y_offset", 0.0)
        self.declare_parameter("speed", 0.3)               # configurable speed (customer requirement)
        self.declare_parameter("process_every_n", 2)       # 20 fps camera -> 10 Hz processing
        for name in DETECTOR_PARAMS:
            self.declare_parameter(name, getattr(defaults, name))

        self.cfg = DetectorConfig(**{n: self.get_parameter(n).value for n in DETECTOR_PARAMS})
        self.pol = PolicyConfig(speed=float(self.get_parameter("speed").value),
                                camera_x_offset=float(self.get_parameter("camera_x_offset").value))
        self.cam = CameraModel.hp60c_depth()
        self.det = CableDetector(self.cam, self.cfg)
        self.bridge = CvBridge()
        self.frame_count = 0

        self.create_subscription(Image, self.get_parameter("depth_topic").value, self.on_depth,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.get_parameter("camera_info_topic").value, self.on_info,
                                 qos_profile_sensor_data)
        self.pub_points = self.create_publisher(PointCloud2, "~/hazard_points", 10)
        self.pub_mask = self.create_publisher(Image, "~/hazard_mask", 10)
        self.pub_decision = self.create_publisher(String, "~/decision", 10)
        self.pub_floor = self.create_publisher(Bool, "~/floor_ok", 10)
        self.get_logger().info("cable_detector started (untested prototype, see docs/cable-detection.md)")

    def on_info(self, msg: CameraInfo):
        k = msg.k
        cam = CameraModel(msg.width, msg.height, k[0], k[4], k[2], k[5])
        if (cam.width, cam.height, round(cam.fx, 1)) != (self.cam.width, self.cam.height, round(self.cam.fx, 1)):
            self.cam = cam
            self.det = CableDetector(self.cam, self.cfg)
            self.get_logger().info(f"using camera_info intrinsics {cam}")

    def on_depth(self, msg: Image):
        self.frame_count += 1
        if self.frame_count % int(self.get_parameter("process_every_n").value):
            return
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        self.cfg.depth_scale = 1.0 if msg.encoding == "32FC1" else 0.001
        if depth.shape != (self.cam.height, self.cam.width):
            self.get_logger().warn(f"depth {depth.shape} != camera model; waiting for camera_info",
                                   throttle_duration_sec=5.0)
            return
        res = self.det.detect(np.asarray(depth))
        decision, why = decide(res, self.cfg, self.pol)

        header = Header(stamp=msg.header.stamp, frame_id=self.get_parameter("output_frame").value)
        pts = res.hazard_points.astype(np.float32)
        if len(pts):
            pts = pts.copy()
            pts[:, 0] += float(self.get_parameter("camera_x_offset").value)
            pts[:, 1] += float(self.get_parameter("camera_y_offset").value)
        self.pub_points.publish(point_cloud2.create_cloud_xyz32(header, pts.tolist()))
        mask_msg = self.bridge.cv2_to_imgmsg(res.mask, encoding="mono8")
        mask_msg.header = msg.header
        self.pub_mask.publish(mask_msg)
        self.pub_decision.publish(String(data=f"{decision}: {why}"))
        self.pub_floor.publish(Bool(data=res.floor_ok))


def main():
    rclpy.init()
    node = CableDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
