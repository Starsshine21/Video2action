#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image


class ImageTopicKeepalive(Node):
    def __init__(self, *, topic_name: str, ready_file: Path | None):
        super().__init__("image_topic_keepalive")
        self.topic_name = topic_name
        self.ready_file = ready_file
        self.bridge = CvBridge()
        self.subscription = None
        self.subscription_probe_timer = None
        self._unsupported_topic_logged = False
        self._ready_announced = False
        self._ensure_subscription()
        if self.subscription is None:
            self.subscription_probe_timer = self.create_timer(0.1, self._ensure_subscription)
        self.get_logger().info(f"keepalive 已启动，等待 {topic_name} 图像...")

    def _lookup_topic_types(self):
        for name, types in self.get_topic_names_and_types():
            if name == self.topic_name:
                return types
        return None

    def _ensure_subscription(self):
        if self.subscription is not None:
            if self.subscription_probe_timer is not None:
                self.subscription_probe_timer.cancel()
                self.subscription_probe_timer = None
            return

        topic_types = self._lookup_topic_types()
        if not topic_types:
            return

        if "sensor_msgs/msg/CompressedImage" in topic_types:
            self.subscription = self.create_subscription(
                CompressedImage,
                self.topic_name,
                self.image_callback_compressed,
                10,
            )
        elif "sensor_msgs/msg/Image" in topic_types:
            self.subscription = self.create_subscription(
                Image,
                self.topic_name,
                self.image_callback,
                10,
            )
        elif not self._unsupported_topic_logged:
            self._unsupported_topic_logged = True
            self.get_logger().error(f"话题 {self.topic_name} 不是支持的图像话题: {topic_types}")
            return

        if self.subscription is not None and self.subscription_probe_timer is not None:
            self.subscription_probe_timer.cancel()
            self.subscription_probe_timer = None

    def _mark_ready(self):
        if self._ready_announced:
            return
        self._ready_announced = True
        payload = {
            "topic": self.topic_name,
            "ready_at": time.time(),
        }
        if self.ready_file is not None:
            self.ready_file.parent.mkdir(parents=True, exist_ok=True)
            self.ready_file.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        self.get_logger().info(f"keepalive 已收到首帧：{self.topic_name}")

    def image_callback(self, msg):
        _ = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        self._mark_ready()

    def image_callback_compressed(self, msg):
        _ = msg.data
        self._mark_ready()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keep an image topic warm by maintaining a ROS subscription.")
    parser.add_argument("--topic", default="/image_web", help="Subscribed image topic.")
    parser.add_argument("--ready-file", type=Path, help="Optional file written after the first frame arrives.")
    return parser.parse_args()


def main(args=None):
    parsed = parse_args()
    rclpy.init(args=args if args is not None else sys.argv)
    node = ImageTopicKeepalive(topic_name=parsed.topic, ready_file=parsed.ready_file)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard interrupt received.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
