#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
import os
import time

class JsonPublisher(Node):
    def __init__(self):
        super().__init__('json_file_publisher')
        self.publisher_ = self.create_publisher(String, '/scheduler_json', 10)
        
        # Change this to your actual JSON file name
        file_path = 'motion_1000.json'
        
        if not os.path.exists(file_path):
            self.get_logger().error('File not found: ' + file_path)
            return

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data_dict = json.load(f)
                self.json_string = json.dumps(data_dict)
            self.get_logger().info('JSON loaded successfully. Total poses: ' + str(len(data_dict)-2))
        except Exception as e:
            self.get_logger().error('Failed to parse JSON: ' + str(e))
            return

        self.publish_once()

    def publish_once(self):
        self.get_logger().info('Waiting for subscribers...')
        
        # Wait until there is at least one subscriber
        while self.publisher_.get_subscription_count() == 0:
            rclpy.spin_once(self, timeout_sec=0.1)
        
        msg = String()
        msg.data = self.json_string
        self.publisher_.publish(msg)
        
        self.get_logger().info('Message published to /scheduler_json!')
        
        # Give ROS some time to actually send the data before exiting
        time.sleep(1.0)
        raise SystemExit

def main(args=None):
    rclpy.init(args=args)
    node = JsonPublisher()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()