#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_neck_cmd(cmd_hed: dict) -> dict:
    angular_y = float(cmd_hed["angular_y"])
    angular_z = float(cmd_hed["angular_z"])
    if not (-30.0 <= angular_y <= 60.0):
        raise ValueError(f"angular_y must be in range [-30, 60], got {angular_y}.")
    if not (0.0 <= angular_z <= 180.0):
        raise ValueError(f"angular_z must be in range [0, 180], got {angular_z}.")
    return {
        "angular_y": angular_y,
        "angular_z": angular_z,
    }


def normalize_neck_payload(payload: dict) -> dict:
    if payload.get("type") != "neek":
        raise ValueError("neck payload type must be 'neek'.")
    if not isinstance(payload.get("priority"), int):
        raise ValueError("neck priority must be an integer.")

    indexed_cmds: list[tuple[int, dict]] = []
    for key, value in payload.items():
        match = re.fullmatch(r"cmd_hed_(\d+)", key)
        if not match:
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be an object.")
        if "angular_y" not in value or "angular_z" not in value:
            raise ValueError(f"{key} must contain angular_y and angular_z.")
        indexed_cmds.append((int(match.group(1)), normalize_neck_cmd(value)))

    if not indexed_cmds:
        raise ValueError("neck payload must contain at least one cmd_hed_n command.")

    indexed_cmds.sort(key=lambda item: item[0])
    normalized = {
        "type": "neek",
        "priority": int(payload["priority"]),
    }
    for index, cmd in indexed_cmds:
        normalized[f"cmd_hed_{index}"] = cmd
    return normalized


def normalize_pose(pose: dict) -> dict:
    key_order = ["l_root", "r_root", "l_mid", "r_mid", "l_tip", "r_tip"]
    normalized = {}
    for key in key_order:
        if key in pose:
            normalized[key] = float(pose[key])
    return normalized


def normalize_wing_payload(payload: dict) -> dict:
    if not isinstance(payload.get("name"), str) or not payload["name"]:
        raise ValueError("wing name must be a non-empty string.")
    if not isinstance(payload.get("priority"), int):
        raise ValueError("wing priority must be an integer.")

    normalized = {
        "name": payload["name"],
        "priority": int(payload["priority"]),
    }

    pose_count = 0
    for key, value in payload.items():
        match = re.fullmatch(r"pose_(\d+)", key)
        if not match:
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be an object.")
        actual_keys = set(value.keys())
        required_keys = {"l_root", "r_root", "l_mid", "r_mid", "l_tip", "r_tip"}
        if actual_keys != required_keys:
            raise ValueError(f"{key} must contain exactly {sorted(required_keys)}.")
        normalized[key] = normalize_pose(value)
        pose_count += 1

    if pose_count == 0:
        raise ValueError("wing payload must contain at least one pose_n command.")
    return normalized


def _infer_mode_from_payload(parsed: dict, topic: str) -> str:
    if "neck_action" in parsed and "wing_action" in parsed:
        if topic == "/cmd_hed":
            return "neck"
        if topic == "/scheduler_json":
            return "wing"
        raise ValueError("JSON contains both neck_action and wing_action; please provide --mode.")

    if "neck_action" in parsed:
        return "neck"
    if "wing_action" in parsed:
        return "wing"

    if parsed.get("type") == "neek" or any(re.fullmatch(r"cmd_hed_(\d+)", key) for key in parsed.keys()):
        return "neck"
    if "name" in parsed and any(re.fullmatch(r"pose_(\d+)", key) for key in parsed.keys()):
        return "wing"

    if topic == "/cmd_hed":
        return "neck"
    if topic == "/scheduler_json":
        return "wing"
    raise ValueError("Unable to infer payload mode from JSON content and topic.")


def extract_payload(path: Path, *, topic: str, mode: str | None) -> tuple[str, dict]:
    parsed = load_json(path)
    if not isinstance(parsed, dict):
        raise ValueError("input JSON must be an object.")

    resolved_mode = mode or _infer_mode_from_payload(parsed, topic)

    if resolved_mode == "neck":
        payload = parsed.get("neck_action", parsed)
        if not isinstance(payload, dict):
            raise ValueError("neck_action must be an object.")
        return resolved_mode, normalize_neck_payload(payload)

    if resolved_mode == "wing":
        payload = parsed.get("wing_action", parsed)
        if not isinstance(payload, dict):
            raise ValueError("wing_action must be an object.")
        return resolved_mode, normalize_wing_payload(payload)

    raise ValueError(f"Unsupported mode: {resolved_mode}")


def publish_neck_twist(
    *,
    topic: str,
    neck_payload: dict,
    count: int,
    interval: float,
    step_interval: float,
) -> None:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist

    if count < 1:
        raise ValueError("publish-count must be >= 1")

    ordered_neck_cmds: list[dict] = []
    for key, value in neck_payload.items():
        match = re.fullmatch(r"cmd_hed_(\d+)", key)
        if match:
            ordered_neck_cmds.append((int(match.group(1)), value))
    ordered_neck_cmds.sort(key=lambda item: item[0])

    rclpy.init(args=None)
    try:
        node = Node("neck_twist_publisher")
        publisher = node.create_publisher(Twist, topic, 10)

        for publish_index in range(count):
            for step_index, (_, cmd) in enumerate(ordered_neck_cmds, start=1):
                msg = Twist()
                msg.angular.y = float(cmd["angular_y"])
                msg.angular.z = float(cmd["angular_z"])
                publisher.publish(msg)
                node.get_logger().info(
                    f"published neck twist to {topic} "
                    f"({publish_index + 1}/{count}, step {step_index}/{len(ordered_neck_cmds)}) "
                    f"-> y={msg.angular.y}, z={msg.angular.z}"
                )
                rclpy.spin_once(node, timeout_sec=0.1)
                if step_index < len(ordered_neck_cmds) and step_interval > 0.0:
                    time.sleep(step_interval)
            if publish_index < count - 1 and interval > 0.0:
                time.sleep(interval)

        node.destroy_node()
    finally:
        rclpy.shutdown()


def publish_wing_json(
    *,
    topic: str,
    json_text: str,
    count: int,
    interval: float,
) -> None:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    if count < 1:
        raise ValueError("publish-count must be >= 1")

    rclpy.init(args=None)
    try:
        node = Node("wing_json_publisher")
        publisher = node.create_publisher(String, topic, 10)

        for publish_index in range(count):
            msg = String()
            msg.data = json_text
            publisher.publish(msg)
            node.get_logger().info(f"published wing json to {topic} ({publish_index + 1}/{count})")
            rclpy.spin_once(node, timeout_sec=0.1)
            if publish_index < count - 1 and interval > 0.0:
                time.sleep(interval)

        node.destroy_node()
    finally:
        rclpy.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish neck_action or wing_action from a generated robot_commands.json to ROS2."
    )
    parser.add_argument(
        "--json-file",
        type=Path,
        required=True,
        help="Path to *_robot_commands.json or a raw neck_action/wing_action JSON file.",
    )
    parser.add_argument(
        "--mode",
        choices=["neck", "wing"],
        help="Optional override. If omitted, mode is inferred from JSON content and topic.",
    )
    parser.add_argument(
        "--topic",
        "--neck-topic",
        dest="topic",
        required=True,
        help="ROS2 topic path.",
    )
    parser.add_argument(
        "--publish-count",
        type=int,
        default=1,
        help="How many times to publish the same JSON payload.",
    )
    parser.add_argument(
        "--publish-interval",
        type=float,
        default=0.5,
        help="Interval in seconds between repeated full publishes.",
    )
    parser.add_argument(
        "--step-interval",
        type=float,
        default=1.0,
        help="Only used in neck mode. Interval in seconds between consecutive cmd_hed_n steps.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the normalized payload without publishing to ROS2.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    resolved_mode, normalized = extract_payload(args.json_file, topic=args.topic, mode=args.mode)
    json_text = json.dumps(normalized, ensure_ascii=False)

    if args.dry_run:
        print(f"# resolved_mode={resolved_mode}")
        print(json.dumps(normalized, ensure_ascii=False, indent=2))
        return 0

    if resolved_mode == "neck":
        publish_neck_twist(
            topic=args.topic,
            neck_payload=normalized,
            count=args.publish_count,
            interval=args.publish_interval,
            step_interval=args.step_interval,
        )
    else:
        publish_wing_json(
            topic=args.topic,
            json_text=json_text,
            count=args.publish_count,
            interval=args.publish_interval,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
