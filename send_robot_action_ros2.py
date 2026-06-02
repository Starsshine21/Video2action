#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist  # <--- 新增导入 Twist 消息类型


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_PATH = ROOT_DIR / "prompts" / "wing_controller_prompt.txt"
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "models_config.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "outputs" / "last_action.json"

DEFAULT_USER_COMMAND = "双手向上"

DEFAULT_REQUEST_OPTIONS = {
    "response_mode": "json_schema",
    "temperature": 0.2,
    "top_p": 0.8,
    "max_tokens": 400,
    "timeout_seconds": 60,
    "stream": False,
    "enable_thinking": False,
    "supports_enable_thinking": False,
    "thinking_budget": 128,
    "save_response": False,
    "output_file": str(DEFAULT_OUTPUT_PATH),
}

WHEEL_PUBLISH_HZ = 10.0
WHEEL_PUBLISH_INTERVAL_SEC = 1.0 / WHEEL_PUBLISH_HZ
DEFAULT_HEAD_POSITION_INFO_JSON = "[]"


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_prompt(template: str, user_command: str, head_position_info_json: str = DEFAULT_HEAD_POSITION_INFO_JSON) -> str:
    if "{{USER_COMMAND}}" not in template:
        raise ValueError("Prompt template missing {{USER_COMMAND}} placeholder.")

    prompt = template.replace("{{USER_COMMAND}}", user_command.strip())
    if "{{HEAD_POSITION_INFO}}" in prompt:
        prompt = prompt.replace("{{HEAD_POSITION_INFO}}", head_position_info_json)
    return prompt


def normalize_head_position_raw_input(raw_text: str) -> str:
    """兼容 ROS CLI 常见格式：data: '[{"id":1,...}]'。"""
    text = raw_text.strip()
    if text.lower().startswith("data:"):
        text = text.split(":", 1)[1].strip()

    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1]
    return text


def parse_head_position_payload(raw_text: str) -> list[dict]:
    text = normalize_head_position_raw_input(raw_text)
    if not text:
        return []

    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError("head-position-info must be a JSON array.")

    normalized_people = []
    for idx, person in enumerate(parsed):
        if not isinstance(person, dict):
            raise ValueError(f"head-position-info[{idx}] must be an object.")
        if "id" not in person or "distance" not in person or "yaw" not in person:
            raise ValueError(f"head-position-info[{idx}] must contain id, distance, yaw.")

        person_id = person["id"]
        distance = person["distance"]
        yaw = person["yaw"]
        if not isinstance(person_id, (int, float)):
            raise ValueError(f"head-position-info[{idx}].id must be numeric.")
        if not isinstance(distance, (int, float)):
            raise ValueError(f"head-position-info[{idx}].distance must be numeric.")
        if not isinstance(yaw, (int, float)):
            raise ValueError(f"head-position-info[{idx}].yaw must be numeric.")

        normalized_people.append(
            {
                "id": int(person_id),
                "distance": float(distance),
                "yaw": float(yaw),
            }
        )

    return normalized_people


def build_neck_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["neek"]},
            "priority": {"type": "integer"},
        },
        "required": ["type", "priority"],
        "additionalProperties": False,
    }


def build_wing_schema() -> dict:
    left_pose_schema = {
        "type": "object",
        "properties": {
            "l_mid": {"type": "number"},
            "l_tip": {"type": "number"},
            "l_root": {"type": "number"},
        },
        "required": ["l_root", "l_mid", "l_tip"],
        "additionalProperties": False,
    }

    right_pose_schema = {
        "type": "object",
        "properties": {
            "r_root": {"type": "number"},
            "r_mid": {"type": "number"},
            "r_tip": {"type": "number"},
        },
        "required": ["r_root", "r_mid", "r_tip"],
        "additionalProperties": False,
    }

    both_pose_schema = {
        "type": "object",
        "properties": {
            "l_root": {"type": "number"},
            "r_root": {"type": "number"},
            "l_mid": {"type": "number"},
            "r_mid": {"type": "number"},
            "l_tip": {"type": "number"},
            "r_tip": {"type": "number"},
        },
        "required": ["l_root", "r_root", "l_mid", "r_mid", "l_tip", "r_tip"],
        "additionalProperties": False,
    }

    pose_schema = {
        "oneOf": [
            left_pose_schema,
            right_pose_schema,
            both_pose_schema,
        ]
    }

    properties = {
        "name": {"type": "string"},
        "priority": {"type": "integer"},
    }
    for i in range(1, 7):
        properties[f"pose_{i}"] = pose_schema

    return {
        "type": "object",
        "properties": properties,
        "required": ["name", "priority"],
        "additionalProperties": False,
    }


def build_wheel_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["wheel"]},
            "priority": {"type": "integer"},
            "duration": {"type": "number"},
            "cmd_vel": {
                "type": "object",
                "properties": {
                    "linear_x": {"type": "number"},
                    "angular_z": {"type": "number"},
                },
                "required": ["linear_x", "angular_z"],
                "additionalProperties": False,
            },
        },
        "required": ["type", "priority", "duration", "cmd_vel"],
        "additionalProperties": False,
    }


def build_payload(
    model: str,
    prompt: str,
    options: dict,
) -> dict:
    response_mode = options["response_mode"]
    response_format = {"type": "json_object"}
    if response_mode == "json_schema":
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "robot_action",
                "description": "Robot action payload with neck, wing and wheel control",
                "schema": {
                    "type": "object",
                    "properties": {
                        "neck": build_neck_schema(),
                        "wing": build_wing_schema(),
                        "wheel": build_wheel_schema(),
                    },
                    "required": ["neck", "wing", "wheel"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You convert robot action instructions into strict json only. "
                    "Return a single JSON object with exactly three keys: neck, wing, and wheel. Nothing else."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": options["temperature"],
        "top_p": options["top_p"],
        "max_tokens": options["max_tokens"],
        "stream": options["stream"],
        "response_format": response_format,
    }

    if options.get("provider") == "bigmodel":
        payload["thinking"] = {
            "type": "enabled" if options["enable_thinking"] else "disabled"
        }
    elif options.get("provider") == "dashscope" and options.get("supports_enable_thinking"):
        payload["enable_thinking"] = bool(options["enable_thinking"])
        if options["enable_thinking"]:
            payload["thinking_budget"] = options["thinking_budget"]
    elif options["enable_thinking"]:
        payload["enable_thinking"] = True
        payload["thinking_budget"] = options["thinking_budget"]

    if options["stream"]:
        payload["stream_options"] = {"include_usage": True}

    return payload


def resolve_endpoint(config: dict, model_id: str | None) -> tuple[str, str, str, dict]:
    if "models" in config:
        selected_id = model_id or config.get("currentModel")
        if not selected_id:
            raise ValueError("models_config.json missing currentModel and no --model-id was provided.")

        selected = None
        for model in config["models"]:
            if model.get("id") == selected_id or model.get("modelName") == selected_id:
                selected = model
                break

        if not selected:
            raise ValueError(f"Model '{selected_id}' not found in config.")

        api_url = selected["apiUrl"]
        if api_url.rstrip("/").endswith("/chat/completions"):
            endpoint = api_url
        else:
            endpoint = api_url.rstrip("/") + "/chat/completions"

        runtime_options = dict(DEFAULT_REQUEST_OPTIONS)
        runtime_options.update(config.get("requestDefaults", {}))
        runtime_options.update(selected.get("requestOptions", {}))
        if "bigmodel.cn" in endpoint:
            runtime_options["provider"] = "bigmodel"
        elif "dashscope.aliyuncs.com" in endpoint:
            runtime_options["provider"] = "dashscope"
        else:
            runtime_options["provider"] = "generic"
        return endpoint, selected["modelName"], selected.get("apiKey", ""), runtime_options

    base_url = config["base_url"]
    endpoint = base_url.rstrip("/") + "/chat/completions"
    api_key = config.get("api_key", "")
    if not api_key and config.get("api_key_env"):
        api_key = os.environ.get(config["api_key_env"], "")

    runtime_options = dict(DEFAULT_REQUEST_OPTIONS)
    runtime_options.update(config)
    if "bigmodel.cn" in endpoint:
        runtime_options["provider"] = "bigmodel"
    elif "dashscope.aliyuncs.com" in endpoint:
        runtime_options["provider"] = "dashscope"
    else:
        runtime_options["provider"] = "generic"
    return endpoint, config["model"], api_key, runtime_options


def extract_stream_text(delta: dict, field_name: str) -> str:
    value = delta.get(field_name, "")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        fragments = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                fragments.append(item.get("text", ""))
        return "".join(fragments)
    return ""


def post_chat_completions(endpoint: str, api_key: str, payload: dict, timeout_seconds: int) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url=endpoint,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        if payload.get("stream"):
            content_parts = []
            reasoning_parts = []

            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data: "):
                    continue

                data_line = line[6:]
                if data_line == "[DONE]":
                    break

                chunk = json.loads(data_line)
                try:
                    delta = chunk["choices"][0]["delta"]
                except (KeyError, IndexError, TypeError):
                    continue

                reasoning_parts.append(extract_stream_text(delta, "reasoning_content"))
                content_parts.append(extract_stream_text(delta, "content"))

            return {
                "choices": [
                    {
                        "message": {
                            "content": "".join(content_parts),
                            "reasoning_content": "".join(reasoning_parts),
                        }
                    }
                ]
            }

        body = response.read().decode("utf-8")
        return json.loads(body)


def extract_content(response_json: dict) -> str:
    try:
        message = response_json["choices"][0]["message"]
        content = message["content"]
        if isinstance(content, str) and content.strip():
            return content

        reasoning = message.get("reasoning_content", "")
        finish_reason = response_json["choices"][0].get("finish_reason", "")
        if reasoning:
            raise ValueError(
                "Model returned reasoning_content but empty content. "
                f"finish_reason={finish_reason or 'unknown'}"
            )
        return content
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected API response structure: {response_json}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Insert a user action into the prompt template and send it to an OpenAI-compatible API."
    )
    parser.add_argument(
        "--command",
        default=DEFAULT_USER_COMMAND,
        help=(
            'User action instruction to inject into the prompt, for example: "挥手". '
            f'If omitted, defaults to: "{DEFAULT_USER_COMMAND}"'
        ),
    )
    parser.add_argument(
        "--prompt-file",
        default=str(DEFAULT_PROMPT_PATH),
        help="Path to the prompt template file.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the API config JSON file. Supports models_config.json and base_url-style config.",
    )
    parser.add_argument(
        "--model-id",
        help="Optional model id override when using models_config.json.",
    )
    parser.add_argument(
        "--save-prompt",
        help="Optional path to save the rendered prompt for inspection.",
    )
    parser.add_argument(
        "--response-mode",
        choices=["json_schema", "json_object"],
        help="Optional override for structured output mode.",
    )
    parser.add_argument(
        "--output-file",
        help="Optional path to save the returned action JSON.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Optional override: enable streaming output mode.",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Optional override: enable thinking mode if the selected model supports it.",
    )
    parser.add_argument(
        "--timing-output",
        help="Optional path to save fine-grained timing breakdown as JSON.",
    )
    parser.add_argument(
        "--wing-topic",
        default="/scheduler_json",
        help="ROS2 topic used to publish the Wing action JSON string.",
    )
    parser.add_argument(
        "--neck-topic",
        default="/cmd_hed",
        help="ROS2 topic used to publish the Neck action Twist msgs.",
    )
    parser.add_argument(
        "--wheel-topic",
        default="/cmd_vel",
        help="ROS2 topic used to publish the Wheel action Twist msgs.",
    )
    parser.add_argument(
        "--publish-count",
        type=int,
        default=1,
        help="How many times to publish the same action cycle. Default: 1.",
    )
    parser.add_argument(
        "--publish-interval",
        type=float,
        default=0.2,
        help="Interval seconds between repeated action cycles. Default: 0.2.",
    )
    parser.add_argument(
        "--json-input",
        help=(
            "Optional raw JSON string to publish directly without calling LLM API. "
            "Supports forms like: data: '{\"name\": ...}'"
        ),
    )
    parser.add_argument(
        "--head-position-info",
        default=DEFAULT_HEAD_POSITION_INFO_JSON,
        help=(
            "Optional people info JSON array used by prompt context. "
            "Supports forms like: data: '[{\"id\":9,\"distance\":0.52,\"yaw\":24.6}]'"
        ),
    )
    return parser.parse_args()


def normalize_raw_json_input(raw_text: str) -> str:
    """兼容 ROS CLI 常见输入：data: '{...}'。"""
    text = raw_text.strip()
    if text.lower().startswith("data:"):
        text = text.split(":", 1)[1].strip()

    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1]
    return text


def execute_ros2_publishing(
    wing_topic: str,
    wing_json_text: str,
    neck_topic: str,
    ordered_neck_cmds: list,
    wheel_topic: str,
    wheel_cmd: dict,
    count: int,
    loop_interval: float,
    step_interval: float = 3.0
) -> None:
    """
    统一发布 Wing JSON、Neck Twist 序列、Wheel Twist。
    - wing_json_text 将作为 String 一次性发布。
    - ordered_neck_cmds 将遍历发送为 Twist 格式，相邻动作间隔 step_interval(默认 3 秒)。
    - wheel_cmd 将转换为 Twist(linear.x, angular.z) 发布。
    """
    if count < 1:
        raise ValueError("publish-count must be >= 1")

    rclpy.init(args=None)
    try:
        node = Node("robot_action_publisher")
        wing_pub = node.create_publisher(String, wing_topic, 10)
        neck_pub = node.create_publisher(Twist, neck_topic, 10)
        wheel_pub = node.create_publisher(Twist, wheel_topic, 10)

        for c in range(count):
            # 1. 瞬间下发翅膀动作(JSON文本)
            msg_wing = String()
            msg_wing.data = wing_json_text
            wing_pub.publish(msg_wing)
            node.get_logger().info(f"已发布翅膀指令到 {wing_topic} ({c + 1}/{count})")
            rclpy.spin_once(node, timeout_sec=0.1)

            # 2. 依次下发脖子动作(Twist格式)，每发完一个强制等待 3 秒
            for i, cmd in enumerate(ordered_neck_cmds):
                msg_twist = Twist()
                # 提取并赋值到 Twist 的 angular (y, z)
                msg_twist.angular.y = float(cmd.get("angular_y", 0.0))
                msg_twist.angular.z = float(cmd.get("angular_z", 0.0))

                neck_pub.publish(msg_twist)
                node.get_logger().info(
                    f"已发布头部指令 [{i + 1}/{len(ordered_neck_cmds)}] 到 {neck_topic} "
                    f"-> y: {msg_twist.angular.y}, z: {msg_twist.angular.z}"
                )
                rclpy.spin_once(node, timeout_sec=0.1)

                # 不是最后一个动作的话，就等待 3 秒
                if i < len(ordered_neck_cmds) - 1:
                    time.sleep(step_interval)

            # 3. 根据 duration 以 10Hz 连续发布底盘速度指令(Twist)
            publish_wheel_for_duration(
                node=node,
                wheel_pub=wheel_pub,
                wheel_topic=wheel_topic,
                wheel_cmd=wheel_cmd,
            )

            # 如果用户要求循环发送多遍（publish-count > 1），在整个周期结束后等待 loop_interval
            if c < count - 1 and loop_interval > 0:
                time.sleep(loop_interval)

        node.destroy_node()
    finally:
        rclpy.shutdown()


def publish_wheel_for_duration(
    node: Node,
    wheel_pub,
    wheel_topic: str,
    wheel_cmd: dict,
) -> int:
    """按 duration 以 10Hz 连续发布底盘速度。duration<=0 时仍发布 1 次。"""
    duration_ms = float(wheel_cmd["duration"])
    duration_sec = max(0.0, duration_ms / 1000.0)
    linear_x = float(wheel_cmd["cmd_vel"]["linear_x"])
    angular_z = float(wheel_cmd["cmd_vel"]["angular_z"])

    published = 0
    start = time.perf_counter()
    while True:
        if published > 0 and (time.perf_counter() - start) >= duration_sec:
            break

        msg_wheel = Twist()
        msg_wheel.linear.x = linear_x
        msg_wheel.angular.z = angular_z
        wheel_pub.publish(msg_wheel)
        rclpy.spin_once(node, timeout_sec=0.0)
        published += 1

        if duration_sec <= 0.0:
            break
        time.sleep(WHEEL_PUBLISH_INTERVAL_SEC)

    node.get_logger().info(
        f"已发布底盘指令到 {wheel_topic} -> linear_x: {linear_x}, angular_z: {angular_z}, "
        f"duration_ms: {duration_ms}, published_count: {published}, hz: {WHEEL_PUBLISH_HZ}"
    )
    return published


def validate_neck_payload(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Neck payload must be a JSON object.")

    if payload.get("type") != "neek":
        raise ValueError("Neck payload type must be 'neek'.")
    if not isinstance(payload.get("priority"), int):
        raise ValueError("priority must be an integer.")

    cmd_hed_count = 0
    for key in payload:
        if key.startswith("cmd_hed"):
            cmd_hed_count += 1
            if cmd_hed_count > 6:
                raise ValueError("最多支持6个脖子动作 (cmd_hed_1 ~ cmd_hed_6)")

    for key, value in payload.items():
        match = re.fullmatch(r"cmd_hed_(\d+)", key)
        if match:
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be an object.")
            for k in ("angular_y", "angular_z"):
                if k not in value:
                    raise ValueError(f"{key} must contain '{k}'.")
                if not isinstance(value[k], (int, float)):
                    raise ValueError(f"{key}.{k} must be numeric.")
            angular_y = float(value["angular_y"])
            angular_z = float(value["angular_z"])
            if not (-30.0 <= angular_y <= 60.0):
                raise ValueError(f"{key}.angular_y must be in range [-30, 60], got {angular_y}.")
            if not (0.0 <= angular_z <= 180.0):
                raise ValueError(f"{key}.angular_z must be in range [0, 180], got {angular_z}.")

    return payload


def validate_wing_payload(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Wing payload must be a JSON object.")

    if not isinstance(payload.get("name"), str) or not payload["name"]:
        raise ValueError("name must be a non-empty string.")
    if not isinstance(payload.get("priority"), int):
        raise ValueError("priority must be an integer.")

    pose_key_sets = set()
    for key, value in payload.items():
        match = re.fullmatch(r"pose_(\d+)", key)
        if match:
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be an object.")
            actual_keys = set(value.keys())
            valid_key_sets = {
                frozenset({"l_root", "l_mid", "l_tip"}): "left_only",
                frozenset({"r_root", "r_mid", "r_tip"}): "right_only",
                frozenset({"l_root", "r_root", "l_mid", "r_mid", "l_tip", "r_tip"}): "both",
            }
            if frozenset(actual_keys) not in valid_key_sets:
                raise ValueError(
                    f"{key} keys mismatch. "
                    "Expected left-only, right-only, or both-wing fields."
                )
            for k, v in value.items():
                if not isinstance(v, (int, float)):
                    raise ValueError(f"{key}.{k} must be numeric.")
            pose_key_sets.add(frozenset(value.keys()))

    if pose_key_sets and len(pose_key_sets) != 1:
        raise ValueError("pose_n entries must use the same side field set.")

    return payload


def validate_wheel_payload(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Wheel payload must be a JSON object.")

    if payload.get("type") != "wheel":
        raise ValueError("Wheel payload type must be 'wheel'.")
    if not isinstance(payload.get("priority"), int):
        raise ValueError("wheel.priority must be an integer.")

    duration = payload.get("duration")
    if not isinstance(duration, (int, float)):
        raise ValueError("wheel.duration must be numeric(milliseconds).")
    if float(duration) < 0.0:
        raise ValueError("wheel.duration must be >= 0.")

    cmd_vel = payload.get("cmd_vel")
    if not isinstance(cmd_vel, dict):
        raise ValueError("wheel.cmd_vel must be an object.")
    for key in ("linear_x", "angular_z"):
        if key not in cmd_vel:
            raise ValueError(f"wheel.cmd_vel must contain '{key}'.")
        if not isinstance(cmd_vel[key], (int, float)):
            raise ValueError(f"wheel.cmd_vel.{key} must be numeric.")

    return payload


def normalize_pose(pose: dict) -> dict:
    key_order = ["l_root", "r_root", "l_mid", "r_mid", "l_tip", "r_tip"]
    normalized = {}
    for key in key_order:
        if key in pose:
            normalized[key] = float(pose[key])
    return normalized


def normalize_neck_cmd(cmd_hed: dict) -> dict:
    return {
        "angular_y": float(cmd_hed["angular_y"]),
        "angular_z": float(cmd_hed["angular_z"]),
    }


def normalize_neck_payload(payload: dict) -> dict:
    normalized = {
        "type": payload["type"],
        "priority": int(payload["priority"]),
    }
    for key, value in payload.items():
        match = re.fullmatch(r"cmd_hed_(\d+)", key)
        if match:
            normalized[key] = normalize_neck_cmd(value)
    return normalized


def normalize_wing_payload(payload: dict) -> dict:
    normalized = {
        "name": payload["name"],
        "priority": int(payload["priority"]),
    }
    for key, value in payload.items():
        match = re.fullmatch(r"pose_(\d+)", key)
        if match:
            normalized[key] = normalize_pose(value)
    return normalized


def normalize_wheel_payload(payload: dict) -> dict:
    return {
        "type": payload["type"],
        "priority": int(payload["priority"]),
        "duration": float(payload["duration"]),
        "cmd_vel": {
            "linear_x": float(payload["cmd_vel"]["linear_x"]),
            "angular_z": float(payload["cmd_vel"]["angular_z"]),
        },
    }


def apply_cli_overrides(runtime_options: dict, args: argparse.Namespace) -> dict:
    options = dict(runtime_options)
    if args.response_mode:
        options["response_mode"] = args.response_mode
    if args.output_file:
        options["output_file"] = args.output_file
        options["save_response"] = True
    if args.stream:
        options["stream"] = True
    if args.thinking:
        options["enable_thinking"] = True
    return options


def main() -> int:
    total_start = time.perf_counter()
    args = parse_args()

    prompt_path = Path(args.prompt_file)
    config_path = Path(args.config)
    timing = {}

    stage_start = time.perf_counter()
    try:
        parsed_head_position = parse_head_position_payload(args.head_position_info)
        head_position_info_json = json.dumps(parsed_head_position, ensure_ascii=False)
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"Invalid --head-position-info: {exc}", file=sys.stderr)
        return 6

    template = load_text(prompt_path)
    prompt = build_prompt(template, args.command, head_position_info_json)
    timing["prepare_prompt_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)

    if args.save_prompt:
        stage_start = time.perf_counter()
        Path(args.save_prompt).write_text(prompt, encoding="utf-8")
        timing["save_prompt_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)

    if args.json_input:
        runtime_options = apply_cli_overrides(dict(DEFAULT_REQUEST_OPTIONS), args)
        stage_start = time.perf_counter()
        content = normalize_raw_json_input(args.json_input)
        timing["prepare_direct_json_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)
        try:
            parsed = json.loads(content)
            validated_neck = validate_neck_payload(parsed.get("neck", {}))
            validated_wing = validate_wing_payload(parsed.get("wing", {}))
            validated_wheel = validate_wheel_payload(parsed.get("wheel", {}))
            normalized_neck = normalize_neck_payload(validated_neck)
            normalized_wing = normalize_wing_payload(validated_wing)
            normalized_wheel = normalize_wheel_payload(validated_wheel)
            timing["validate_and_normalize_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"Invalid model output: {exc}", file=sys.stderr)
            print(content)
            return 5
    else:
        stage_start = time.perf_counter()
        config = load_json(config_path)
        endpoint, model_name, api_key, runtime_options = resolve_endpoint(config, args.model_id)
        runtime_options = apply_cli_overrides(runtime_options, args)
        timing["load_config_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)

        if not api_key:
            print(
                "Missing API key in config. models_config.json should provide apiKey for the selected model.",
                file=sys.stderr,
            )
            return 2

        timeout_seconds = runtime_options["timeout_seconds"]
        response_mode = runtime_options["response_mode"]

        request_elapsed_ms = None
        for attempt_mode in [response_mode, "json_object"] if response_mode == "json_schema" else [response_mode]:
            attempt_options = dict(runtime_options)
            attempt_options["response_mode"] = attempt_mode
            payload = build_payload(model=model_name, prompt=prompt, options=attempt_options)

            try:
                stage_start = time.perf_counter()
                response_json = post_chat_completions(
                    endpoint=endpoint,
                    api_key=api_key,
                    payload=payload,
                    timeout_seconds=timeout_seconds,
                )
                request_elapsed_ms = round((time.perf_counter() - stage_start) * 1000, 2)
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if attempt_mode == "json_schema" and exc.code == 400:
                    continue
                print(f"HTTP error {exc.code}: {body}", file=sys.stderr)
                return 3
            except urllib.error.URLError as exc:
                print(f"Network error: {exc}", file=sys.stderr)
                return 4

        timing["api_roundtrip_ms"] = request_elapsed_ms

        stage_start = time.perf_counter()
        content = extract_content(response_json)
        timing["extract_content_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)

    try:
        stage_start = time.perf_counter()
        parsed = json.loads(content)
        validated_neck = validate_neck_payload(parsed.get("neck", {}))
        validated_wing = validate_wing_payload(parsed.get("wing", {}))
        validated_wheel = validate_wheel_payload(parsed.get("wheel", {}))
        normalized_neck = normalize_neck_payload(validated_neck)
        normalized_wing = normalize_wing_payload(validated_wing)
        normalized_wheel = normalize_wheel_payload(validated_wheel)
        timing["validate_and_normalize_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"Invalid model output: {exc}", file=sys.stderr)
        print(content)
        return 5

    if runtime_options.get("save_response", False):
        stage_start = time.perf_counter()
        result = {"neck": normalized_neck, "wing": normalized_wing, "wheel": normalized_wheel}
        save_json(Path(runtime_options["output_file"]), result)
        timing["save_output_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)

    # =============== 提取头部动作并排序 ===============
    neck_items = []
    for key, val in normalized_neck.items():
        match = re.fullmatch(r"cmd_hed_(\d+)", key)
        if match:
            neck_items.append((int(match.group(1)), val))
    # 按照数字 1, 2, 3... 排序，确保动作执行顺序正确
    neck_items.sort(key=lambda x: x[0])
    ordered_neck_cmds = [item[1] for item in neck_items]
    # ================================================

    stage_start = time.perf_counter()
    # =============== 统一调用最新的发布函数 ===============
    execute_ros2_publishing(
        wing_topic=args.wing_topic,
        wing_json_text=json.dumps(normalized_wing, ensure_ascii=False),
        neck_topic=args.neck_topic,
        ordered_neck_cmds=ordered_neck_cmds,
        wheel_topic=args.wheel_topic,
        wheel_cmd=normalized_wheel,
        count=args.publish_count,
        loop_interval=args.publish_interval,
        step_interval=1.0  # <--- 在这里控制头部的每次运动间隔为 3 秒
    )
    # ================================================
    timing["publish_ros2_ms"] = round((time.perf_counter() - stage_start) * 1000, 2)

    timing["total_ms"] = round((time.perf_counter() - total_start) * 1000, 2)

    if args.timing_output:
        save_json(Path(args.timing_output), timing)

    print(json.dumps(normalized_neck, ensure_ascii=False, indent=2))
    print(json.dumps(normalized_wing, ensure_ascii=False, indent=2))
    print(json.dumps(normalized_wheel, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
