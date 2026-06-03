#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

DEADLINE_MISS_THRESHOLD_SECONDS = 0.02


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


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


def extract_payload_from_parsed(parsed: dict, *, topic: str, mode: str | None) -> tuple[str, dict]:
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


def extract_payload(path: Path, *, topic: str, mode: str | None) -> tuple[str, dict]:
    return extract_payload_from_parsed(load_json(path), topic=topic, mode=mode)


def infer_mode_from_topic(topic: str) -> str:
    if topic == "/cmd_hed":
        return "neck"
    if topic == "/scheduler_json":
        return "wing"
    raise ValueError("Unable to infer mode from topic; please provide --mode.")


def load_stream_state(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return load_json(path)
    except (OSError, json.JSONDecodeError):
        return None


def wait_for_stream_state(stream_dir: Path, *, timeout: float = 5.0) -> dict:
    state_path = stream_dir / "stream_state.json"
    deadline = None if timeout <= 0.0 else time.monotonic() + timeout
    while True:
        state = load_stream_state(state_path)
        if isinstance(state, dict):
            return state
        if deadline is not None and time.monotonic() >= deadline:
            raise FileNotFoundError(f"Timed out waiting for stream state under {stream_dir}")
        time.sleep(0.05)


def wait_for_gate_file(path: Path, *, timeout: float = 0.0) -> None:
    deadline = None if timeout <= 0.0 else time.monotonic() + timeout
    while True:
        if path.exists():
            return
        if deadline is not None and time.monotonic() >= deadline:
            raise FileNotFoundError(f"Timed out waiting for playback gate file: {path}")
        time.sleep(0.05)


def merge_playback_state(path: Path | None, updates: dict) -> None:
    if path is None:
        return
    payload = load_stream_state(path)
    if not isinstance(payload, dict):
        payload = {}
    payload.update(updates)
    write_json_atomic(path, payload)


def build_publish_metrics(
    *,
    target_step_interval: float,
    parent_launch_monotonic: float | None,
    script_started_at: float,
    publish_started_at: float,
    first_publish_at: float | None,
    last_publish_at: float | None,
    process_finished_at: float,
    published_steps: int,
    deadline_miss_count: int,
    deadline_miss_total_seconds: float,
    deadline_miss_max_seconds: float,
    publish_call_total_seconds: float,
    publish_call_max_seconds: float,
) -> dict:
    startup_delay_seconds = 0.0
    pre_script_startup_seconds = 0.0
    publish_duration_seconds = 0.0
    tail_after_last_publish_seconds = 0.0
    process_total_runtime_seconds = max(0.0, process_finished_at - script_started_at)
    actual_rate_hz = 0.0
    avg_publish_call_seconds = 0.0
    if parent_launch_monotonic is not None:
        pre_script_startup_seconds = max(0.0, script_started_at - parent_launch_monotonic)
    if first_publish_at is not None:
        startup_delay_seconds = max(0.0, first_publish_at - publish_started_at)
    if first_publish_at is not None and last_publish_at is not None and last_publish_at >= first_publish_at:
        publish_duration_seconds = max(0.0, last_publish_at - first_publish_at)
    if last_publish_at is not None:
        tail_after_last_publish_seconds = max(0.0, process_finished_at - last_publish_at)
    if published_steps > 1 and publish_duration_seconds > 0.0:
        actual_rate_hz = (published_steps - 1) / publish_duration_seconds
    elif published_steps == 1:
        actual_rate_hz = float("inf")
    if published_steps > 0:
        avg_publish_call_seconds = publish_call_total_seconds / published_steps

    return {
        "published_steps": int(published_steps),
        "target_step_interval_seconds": round(float(target_step_interval), 6),
        "target_rate_hz": (0.0 if target_step_interval <= 0.0 else round(1.0 / target_step_interval, 6)),
        "pre_script_startup_seconds": round(pre_script_startup_seconds, 3),
        "startup_delay_seconds": round(startup_delay_seconds, 3),
        "publish_duration_seconds": round(publish_duration_seconds, 3),
        "tail_after_last_publish_seconds": round(tail_after_last_publish_seconds, 3),
        "process_total_runtime_seconds": round(process_total_runtime_seconds, 3),
        "actual_rate_hz": ("inf" if actual_rate_hz == float("inf") else round(actual_rate_hz, 6)),
        "deadline_miss_count": int(deadline_miss_count),
        "deadline_miss_total_seconds": round(deadline_miss_total_seconds, 3),
        "deadline_miss_max_seconds": round(deadline_miss_max_seconds, 3),
        "publish_call_total_seconds": round(publish_call_total_seconds, 3),
        "publish_call_avg_seconds": round(avg_publish_call_seconds, 6),
        "publish_call_max_seconds": round(publish_call_max_seconds, 6),
    }


def iter_stream_steps(
    stream_dir: Path,
    *,
    playback_state_path: Path | None = None,
    playback_mode: str | None = None,
    min_stall_seconds: float = 0.5,
):
    state_path = stream_dir / "stream_state.json"
    steps_path = stream_dir / "robot_steps.jsonl"
    handle = None
    emitted_steps = 0
    wait_event_count = 0
    wait_total_seconds = 0.0
    wait_max_seconds = 0.0
    stall_count = 0
    stall_total_seconds = 0.0
    wait_started_at: float | None = None
    playback_status = "running"

    def persist_playback_state(*, stalled: bool, current_wait_seconds: float = 0.0) -> None:
        if playback_state_path is None:
            return
        payload = {
            "mode": playback_mode or "",
            "status": playback_status,
            "emitted_steps": emitted_steps,
            "wait_event_count": wait_event_count,
            "wait_total_seconds": round(wait_total_seconds, 3),
            "wait_max_seconds": round(wait_max_seconds, 3),
            "stall_count": stall_count,
            "stall_total_seconds": round(stall_total_seconds, 3),
            "stalled": stalled,
            "current_wait_seconds": round(current_wait_seconds, 3),
        }
        merge_playback_state(playback_state_path, payload)

    persist_playback_state(stalled=False)
    try:
        while True:
            if handle is None and steps_path.exists():
                handle = steps_path.open("r", encoding="utf-8")
            if handle is not None:
                cursor = handle.tell()
                line = handle.readline()
                if line:
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        handle.seek(cursor)
                        time.sleep(0.05)
                        continue
                    if not isinstance(payload, dict):
                        raise ValueError("Stream step line must be a JSON object.")
                    payload["_stream_step_read_wall_time"] = round(time.time(), 6)
                    if wait_started_at is not None:
                        waited = max(0.0, time.monotonic() - wait_started_at)
                        if waited > 0.0:
                            wait_event_count += 1
                            wait_total_seconds += waited
                            wait_max_seconds = max(wait_max_seconds, waited)
                        if waited >= min_stall_seconds:
                            stall_count += 1
                            stall_total_seconds += waited
                        wait_started_at = None
                    emitted_steps += 1
                    persist_playback_state(stalled=False)
                    yield payload
                    continue
            state = load_stream_state(state_path)
            if isinstance(state, dict):
                status = str(state.get("status", "")).strip().lower()
                if status == "failed":
                    playback_status = "failed"
                    persist_playback_state(
                        stalled=wait_started_at is not None,
                        current_wait_seconds=0.0 if wait_started_at is None else max(0.0, time.monotonic() - wait_started_at),
                    )
                    error = str(state.get("error") or "stream conversion failed")
                    raise RuntimeError(error)
                if status == "finished":
                    playback_status = "finished"
                    persist_playback_state(
                        stalled=wait_started_at is not None,
                        current_wait_seconds=0.0 if wait_started_at is None else max(0.0, time.monotonic() - wait_started_at),
                    )
                    break
            if emitted_steps > 0:
                if wait_started_at is None:
                    wait_started_at = time.monotonic()
                persist_playback_state(
                    stalled=(time.monotonic() - wait_started_at) >= min_stall_seconds,
                    current_wait_seconds=max(0.0, time.monotonic() - wait_started_at),
                )
            time.sleep(0.05)
    finally:
        if playback_status == "running":
            playback_status = "finished"
        persist_playback_state(
            stalled=False,
            current_wait_seconds=0.0,
        )
        if handle is not None:
            handle.close()


def resolve_step_interval(
    *,
    parsed: dict,
    requested_fps: float | None,
    requested_step_interval: float | None,
) -> float:
    if requested_step_interval is not None:
        if requested_step_interval < 0.0:
            raise ValueError("step-interval must be >= 0.")
        return float(requested_step_interval)

    if requested_fps is not None:
        if requested_fps <= 0.0:
            raise ValueError("fps must be > 0.")
        return 1.0 / float(requested_fps)

    metadata_step_interval = parsed.get("step_interval_seconds")
    if metadata_step_interval is not None:
        value = float(metadata_step_interval)
        if value < 0.0:
            raise ValueError("step_interval_seconds in input JSON must be >= 0.")
        return value

    metadata_fps = parsed.get("command_fps")
    if metadata_fps is not None:
        value = float(metadata_fps)
        if value <= 0.0:
            raise ValueError("command_fps in input JSON must be > 0.")
        return 1.0 / value

    return 1.0


def resolve_neck_step_interval(
    *,
    parsed: dict,
    requested_fps: float | None,
    requested_step_interval: float | None,
) -> float:
    return resolve_step_interval(
        parsed=parsed,
        requested_fps=requested_fps,
        requested_step_interval=requested_step_interval,
    )


def scale_interval_for_speed(interval: float, speed: float) -> float:
    if speed <= 0.0:
        raise ValueError("speed must be > 0.")
    if interval <= 0.0:
        return interval
    return float(interval) / float(speed)


def sleep_until(deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining > 0.0:
        time.sleep(remaining)


def wait_for_subscribers(
    *,
    node,
    publisher,
    topic: str,
    timeout: float = 0.0,
    require_subscriber: bool = False,
    quiet: bool = False,
) -> int:
    deadline = time.monotonic() + max(timeout, 0.0)
    count = int(publisher.get_subscription_count())
    while count < 1 and time.monotonic() < deadline:
        rclpy = __import__("rclpy")
        rclpy.spin_once(node, timeout_sec=0.05)
        count = int(publisher.get_subscription_count())
    if count < 1:
        message = (
            f"no active subscriber detected on {topic}; "
            "a local publish call can still succeed, but the robot will not receive this message"
        )
        if require_subscriber:
            node.get_logger().error(f"{message}; aborting because --require-subscriber is set")
        else:
            node.get_logger().warn(message)
    elif count >= 1 and not quiet:
        node.get_logger().info(f"detected {count} subscriber(s) on {topic}")
    if count < 1 and require_subscriber:
        raise RuntimeError(f"no active subscriber detected on {topic}; message was not published")
    return count


def spin_for(node, seconds: float) -> None:
    seconds = max(0.0, float(seconds))
    if seconds <= 0.0:
        return
    rclpy = __import__("rclpy")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        timeout = min(0.05, max(0.0, deadline - time.monotonic()))
        rclpy.spin_once(node, timeout_sec=timeout)


def log_publish_result(node, *, message: str, subscriber_count: int) -> None:
    if subscriber_count < 1:
        node.get_logger().warn(
            f"SEND WARN: {message} subscribers_at_send=0; no receiving endpoint was observed on this ROS graph"
        )
    else:
        node.get_logger().info(f"SEND OK: {message} subscribers_at_send={subscriber_count}")


def update_subscriber_metrics(
    subscriber_count: int,
    *,
    zero_count: int,
    min_count: int | None,
    max_count: int | None,
) -> tuple[int, int | None, int | None]:
    if subscriber_count < 1:
        zero_count += 1
    min_count = subscriber_count if min_count is None else min(min_count, subscriber_count)
    max_count = subscriber_count if max_count is None else max(max_count, subscriber_count)
    return zero_count, min_count, max_count


def append_subscriber_metrics(
    metrics: dict,
    *,
    zero_count: int,
    min_count: int | None,
    max_count: int | None,
) -> dict:
    metrics.update(
        {
            "zero_subscriber_publish_count": int(zero_count),
            "min_subscriber_count_at_send": int(min_count or 0),
            "max_subscriber_count_at_send": int(max_count or 0),
        }
    )
    return metrics


def stream_step_capture_timestamp(stream_step: dict) -> float | None:
    value = stream_step.get("capture_timestamp")
    return stream_step_float(value)


def stream_step_float(value) -> float | None:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


def positive_delta_seconds(later: float | None, earlier: float | None) -> float | None:
    if later is None or earlier is None:
        return None
    delta = float(later) - float(earlier)
    if not math.isfinite(delta) or delta < -5.0 or delta > 3600.0:
        return None
    return max(0.0, delta)


class StreamLatencyTracker:
    def __init__(self, *, mode: str):
        self.mode = mode
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_latency: float | None = None
        self.max_latency: float | None = None
        self.latest: dict = {}

    def record(
        self,
        stream_step: dict,
        *,
        publish_wall_time: float,
        publish_started_wall_time: float | None = None,
        publish_call_seconds: float | None = None,
        step_index: int,
        publish_index: int,
        subscriber_count: int,
    ) -> dict:
        capture_timestamp = stream_step_capture_timestamp(stream_step)
        if capture_timestamp is None:
            return {}
        latency = publish_wall_time - capture_timestamp
        if not math.isfinite(latency) or latency < -5.0 or latency > 3600.0:
            return {
                "latency_status": "invalid_capture_timestamp",
                "latest_latency_step_index": int(step_index),
                "latest_latency_publish_index": int(publish_index),
                "latest_latency_capture_timestamp": round(float(capture_timestamp), 6),
                "latest_latency_publish_wall_time": round(float(publish_wall_time), 6),
            }
        latency = max(0.0, latency)
        self.count += 1
        delta = latency - self.mean
        self.mean += delta / self.count
        delta2 = latency - self.mean
        self.m2 += delta * delta2
        self.min_latency = latency if self.min_latency is None else min(self.min_latency, latency)
        self.max_latency = latency if self.max_latency is None else max(self.max_latency, latency)
        std = math.sqrt(self.m2 / self.count) if self.count > 1 else 0.0
        frame_saved_at = stream_step_float(stream_step.get("frame_saved_at"))
        inference_started_at = stream_step_float(stream_step.get("inference_started_at"))
        inference_finished_at = stream_step_float(stream_step.get("inference_finished_at"))
        step_written_at = stream_step_float(stream_step.get("step_written_at"))
        step_read_at = stream_step_float(stream_step.get("_stream_step_read_wall_time"))
        publish_started_at = publish_started_wall_time if publish_started_wall_time is not None else publish_wall_time
        breakdown = {
            "latency_capture_to_frame_save_seconds": positive_delta_seconds(frame_saved_at, capture_timestamp),
            "latency_frame_save_to_inference_start_seconds": positive_delta_seconds(inference_started_at, frame_saved_at),
            "latency_inference_seconds": positive_delta_seconds(inference_finished_at, inference_started_at),
            "latency_inference_to_step_write_seconds": positive_delta_seconds(step_written_at, inference_finished_at),
            "latency_step_write_to_sender_read_seconds": positive_delta_seconds(step_read_at, step_written_at),
            "latency_sender_read_to_publish_start_seconds": positive_delta_seconds(publish_started_at, step_read_at),
            "latency_ros_publish_call_seconds": (
                round(float(publish_call_seconds), 6)
                if isinstance(publish_call_seconds, (int, float)) and math.isfinite(float(publish_call_seconds))
                else None
            ),
        }
        self.latest = {
            "latency_status": "ok",
            "latency_mode": self.mode,
            "latency_sample_count": int(self.count),
            "capture_to_publish_latency_latest_seconds": round(latency, 3),
            "capture_to_publish_latency_avg_seconds": round(self.mean, 3),
            "capture_to_publish_latency_min_seconds": round(float(self.min_latency or 0.0), 3),
            "capture_to_publish_latency_max_seconds": round(float(self.max_latency or 0.0), 3),
            "capture_to_publish_latency_std_seconds": round(std, 3),
            "latest_latency_step_index": int(step_index),
            "latest_latency_publish_index": int(publish_index),
            "latest_latency_capture_timestamp": round(float(capture_timestamp), 6),
            "latest_latency_publish_wall_time": round(float(publish_wall_time), 6),
            "latest_latency_capture_timestamp_source": str(stream_step.get("capture_timestamp_source") or ""),
            "latest_latency_source_frame_path": str(stream_step.get("source_frame_path") or ""),
            "latest_latency_subscriber_count_at_send": int(subscriber_count),
        }
        self.latest.update(
            {
                key: (round(value, 3) if isinstance(value, (int, float)) else None)
                for key, value in breakdown.items()
            }
        )
        return dict(self.latest)

    def snapshot(self) -> dict:
        return dict(self.latest)


def ordered_wing_poses(wing_payload: dict) -> list[tuple[int, dict]]:
    poses: list[tuple[int, dict]] = []
    for key, value in wing_payload.items():
        match = re.fullmatch(r"pose_(\d+)", key)
        if match:
            poses.append((int(match.group(1)), value))
    poses.sort(key=lambda item: item[0])
    return poses


def publish_neck_twist(
    *,
    topic: str,
    neck_payload: dict,
    count: int,
    interval: float,
    step_interval: float,
    wait_for_subscriber_timeout: float = 0.0,
    require_subscriber: bool = False,
    print_payload: bool = False,
    post_publish_spin_seconds: float = 0.0,
    quiet: bool = False,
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
        wait_for_subscribers(
            node=node,
            publisher=publisher,
            topic=topic,
            timeout=wait_for_subscriber_timeout,
            require_subscriber=require_subscriber,
            quiet=quiet,
        )

        publish_window_start = time.monotonic()
        for publish_index in range(count):
            sequence_start = publish_window_start
            for step_index, (_, cmd) in enumerate(ordered_neck_cmds, start=1):
                if step_interval > 0.0:
                    sleep_until(sequence_start + (step_index - 1) * step_interval)
                msg = Twist()
                msg.angular.y = float(cmd["angular_y"])
                msg.angular.z = float(cmd["angular_z"])
                publisher.publish(msg)
                spin_for(node, post_publish_spin_seconds)
                subscriber_count = int(publisher.get_subscription_count())
                if print_payload and not quiet:
                    node.get_logger().info(
                        f"neck payload step {step_index}: angular_y={msg.angular.y}, angular_z={msg.angular.z}"
                    )
                log_publish_result(
                    node,
                    message=(
                        f"publish call completed locally for neck twist to {topic} "
                        f"({publish_index + 1}/{count}, step {step_index}/{len(ordered_neck_cmds)}) "
                        f"-> y={msg.angular.y}, z={msg.angular.z};"
                    ),
                    subscriber_count=subscriber_count,
                )
                rclpy.spin_once(node, timeout_sec=0.0)
            sequence_end = sequence_start
            if step_interval > 0.0 and ordered_neck_cmds:
                sequence_end = sequence_start + (len(ordered_neck_cmds) - 1) * step_interval
            publish_window_start = max(time.monotonic(), sequence_end)
            if publish_index < count - 1 and interval > 0.0:
                publish_window_start += interval

        node.destroy_node()
    finally:
        rclpy.shutdown()


def publish_wing_json(
    *,
    topic: str,
    json_text: str,
    pose_count: int,
    count: int,
    interval: float,
    wait_for_subscriber_timeout: float = 0.0,
    require_subscriber: bool = False,
    print_payload: bool = False,
    post_publish_spin_seconds: float = 0.0,
    quiet: bool = False,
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
        wait_for_subscribers(
            node=node,
            publisher=publisher,
            topic=topic,
            timeout=wait_for_subscriber_timeout,
            require_subscriber=require_subscriber,
            quiet=quiet,
        )

        publish_window_start = time.monotonic()
        for publish_index in range(count):
            if interval > 0.0:
                sleep_until(publish_window_start)
            msg = String()
            msg.data = json_text
            publisher.publish(msg)
            spin_for(node, post_publish_spin_seconds)
            subscriber_count = int(publisher.get_subscription_count())
            if print_payload and not quiet:
                node.get_logger().info(f"wing payload: {msg.data}")
            log_publish_result(
                node,
                message=(
                    f"publish call completed locally for wing json to {topic} "
                    f"({publish_index + 1}/{count}, poses={pose_count}, "
                    f"bytes={len(json_text.encode('utf-8'))});"
                ),
                subscriber_count=subscriber_count,
            )
            rclpy.spin_once(node, timeout_sec=0.0)
            publish_window_start = max(time.monotonic(), publish_window_start)
            if publish_index < count - 1 and interval > 0.0:
                publish_window_start += interval

        node.destroy_node()
    finally:
        rclpy.shutdown()


def publish_wing_json_stepwise(
    *,
    topic: str,
    wing_payload: dict,
    count: int,
    interval: float,
    step_interval: float,
    wait_for_subscriber_timeout: float = 0.0,
    require_subscriber: bool = False,
    print_payload: bool = False,
    post_publish_spin_seconds: float = 0.0,
    quiet: bool = False,
) -> None:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    if count < 1:
        raise ValueError("publish-count must be >= 1")

    ordered_poses = ordered_wing_poses(wing_payload)
    if not ordered_poses:
        raise ValueError("wing payload must contain at least one pose_n command.")

    rclpy.init(args=None)
    try:
        node = Node("wing_json_stepwise_publisher")
        publisher = node.create_publisher(String, topic, 10)
        wait_for_subscribers(
            node=node,
            publisher=publisher,
            topic=topic,
            timeout=wait_for_subscriber_timeout,
            require_subscriber=require_subscriber,
            quiet=quiet,
        )

        publish_window_start = time.monotonic()
        for publish_index in range(count):
            sequence_start = publish_window_start
            for step_index, (_, pose) in enumerate(ordered_poses, start=1):
                if step_interval > 0.0:
                    sleep_until(sequence_start + (step_index - 1) * step_interval)
                msg_payload = {
                    "name": wing_payload["name"],
                    "priority": int(wing_payload["priority"]),
                    "pose_1": pose,
                }
                msg = String()
                msg.data = json.dumps(msg_payload, ensure_ascii=False)
                publisher.publish(msg)
                spin_for(node, post_publish_spin_seconds)
                subscriber_count = int(publisher.get_subscription_count())
                if print_payload and not quiet:
                    node.get_logger().info(f"wing payload step {step_index}: {msg.data}")
                log_publish_result(
                    node,
                    message=(
                        f"publish call completed locally for wing json step to {topic} "
                        f"({publish_index + 1}/{count}, step {step_index}/{len(ordered_poses)}, "
                        f"bytes={len(msg.data.encode('utf-8'))});"
                    ),
                    subscriber_count=subscriber_count,
                )
                rclpy.spin_once(node, timeout_sec=0.0)
            sequence_end = sequence_start
            if step_interval > 0.0 and ordered_poses:
                sequence_end = sequence_start + (len(ordered_poses) - 1) * step_interval
            publish_window_start = max(time.monotonic(), sequence_end)
            if publish_index < count - 1 and interval > 0.0:
                publish_window_start += interval

        node.destroy_node()
    finally:
        rclpy.shutdown()


def publish_neck_stream(
    *,
    stream_dir: Path,
    topic: str,
    count: int,
    interval: float,
    step_interval: float,
    parent_launch_monotonic: float | None = None,
    script_started_at: float | None = None,
    playback_state_path: Path | None = None,
    wait_for_subscriber_timeout: float = 0.0,
    require_subscriber: bool = False,
    print_payload: bool = False,
    post_publish_spin_seconds: float = 0.0,
    quiet: bool = False,
) -> None:
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node

    if count < 1:
        raise ValueError("publish-count must be >= 1")

    def publish_step(node, publisher, cmd: dict, publish_index: int, step_index: int, total_steps: int) -> int:
        msg = Twist()
        msg.angular.y = float(cmd["angular_y"])
        msg.angular.z = float(cmd["angular_z"])
        publisher.publish(msg)
        spin_for(node, post_publish_spin_seconds)
        subscriber_count = int(publisher.get_subscription_count())
        if print_payload and not quiet:
            node.get_logger().info(
                f"neck stream payload step {step_index}: angular_y={msg.angular.y}, angular_z={msg.angular.z}"
            )
        log_publish_result(
            node,
            message=(
                f"publish call completed locally for neck twist to {topic} "
                f"({publish_index}/{count}, step {step_index}/{total_steps}) "
                f"-> y={msg.angular.y}, z={msg.angular.z};"
            ),
            subscriber_count=subscriber_count,
        )
        rclpy.spin_once(node, timeout_sec=0.0)
        return subscriber_count

    effective_script_started_at = time.monotonic() if script_started_at is None else script_started_at
    cached_steps: list[dict] = []
    publish_started_at = time.monotonic()
    first_publish_at: float | None = None
    last_publish_at: float | None = None
    published_steps = 0
    deadline_miss_count = 0
    deadline_miss_total_seconds = 0.0
    deadline_miss_max_seconds = 0.0
    publish_call_total_seconds = 0.0
    publish_call_max_seconds = 0.0
    zero_subscriber_publish_count = 0
    min_subscriber_count_at_send: int | None = None
    max_subscriber_count_at_send: int | None = None
    latency_tracker = StreamLatencyTracker(mode="neck")
    rclpy.init(args=None)
    try:
        node = Node("neck_twist_stream_publisher")
        publisher = node.create_publisher(Twist, topic, 10)
        wait_for_subscribers(
            node=node,
            publisher=publisher,
            topic=topic,
            timeout=wait_for_subscriber_timeout,
            require_subscriber=require_subscriber,
            quiet=quiet,
        )

        publish_window_start = time.monotonic()
        for stream_step in iter_stream_steps(
            stream_dir,
            playback_state_path=playback_state_path,
            playback_mode="neck",
        ):
            neck_cmd = stream_step.get("neck")
            if not isinstance(neck_cmd, dict):
                raise ValueError("Stream step must contain neck payload.")
            cached_steps.append(normalize_neck_cmd(neck_cmd))
            step_index = len(cached_steps)
            if step_interval > 0.0:
                deadline = publish_window_start + (step_index - 1) * step_interval
                sleep_until(deadline)
                lateness = max(0.0, time.monotonic() - deadline)
                if lateness >= DEADLINE_MISS_THRESHOLD_SECONDS:
                    deadline_miss_count += 1
                    deadline_miss_total_seconds += lateness
                    deadline_miss_max_seconds = max(deadline_miss_max_seconds, lateness)
            publish_call_started_wall_time = time.time()
            publish_call_started_at = time.monotonic()
            subscriber_count = publish_step(node, publisher, cached_steps[-1], 1, step_index, step_index)
            zero_subscriber_publish_count, min_subscriber_count_at_send, max_subscriber_count_at_send = (
                update_subscriber_metrics(
                    subscriber_count,
                    zero_count=zero_subscriber_publish_count,
                    min_count=min_subscriber_count_at_send,
                    max_count=max_subscriber_count_at_send,
                )
            )
            publish_call_elapsed = max(0.0, time.monotonic() - publish_call_started_at)
            publish_call_total_seconds += publish_call_elapsed
            publish_call_max_seconds = max(publish_call_max_seconds, publish_call_elapsed)
            publish_finished_at = time.monotonic()
            if first_publish_at is None:
                first_publish_at = publish_finished_at
            last_publish_at = publish_finished_at
            published_steps += 1
            latency_updates = latency_tracker.record(
                stream_step,
                publish_wall_time=time.time(),
                publish_started_wall_time=publish_call_started_wall_time,
                publish_call_seconds=publish_call_elapsed,
                step_index=step_index,
                publish_index=1,
                subscriber_count=subscriber_count,
            )
            if latency_updates:
                merge_playback_state(playback_state_path, latency_updates)

        total_steps = len(cached_steps)
        sequence_end = publish_window_start
        if step_interval > 0.0 and total_steps > 0:
            sequence_end = publish_window_start + (total_steps - 1) * step_interval

        for publish_index in range(2, count + 1):
            replay_start = max(time.monotonic(), sequence_end)
            if interval > 0.0:
                replay_start += interval
            for step_index, cmd in enumerate(cached_steps, start=1):
                if step_interval > 0.0:
                    deadline = replay_start + (step_index - 1) * step_interval
                    sleep_until(deadline)
                    lateness = max(0.0, time.monotonic() - deadline)
                    if lateness >= DEADLINE_MISS_THRESHOLD_SECONDS:
                        deadline_miss_count += 1
                        deadline_miss_total_seconds += lateness
                        deadline_miss_max_seconds = max(deadline_miss_max_seconds, lateness)
                publish_call_started_at = time.monotonic()
                subscriber_count = publish_step(node, publisher, cmd, publish_index, step_index, total_steps)
                zero_subscriber_publish_count, min_subscriber_count_at_send, max_subscriber_count_at_send = (
                    update_subscriber_metrics(
                        subscriber_count,
                        zero_count=zero_subscriber_publish_count,
                        min_count=min_subscriber_count_at_send,
                        max_count=max_subscriber_count_at_send,
                    )
                )
                publish_call_elapsed = max(0.0, time.monotonic() - publish_call_started_at)
                publish_call_total_seconds += publish_call_elapsed
                publish_call_max_seconds = max(publish_call_max_seconds, publish_call_elapsed)
                last_publish_at = time.monotonic()
                if first_publish_at is None:
                    first_publish_at = last_publish_at
                published_steps += 1
            if step_interval > 0.0 and total_steps > 0:
                sequence_end = replay_start + (total_steps - 1) * step_interval
            else:
                sequence_end = replay_start

        process_finished_at = time.monotonic()
        publish_metrics = append_subscriber_metrics(
            build_publish_metrics(
                target_step_interval=step_interval,
                parent_launch_monotonic=parent_launch_monotonic,
                script_started_at=effective_script_started_at,
                publish_started_at=publish_started_at,
                first_publish_at=first_publish_at,
                last_publish_at=last_publish_at,
                process_finished_at=process_finished_at,
                published_steps=published_steps,
                deadline_miss_count=deadline_miss_count,
                deadline_miss_total_seconds=deadline_miss_total_seconds,
                deadline_miss_max_seconds=deadline_miss_max_seconds,
                publish_call_total_seconds=publish_call_total_seconds,
                publish_call_max_seconds=publish_call_max_seconds,
            ),
            zero_count=zero_subscriber_publish_count,
            min_count=min_subscriber_count_at_send,
            max_count=max_subscriber_count_at_send,
        )
        publish_metrics.update(latency_tracker.snapshot())
        merge_playback_state(
            playback_state_path,
            publish_metrics,
        )
        node.destroy_node()
    finally:
        rclpy.shutdown()


def publish_wing_stream(
    *,
    stream_dir: Path,
    topic: str,
    count: int,
    interval: float,
    step_interval: float,
    parent_launch_monotonic: float | None = None,
    script_started_at: float | None = None,
    playback_state_path: Path | None = None,
    wait_for_subscriber_timeout: float = 0.0,
    require_subscriber: bool = False,
    print_payload: bool = False,
    post_publish_spin_seconds: float = 0.0,
    quiet: bool = False,
) -> None:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    if count < 1:
        raise ValueError("publish-count must be >= 1")

    stream_state = wait_for_stream_state(stream_dir)
    wing_name = str(stream_state.get("wing_name") or "actions_1")
    wing_priority = int(stream_state.get("wing_priority") or 99)

    def publish_step(node, publisher, pose: dict, publish_index: int, step_index: int, total_steps: int) -> int:
        msg_payload = {
            "name": wing_name,
            "priority": wing_priority,
            "pose_1": normalize_pose(pose),
        }
        msg = String()
        msg.data = json.dumps(msg_payload, ensure_ascii=False)
        publisher.publish(msg)
        spin_for(node, post_publish_spin_seconds)
        subscriber_count = int(publisher.get_subscription_count())
        if print_payload and not quiet:
            node.get_logger().info(f"wing stream payload step {step_index}: {msg.data}")
        log_publish_result(
            node,
            message=(
                f"publish call completed locally for wing json step to {topic} "
                f"({publish_index}/{count}, step {step_index}/{total_steps}, "
                f"bytes={len(msg.data.encode('utf-8'))});"
            ),
            subscriber_count=subscriber_count,
        )
        rclpy.spin_once(node, timeout_sec=0.0)
        return subscriber_count

    effective_script_started_at = time.monotonic() if script_started_at is None else script_started_at
    cached_steps: list[dict] = []
    publish_started_at = time.monotonic()
    first_publish_at: float | None = None
    last_publish_at: float | None = None
    published_steps = 0
    deadline_miss_count = 0
    deadline_miss_total_seconds = 0.0
    deadline_miss_max_seconds = 0.0
    publish_call_total_seconds = 0.0
    publish_call_max_seconds = 0.0
    zero_subscriber_publish_count = 0
    min_subscriber_count_at_send: int | None = None
    max_subscriber_count_at_send: int | None = None
    latency_tracker = StreamLatencyTracker(mode="wing")
    rclpy.init(args=None)
    try:
        node = Node("wing_json_stream_publisher")
        publisher = node.create_publisher(String, topic, 10)
        wait_for_subscribers(
            node=node,
            publisher=publisher,
            topic=topic,
            timeout=wait_for_subscriber_timeout,
            require_subscriber=require_subscriber,
            quiet=quiet,
        )

        publish_window_start = time.monotonic()
        for stream_step in iter_stream_steps(
            stream_dir,
            playback_state_path=playback_state_path,
            playback_mode="wing",
        ):
            pose = stream_step.get("pose")
            if not isinstance(pose, dict):
                raise ValueError("Stream step must contain wing pose payload.")
            cached_steps.append(normalize_pose(pose))
            step_index = len(cached_steps)
            if step_interval > 0.0:
                deadline = publish_window_start + (step_index - 1) * step_interval
                sleep_until(deadline)
                lateness = max(0.0, time.monotonic() - deadline)
                if lateness >= DEADLINE_MISS_THRESHOLD_SECONDS:
                    deadline_miss_count += 1
                    deadline_miss_total_seconds += lateness
                    deadline_miss_max_seconds = max(deadline_miss_max_seconds, lateness)
            publish_call_started_wall_time = time.time()
            publish_call_started_at = time.monotonic()
            subscriber_count = publish_step(node, publisher, cached_steps[-1], 1, step_index, step_index)
            zero_subscriber_publish_count, min_subscriber_count_at_send, max_subscriber_count_at_send = (
                update_subscriber_metrics(
                    subscriber_count,
                    zero_count=zero_subscriber_publish_count,
                    min_count=min_subscriber_count_at_send,
                    max_count=max_subscriber_count_at_send,
                )
            )
            publish_call_elapsed = max(0.0, time.monotonic() - publish_call_started_at)
            publish_call_total_seconds += publish_call_elapsed
            publish_call_max_seconds = max(publish_call_max_seconds, publish_call_elapsed)
            publish_finished_at = time.monotonic()
            if first_publish_at is None:
                first_publish_at = publish_finished_at
            last_publish_at = publish_finished_at
            published_steps += 1
            latency_updates = latency_tracker.record(
                stream_step,
                publish_wall_time=time.time(),
                publish_started_wall_time=publish_call_started_wall_time,
                publish_call_seconds=publish_call_elapsed,
                step_index=step_index,
                publish_index=1,
                subscriber_count=subscriber_count,
            )
            if latency_updates:
                merge_playback_state(playback_state_path, latency_updates)

        total_steps = len(cached_steps)
        sequence_end = publish_window_start
        if step_interval > 0.0 and total_steps > 0:
            sequence_end = publish_window_start + (total_steps - 1) * step_interval

        for publish_index in range(2, count + 1):
            replay_start = max(time.monotonic(), sequence_end)
            if interval > 0.0:
                replay_start += interval
            for step_index, pose in enumerate(cached_steps, start=1):
                if step_interval > 0.0:
                    deadline = replay_start + (step_index - 1) * step_interval
                    sleep_until(deadline)
                    lateness = max(0.0, time.monotonic() - deadline)
                    if lateness >= DEADLINE_MISS_THRESHOLD_SECONDS:
                        deadline_miss_count += 1
                        deadline_miss_total_seconds += lateness
                        deadline_miss_max_seconds = max(deadline_miss_max_seconds, lateness)
                publish_call_started_at = time.monotonic()
                subscriber_count = publish_step(node, publisher, pose, publish_index, step_index, total_steps)
                zero_subscriber_publish_count, min_subscriber_count_at_send, max_subscriber_count_at_send = (
                    update_subscriber_metrics(
                        subscriber_count,
                        zero_count=zero_subscriber_publish_count,
                        min_count=min_subscriber_count_at_send,
                        max_count=max_subscriber_count_at_send,
                    )
                )
                publish_call_elapsed = max(0.0, time.monotonic() - publish_call_started_at)
                publish_call_total_seconds += publish_call_elapsed
                publish_call_max_seconds = max(publish_call_max_seconds, publish_call_elapsed)
                last_publish_at = time.monotonic()
                if first_publish_at is None:
                    first_publish_at = last_publish_at
                published_steps += 1
            if step_interval > 0.0 and total_steps > 0:
                sequence_end = replay_start + (total_steps - 1) * step_interval
            else:
                sequence_end = replay_start

        process_finished_at = time.monotonic()
        publish_metrics = append_subscriber_metrics(
            build_publish_metrics(
                target_step_interval=step_interval,
                parent_launch_monotonic=parent_launch_monotonic,
                script_started_at=effective_script_started_at,
                publish_started_at=publish_started_at,
                first_publish_at=first_publish_at,
                last_publish_at=last_publish_at,
                process_finished_at=process_finished_at,
                published_steps=published_steps,
                deadline_miss_count=deadline_miss_count,
                deadline_miss_total_seconds=deadline_miss_total_seconds,
                deadline_miss_max_seconds=deadline_miss_max_seconds,
                publish_call_total_seconds=publish_call_total_seconds,
                publish_call_max_seconds=publish_call_max_seconds,
            ),
            zero_count=zero_subscriber_publish_count,
            min_count=min_subscriber_count_at_send,
            max_count=max_subscriber_count_at_send,
        )
        publish_metrics.update(latency_tracker.snapshot())
        merge_playback_state(
            playback_state_path,
            publish_metrics,
        )
        node.destroy_node()
    finally:
        rclpy.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish neck_action or wing_action from a generated robot_commands.json to ROS2."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--json-file",
        type=Path,
        help="Path to *_robot_commands.json or a raw neck_action/wing_action JSON file.",
    )
    source_group.add_argument(
        "--stream-dir",
        type=Path,
        help="Directory containing robot_steps.jsonl and stream_state.json for incremental publishing.",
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
        "--fps",
        type=float,
        help="Used in stepwise mode unless --step-interval is provided. Sends one command every 1/fps seconds.",
    )
    parser.add_argument(
        "--step-interval",
        type=float,
        help="Only used in stepwise mode. Interval in seconds between consecutive steps.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier. 0.5 means half speed and doubles total playback time; 2.0 means double speed.",
    )
    parser.add_argument(
        "--stepwise",
        action="store_true",
        help="Publish multi-step payloads one step at a time. For wing mode this sends one pose per message; for neck mode it keeps existing stepwise behavior.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the normalized payload without publishing to ROS2.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress ROS publish progress logs and dry-run payload output.",
    )
    parser.add_argument(
        "--wait-for-subscriber-timeout",
        type=float,
        default=0.0,
        help=(
            "Seconds to wait for at least one subscriber on the publish topic before sending. "
            "Default 0 only checks once."
        ),
    )
    parser.add_argument(
        "--require-subscriber",
        action="store_true",
        help="Fail without publishing if no subscriber is visible before the timeout.",
    )
    parser.add_argument(
        "--print-payload",
        action="store_true",
        help="Print the exact ROS payload before each publish result log.",
    )
    parser.add_argument(
        "--post-publish-spin-seconds",
        type=float,
        default=0.0,
        help="Seconds to spin after each publish before re-checking subscriber count.",
    )
    parser.add_argument(
        "--parent-launch-monotonic",
        type=float,
        help="Internal debug field: monotonic timestamp recorded by the parent process right before launching this sender.",
    )
    parser.add_argument(
        "--stream-state-timeout",
        type=float,
        default=5.0,
        help="How long to wait for stream_state.json before failing. Use 0 to wait indefinitely.",
    )
    parser.add_argument(
        "--playback-gate-file",
        type=Path,
        help="Optional gate file. When provided, the sender waits for this file before publishing any step.",
    )
    return parser.parse_args()


def main() -> int:
    script_started_at = time.monotonic()
    args = parse_args()
    if args.speed <= 0.0:
        raise SystemExit("--speed must be > 0.")
    if args.wait_for_subscriber_timeout < 0.0:
        raise SystemExit("--wait-for-subscriber-timeout must be >= 0.")
    if args.post_publish_spin_seconds < 0.0:
        raise SystemExit("--post-publish-spin-seconds must be >= 0.")

    if args.stream_dir is not None:
        stream_state = wait_for_stream_state(args.stream_dir, timeout=float(args.stream_state_timeout))
        resolved_mode = args.mode or infer_mode_from_topic(args.topic)
        if args.playback_gate_file is not None:
            wait_for_gate_file(args.playback_gate_file)
        if args.dry_run:
            if not args.quiet:
                print(f"# resolved_mode={resolved_mode}")
                step_interval = resolve_step_interval(
                    parsed=stream_state,
                    requested_fps=args.fps,
                    requested_step_interval=args.step_interval,
                )
                effective_step_interval = scale_interval_for_speed(step_interval, args.speed)
                print(f"# speed={args.speed:.6f}")
                print(f"# step_interval={effective_step_interval:.6f}")
                print(json.dumps(stream_state, ensure_ascii=False, indent=2))
            return 0

        step_interval = scale_interval_for_speed(
            resolve_step_interval(
                parsed=stream_state,
                requested_fps=args.fps,
                requested_step_interval=args.step_interval,
            ),
            args.speed,
        )
        publish_interval = scale_interval_for_speed(args.publish_interval, args.speed)
        if resolved_mode == "neck":
            publish_neck_stream(
                stream_dir=args.stream_dir,
                topic=args.topic,
                count=args.publish_count,
                interval=publish_interval,
                step_interval=step_interval,
                parent_launch_monotonic=args.parent_launch_monotonic,
                script_started_at=script_started_at,
                playback_state_path=args.stream_dir / "neck_playback_state.json",
                wait_for_subscriber_timeout=args.wait_for_subscriber_timeout,
                require_subscriber=args.require_subscriber,
                print_payload=args.print_payload,
                post_publish_spin_seconds=args.post_publish_spin_seconds,
                quiet=args.quiet,
            )
        else:
            publish_wing_stream(
                stream_dir=args.stream_dir,
                topic=args.topic,
                count=args.publish_count,
                interval=publish_interval,
                step_interval=step_interval,
                parent_launch_monotonic=args.parent_launch_monotonic,
                script_started_at=script_started_at,
                playback_state_path=args.stream_dir / "wing_playback_state.json",
                wait_for_subscriber_timeout=args.wait_for_subscriber_timeout,
                require_subscriber=args.require_subscriber,
                print_payload=args.print_payload,
                post_publish_spin_seconds=args.post_publish_spin_seconds,
                quiet=args.quiet,
            )
        return 0

    parsed = load_json(args.json_file)
    resolved_mode, normalized = extract_payload_from_parsed(parsed, topic=args.topic, mode=args.mode)
    json_text = json.dumps(normalized, ensure_ascii=False)

    if args.dry_run:
        if not args.quiet:
            print(f"# resolved_mode={resolved_mode}")
            print(f"# speed={args.speed:.6f}")
            if resolved_mode == "neck" or args.stepwise:
                step_interval = resolve_step_interval(
                    parsed=parsed,
                    requested_fps=args.fps,
                    requested_step_interval=args.step_interval,
                )
                effective_step_interval = scale_interval_for_speed(step_interval, args.speed)
                print(f"# step_interval={effective_step_interval:.6f}")
            print(json.dumps(normalized, ensure_ascii=False, indent=2))
        return 0

    publish_interval = scale_interval_for_speed(args.publish_interval, args.speed)

    if resolved_mode == "neck":
        step_interval = scale_interval_for_speed(
            resolve_neck_step_interval(
                parsed=parsed,
                requested_fps=args.fps,
                requested_step_interval=args.step_interval,
            ),
            args.speed,
        )
        publish_neck_twist(
            topic=args.topic,
            neck_payload=normalized,
            count=args.publish_count,
            interval=publish_interval,
            step_interval=step_interval,
            wait_for_subscriber_timeout=args.wait_for_subscriber_timeout,
            require_subscriber=args.require_subscriber,
            print_payload=args.print_payload,
            post_publish_spin_seconds=args.post_publish_spin_seconds,
            quiet=args.quiet,
        )
    else:
        if args.stepwise:
            step_interval = scale_interval_for_speed(
                resolve_step_interval(
                    parsed=parsed,
                    requested_fps=args.fps,
                    requested_step_interval=args.step_interval,
                ),
                args.speed,
            )
            publish_wing_json_stepwise(
                topic=args.topic,
                wing_payload=normalized,
                count=args.publish_count,
                interval=publish_interval,
                step_interval=step_interval,
                wait_for_subscriber_timeout=args.wait_for_subscriber_timeout,
                require_subscriber=args.require_subscriber,
                print_payload=args.print_payload,
                post_publish_spin_seconds=args.post_publish_spin_seconds,
                quiet=args.quiet,
            )
        else:
            pose_count = sum(1 for key in normalized if re.fullmatch(r"pose_(\d+)", key))
            publish_wing_json(
                topic=args.topic,
                json_text=json_text,
                pose_count=pose_count,
                count=args.publish_count,
                interval=publish_interval,
                wait_for_subscriber_timeout=args.wait_for_subscriber_timeout,
                require_subscriber=args.require_subscriber,
                print_payload=args.print_payload,
                post_publish_spin_seconds=args.post_publish_spin_seconds,
                quiet=args.quiet,
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError, TimeoutError) as exc:
        raise SystemExit(str(exc)) from None
