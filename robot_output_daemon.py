#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import threading
import time
from typing import Callable

from send import (
    DEADLINE_MISS_THRESHOLD_SECONDS,
    StreamLatencyTracker,
    build_publish_metrics,
    load_stream_state,
    merge_playback_state,
    normalize_neck_cmd,
    normalize_pose,
    resolve_step_interval,
    scale_interval_for_speed,
    sleep_until,
    write_json_atomic,
)


ROOT = Path(__file__).resolve().parent
ROBOT_OUTPUT_DAEMON_ROOT = ROOT / ".robot_output_daemon"
ROBOT_OUTPUT_DAEMON_REQUESTS_DIR = ROBOT_OUTPUT_DAEMON_ROOT / "requests"
ROBOT_OUTPUT_DAEMON_READY_FILE = ROBOT_OUTPUT_DAEMON_ROOT / "ready.json"
ROBOT_OUTPUT_DAEMON_STATE_FILE = ROBOT_OUTPUT_DAEMON_ROOT / "state.json"
ROBOT_OUTPUT_DAEMON_PID_FILE = ROBOT_OUTPUT_DAEMON_ROOT / "daemon.pid"
ROBOT_OUTPUT_DAEMON_VERSION = 5


class PlaybackCancelled(RuntimeError):
    pass


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def wait_for_gate_file_cancelable(
    path: Path | None,
    *,
    should_cancel: Callable[[], bool],
    timeout: float = 0.0,
) -> None:
    if path is None:
        return
    deadline = None if timeout <= 0.0 else time.monotonic() + timeout
    while True:
        if path.exists():
            return
        if should_cancel():
            raise PlaybackCancelled("playback cancelled before gate released")
        if deadline is not None and time.monotonic() >= deadline:
            raise FileNotFoundError(f"Timed out waiting for playback gate file: {path}")
        time.sleep(0.05)


def wait_for_stream_state_cancelable(
    stream_dir: Path,
    *,
    should_cancel: Callable[[], bool],
    timeout: float = 0.0,
) -> dict:
    state_path = stream_dir / "stream_state.json"
    deadline = None if timeout <= 0.0 else time.monotonic() + timeout
    while True:
        state = load_stream_state(state_path)
        if isinstance(state, dict) and state:
            return state
        if should_cancel():
            raise PlaybackCancelled("playback cancelled while waiting for stream state")
        if deadline is not None and time.monotonic() >= deadline:
            raise FileNotFoundError(f"Timed out waiting for stream state under {stream_dir}")
        time.sleep(0.05)


def iter_stream_steps_cancelable(
    stream_dir: Path,
    *,
    playback_state_path: Path | None = None,
    playback_mode: str | None = None,
    min_stall_seconds: float = 0.5,
    should_cancel: Callable[[], bool],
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
        merge_playback_state(
            playback_state_path,
            {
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
            },
        )

    persist_playback_state(stalled=False)
    try:
        while True:
            if should_cancel():
                playback_status = "cancelled"
                persist_playback_state(stalled=False, current_wait_seconds=0.0)
                raise PlaybackCancelled("playback cancelled while streaming steps")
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
        persist_playback_state(stalled=False, current_wait_seconds=0.0)
        if handle is not None:
            handle.close()


class OutputPublisherStore:
    def __init__(self, node):
        self.node = node
        self._publishers: dict[tuple[str, str], object] = {}
        self._locks: dict[tuple[str, str], threading.Lock] = {}
        self._create_lock = threading.Lock()

    def _get_or_create(self, mode: str, topic: str):
        key = (mode, topic)
        with self._create_lock:
            publisher = self._publishers.get(key)
            if publisher is None:
                if mode == "neck":
                    from geometry_msgs.msg import Twist
                    publisher = self.node.create_publisher(Twist, topic, 10)
                elif mode == "wing":
                    from std_msgs.msg import String
                    publisher = self.node.create_publisher(String, topic, 10)
                else:
                    raise ValueError(f"Unsupported mode: {mode}")
                self._publishers[key] = publisher
                self._locks[key] = threading.Lock()
        return publisher, self._locks[key]

    def get_neck(self, topic: str):
        return self._get_or_create("neck", topic)

    def get_wing(self, topic: str):
        return self._get_or_create("wing", topic)


def record_subscriber_count(
    *,
    subscriber_count: int,
    zero_count: int,
    min_count: int | None,
    max_count: int | None,
) -> tuple[int, int | None, int | None]:
    if subscriber_count < 1:
        zero_count += 1
    min_count = subscriber_count if min_count is None else min(min_count, subscriber_count)
    max_count = subscriber_count if max_count is None else max(max_count, subscriber_count)
    return zero_count, min_count, max_count


def log_daemon_publish_result(
    *,
    quiet: bool,
    mode: str,
    topic: str,
    publish_index: int,
    publish_count: int,
    step_index: int,
    total_steps: int,
    subscriber_count: int,
    payload_summary: str,
) -> None:
    level = "SEND WARN" if subscriber_count < 1 else "SEND OK"
    suffix = (
        "no receiving endpoint was observed on this ROS graph"
        if subscriber_count < 1
        else f"{subscriber_count} subscriber(s) visible"
    )
    print(
        f"[{level}] robot_output_daemon {mode}: publish call completed locally to {topic} "
        f"({publish_index}/{publish_count}, step {step_index}/{total_steps}) "
        f"subscribers_at_send={subscriber_count}; {suffix}; {payload_summary}",
        flush=True,
    )


def publish_neck_stream_daemon(
    *,
    stream_dir: Path,
    topic: str,
    publisher,
    publish_lock: threading.Lock,
    count: int,
    interval: float,
    step_interval: float,
    request_created_monotonic: float,
    request_started_at: float,
    playback_state_path: Path,
    quiet: bool,
    should_cancel: Callable[[], bool],
) -> None:
    from geometry_msgs.msg import Twist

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

    publish_window_start = time.monotonic()
    for stream_step in iter_stream_steps_cancelable(
        stream_dir,
        playback_state_path=playback_state_path,
        playback_mode="neck",
        should_cancel=should_cancel,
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
        msg = Twist()
        msg.angular.y = float(cached_steps[-1]["angular_y"])
        msg.angular.z = float(cached_steps[-1]["angular_z"])
        publish_call_started_wall_time = time.time()
        publish_call_started_at = time.monotonic()
        with publish_lock:
            publisher.publish(msg)
        subscriber_count = int(publisher.get_subscription_count())
        zero_subscriber_publish_count, min_subscriber_count_at_send, max_subscriber_count_at_send = record_subscriber_count(
            subscriber_count=subscriber_count,
            zero_count=zero_subscriber_publish_count,
            min_count=min_subscriber_count_at_send,
            max_count=max_subscriber_count_at_send,
        )
        log_daemon_publish_result(
            quiet=quiet,
            mode="neck",
            topic=topic,
            publish_index=1,
            publish_count=count,
            step_index=step_index,
            total_steps=step_index,
            subscriber_count=subscriber_count,
            payload_summary=f"y={msg.angular.y}, z={msg.angular.z}",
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
            if should_cancel():
                raise PlaybackCancelled("neck playback cancelled during replay")
            if step_interval > 0.0:
                deadline = replay_start + (step_index - 1) * step_interval
                sleep_until(deadline)
                lateness = max(0.0, time.monotonic() - deadline)
                if lateness >= DEADLINE_MISS_THRESHOLD_SECONDS:
                    deadline_miss_count += 1
                    deadline_miss_total_seconds += lateness
                    deadline_miss_max_seconds = max(deadline_miss_max_seconds, lateness)
            msg = Twist()
            msg.angular.y = float(cmd["angular_y"])
            msg.angular.z = float(cmd["angular_z"])
            publish_call_started_at = time.monotonic()
            with publish_lock:
                publisher.publish(msg)
            subscriber_count = int(publisher.get_subscription_count())
            zero_subscriber_publish_count, min_subscriber_count_at_send, max_subscriber_count_at_send = record_subscriber_count(
                subscriber_count=subscriber_count,
                zero_count=zero_subscriber_publish_count,
                min_count=min_subscriber_count_at_send,
                max_count=max_subscriber_count_at_send,
            )
            log_daemon_publish_result(
                quiet=quiet,
                mode="neck",
                topic=topic,
                publish_index=publish_index,
                publish_count=count,
                step_index=step_index,
                total_steps=total_steps,
                subscriber_count=subscriber_count,
                payload_summary=f"y={msg.angular.y}, z={msg.angular.z}",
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
    publish_metrics = build_publish_metrics(
        target_step_interval=step_interval,
        parent_launch_monotonic=request_created_monotonic,
        script_started_at=request_started_at,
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
    )
    publish_metrics.update(
        {
            "zero_subscriber_publish_count": int(zero_subscriber_publish_count),
            "min_subscriber_count_at_send": int(min_subscriber_count_at_send or 0),
            "max_subscriber_count_at_send": int(max_subscriber_count_at_send or 0),
        }
    )
    publish_metrics.update(latency_tracker.snapshot())
    merge_playback_state(
        playback_state_path,
        publish_metrics,
    )


def publish_wing_stream_daemon(
    *,
    stream_dir: Path,
    topic: str,
    publisher,
    publish_lock: threading.Lock,
    count: int,
    interval: float,
    step_interval: float,
    request_created_monotonic: float,
    request_started_at: float,
    playback_state_path: Path,
    quiet: bool,
    should_cancel: Callable[[], bool],
) -> None:
    from std_msgs.msg import String

    stream_state = wait_for_stream_state_cancelable(stream_dir, should_cancel=should_cancel)
    wing_name = str(stream_state.get("wing_name") or "actions_1")
    wing_priority = int(stream_state.get("wing_priority") or 99)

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

    publish_window_start = time.monotonic()
    for stream_step in iter_stream_steps_cancelable(
        stream_dir,
        playback_state_path=playback_state_path,
        playback_mode="wing",
        should_cancel=should_cancel,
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
        msg = String()
        msg.data = json.dumps(
            {
                "name": wing_name,
                "priority": wing_priority,
                "pose_1": cached_steps[-1],
            },
            ensure_ascii=False,
        )
        publish_call_started_wall_time = time.time()
        publish_call_started_at = time.monotonic()
        with publish_lock:
            publisher.publish(msg)
        subscriber_count = int(publisher.get_subscription_count())
        zero_subscriber_publish_count, min_subscriber_count_at_send, max_subscriber_count_at_send = record_subscriber_count(
            subscriber_count=subscriber_count,
            zero_count=zero_subscriber_publish_count,
            min_count=min_subscriber_count_at_send,
            max_count=max_subscriber_count_at_send,
        )
        log_daemon_publish_result(
            quiet=quiet,
            mode="wing",
            topic=topic,
            publish_index=1,
            publish_count=count,
            step_index=step_index,
            total_steps=step_index,
            subscriber_count=subscriber_count,
            payload_summary=f"bytes={len(msg.data.encode('utf-8'))}",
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
            if should_cancel():
                raise PlaybackCancelled("wing playback cancelled during replay")
            if step_interval > 0.0:
                deadline = replay_start + (step_index - 1) * step_interval
                sleep_until(deadline)
                lateness = max(0.0, time.monotonic() - deadline)
                if lateness >= DEADLINE_MISS_THRESHOLD_SECONDS:
                    deadline_miss_count += 1
                    deadline_miss_total_seconds += lateness
                    deadline_miss_max_seconds = max(deadline_miss_max_seconds, lateness)
            msg = String()
            msg.data = json.dumps(
                {
                    "name": wing_name,
                    "priority": wing_priority,
                    "pose_1": pose,
                },
                ensure_ascii=False,
            )
            publish_call_started_at = time.monotonic()
            with publish_lock:
                publisher.publish(msg)
            subscriber_count = int(publisher.get_subscription_count())
            zero_subscriber_publish_count, min_subscriber_count_at_send, max_subscriber_count_at_send = record_subscriber_count(
                subscriber_count=subscriber_count,
                zero_count=zero_subscriber_publish_count,
                min_count=min_subscriber_count_at_send,
                max_count=max_subscriber_count_at_send,
            )
            log_daemon_publish_result(
                quiet=quiet,
                mode="wing",
                topic=topic,
                publish_index=publish_index,
                publish_count=count,
                step_index=step_index,
                total_steps=total_steps,
                subscriber_count=subscriber_count,
                payload_summary=f"bytes={len(msg.data.encode('utf-8'))}",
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
    publish_metrics = build_publish_metrics(
        target_step_interval=step_interval,
        parent_launch_monotonic=request_created_monotonic,
        script_started_at=request_started_at,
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
    )
    publish_metrics.update(
        {
            "zero_subscriber_publish_count": int(zero_subscriber_publish_count),
            "min_subscriber_count_at_send": int(min_subscriber_count_at_send or 0),
            "max_subscriber_count_at_send": int(max_subscriber_count_at_send or 0),
        }
    )
    publish_metrics.update(latency_tracker.snapshot())
    merge_playback_state(
        playback_state_path,
        publish_metrics,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent ROS output daemon for video2act stream playback.")
    parser.add_argument("--requests-dir", type=Path, default=ROBOT_OUTPUT_DAEMON_REQUESTS_DIR)
    parser.add_argument("--ready-file", type=Path, default=ROBOT_OUTPUT_DAEMON_READY_FILE)
    parser.add_argument("--state-file", type=Path, default=ROBOT_OUTPUT_DAEMON_STATE_FILE)
    parser.add_argument("--pid-file", type=Path, default=ROBOT_OUTPUT_DAEMON_PID_FILE)
    parser.add_argument("--poll-seconds", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.poll_seconds <= 0.0:
        raise SystemExit("--poll-seconds must be > 0.")

    os.environ["VIDEO2ACT_ROBOT_OUTPUT_DAEMON_PROCESS"] = "1"
    args.requests_dir.mkdir(parents=True, exist_ok=True)
    args.ready_file.parent.mkdir(parents=True, exist_ok=True)
    args.state_file.parent.mkdir(parents=True, exist_ok=True)
    args.pid_file.parent.mkdir(parents=True, exist_ok=True)
    args.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    import rclpy
    from rclpy.node import Node

    def persist_state(*, status: str, extra: dict | None = None) -> None:
        payload = {
            "status": status,
            "pid": os.getpid(),
            "daemon_version": ROBOT_OUTPUT_DAEMON_VERSION,
            "updated_at": time.time(),
        }
        if extra:
            payload.update(extra)
        write_json_atomic(args.state_file, payload)

    rclpy.init(args=None)
    node = Node("robot_output_daemon")
    publisher_store = OutputPublisherStore(node)

    write_json_atomic(
        args.ready_file,
        {
            "pid": os.getpid(),
            "daemon_version": ROBOT_OUTPUT_DAEMON_VERSION,
            "ready_at": time.time(),
        },
    )
    print(f"robot_output_daemon ready pid={os.getpid()} version={ROBOT_OUTPUT_DAEMON_VERSION}", flush=True)
    persist_state(status="idle")

    try:
        while True:
            request_paths = sorted(args.requests_dir.glob("*.json"))
            if not request_paths:
                time.sleep(args.poll_seconds)
                continue

            request_path = request_paths[0]
            processing_path = request_path.with_suffix(".processing")
            try:
                request_path.replace(processing_path)
            except OSError:
                time.sleep(args.poll_seconds)
                continue

            request = load_json(processing_path)
            request_id = str((request or {}).get("request_id") or processing_path.stem)
            status_file = None
            if isinstance(request, dict) and request.get("status_file"):
                status_file = Path(str(request["status_file"]))

            def persist_request_status(*, status: str, error: str | None = None, extra: dict | None = None) -> None:
                payload = {
                    "request_id": request_id,
                    "status": status,
                    "updated_at": time.time(),
                }
                if extra:
                    payload.update(extra)
                if error:
                    payload["error"] = error
                if status_file is not None:
                    write_json_atomic(status_file, payload)

            if not isinstance(request, dict):
                persist_request_status(status="failed", error="invalid request payload")
                processing_path.unlink(missing_ok=True)
                persist_state(status="idle", extra={"last_request_id": request_id, "last_error": "invalid request payload"})
                continue

            stream_dir = Path(str(request.get("stream_dir") or "")).resolve()
            gate_file = Path(str(request["playback_gate_file"])).resolve() if request.get("playback_gate_file") else None
            cancel_file = Path(str(request["cancel_file"])).resolve() if request.get("cancel_file") else None
            request_created_monotonic = float(request.get("parent_launch_monotonic") or time.monotonic())
            quiet = bool(request.get("quiet", True))
            wing_cfg = request.get("wing") if isinstance(request.get("wing"), dict) else None
            neck_cfg = request.get("neck") if isinstance(request.get("neck"), dict) else None

            if cancel_file is not None and cancel_file.exists():
                cancel_file.unlink(missing_ok=True)
            persist_request_status(
                status="queued",
                extra={
                    "stream_dir": str(stream_dir),
                    "modes": {
                        "wing": ("queued" if wing_cfg and int(wing_cfg.get("publish_count", 0)) > 0 else "disabled"),
                        "neck": ("queued" if neck_cfg and int(neck_cfg.get("publish_count", 0)) > 0 else "disabled"),
                    },
                },
            )
            persist_state(status="busy", extra={"current_request_id": request_id})

            mode_status_lock = threading.Lock()
            mode_status = {
                "wing": ("queued" if wing_cfg and int(wing_cfg.get("publish_count", 0)) > 0 else "disabled"),
                "neck": ("queued" if neck_cfg and int(neck_cfg.get("publish_count", 0)) > 0 else "disabled"),
            }
            stop_event = threading.Event()
            thread_errors: list[tuple[str, Exception]] = []

            def should_cancel() -> bool:
                return stop_event.is_set() or (cancel_file is not None and cancel_file.exists())

            def update_mode_status(mode: str, status: str, *, error: str | None = None) -> None:
                with mode_status_lock:
                    mode_status[mode] = status
                    overall = "running"
                    if all(value in {"finished", "disabled"} for value in mode_status.values()):
                        overall = "finished"
                    if any(value == "failed" for value in mode_status.values()):
                        overall = "failed"
                    if any(value == "cancelled" for value in mode_status.values()):
                        overall = "cancelled"
                    persist_request_status(
                        status=overall,
                        error=error,
                        extra={
                            "stream_dir": str(stream_dir),
                            "modes": dict(mode_status),
                        },
                    )

            request_started_at = time.monotonic()
            try:
                wait_for_gate_file_cancelable(gate_file, should_cancel=should_cancel)
                stream_state = wait_for_stream_state_cancelable(stream_dir, should_cancel=should_cancel)
                threads: list[threading.Thread] = []

                if wing_cfg and int(wing_cfg.get("publish_count", 0)) > 0:
                    publisher, publish_lock = publisher_store.get_wing(str(wing_cfg["topic"]))
                    wing_step_interval = scale_interval_for_speed(
                        resolve_step_interval(
                            parsed=stream_state,
                            requested_fps=(float(wing_cfg["fps"]) if wing_cfg.get("fps") is not None else None),
                            requested_step_interval=(float(wing_cfg["step_interval"]) if wing_cfg.get("step_interval") is not None else None),
                        ),
                        float(wing_cfg.get("speed") or 1.0),
                    )
                    wing_publish_interval = scale_interval_for_speed(
                        float(wing_cfg.get("publish_interval") or 0.0),
                        float(wing_cfg.get("speed") or 1.0),
                    )

                    wing_publisher = publisher
                    wing_publish_lock = publish_lock
                    wing_topic = str(wing_cfg["topic"])
                    wing_publish_count = int(wing_cfg["publish_count"])
                    wing_playback_state_path = stream_dir / "wing_playback_state.json"

                    def run_wing(
                        *,
                        topic: str = wing_topic,
                        publisher=wing_publisher,
                        publish_lock: threading.Lock = wing_publish_lock,
                        publish_count: int = wing_publish_count,
                        playback_state_path: Path = wing_playback_state_path,
                    ) -> None:
                        try:
                            update_mode_status("wing", "running")
                            publish_wing_stream_daemon(
                                stream_dir=stream_dir,
                                topic=topic,
                                publisher=publisher,
                                publish_lock=publish_lock,
                                count=publish_count,
                                interval=wing_publish_interval,
                                step_interval=wing_step_interval,
                                request_created_monotonic=request_created_monotonic,
                                request_started_at=request_started_at,
                                playback_state_path=playback_state_path,
                                quiet=quiet,
                                should_cancel=should_cancel,
                            )
                            update_mode_status("wing", "finished")
                        except PlaybackCancelled:
                            update_mode_status("wing", "cancelled")
                        except Exception as exc:  # noqa: BLE001
                            stop_event.set()
                            thread_errors.append(("wing", exc))
                            update_mode_status("wing", "failed", error=str(exc))

                    threads.append(threading.Thread(target=run_wing, name=f"output-wing-{request_id}", daemon=True))

                if neck_cfg and int(neck_cfg.get("publish_count", 0)) > 0:
                    publisher, publish_lock = publisher_store.get_neck(str(neck_cfg["topic"]))
                    neck_step_interval = scale_interval_for_speed(
                        resolve_step_interval(
                            parsed=stream_state,
                            requested_fps=(float(neck_cfg["fps"]) if neck_cfg.get("fps") is not None else None),
                            requested_step_interval=(float(neck_cfg["step_interval"]) if neck_cfg.get("step_interval") is not None else None),
                        ),
                        float(neck_cfg.get("speed") or 1.0),
                    )
                    neck_publish_interval = scale_interval_for_speed(
                        float(neck_cfg.get("publish_interval") or 0.0),
                        float(neck_cfg.get("speed") or 1.0),
                    )

                    neck_publisher = publisher
                    neck_publish_lock = publish_lock
                    neck_topic = str(neck_cfg["topic"])
                    neck_publish_count = int(neck_cfg["publish_count"])
                    neck_playback_state_path = stream_dir / "neck_playback_state.json"

                    def run_neck(
                        *,
                        topic: str = neck_topic,
                        publisher=neck_publisher,
                        publish_lock: threading.Lock = neck_publish_lock,
                        publish_count: int = neck_publish_count,
                        playback_state_path: Path = neck_playback_state_path,
                    ) -> None:
                        try:
                            update_mode_status("neck", "running")
                            publish_neck_stream_daemon(
                                stream_dir=stream_dir,
                                topic=topic,
                                publisher=publisher,
                                publish_lock=publish_lock,
                                count=publish_count,
                                interval=neck_publish_interval,
                                step_interval=neck_step_interval,
                                request_created_monotonic=request_created_monotonic,
                                request_started_at=request_started_at,
                                playback_state_path=playback_state_path,
                                quiet=quiet,
                                should_cancel=should_cancel,
                            )
                            update_mode_status("neck", "finished")
                        except PlaybackCancelled:
                            update_mode_status("neck", "cancelled")
                        except Exception as exc:  # noqa: BLE001
                            stop_event.set()
                            thread_errors.append(("neck", exc))
                            update_mode_status("neck", "failed", error=str(exc))

                    threads.append(threading.Thread(target=run_neck, name=f"output-neck-{request_id}", daemon=True))

                if not threads:
                    persist_request_status(
                        status="finished",
                        extra={
                            "stream_dir": str(stream_dir),
                            "modes": dict(mode_status),
                        },
                    )
                else:
                    persist_request_status(
                        status="running",
                        extra={
                            "stream_dir": str(stream_dir),
                            "modes": dict(mode_status),
                        },
                    )
                    for thread in threads:
                        thread.start()
                    for thread in threads:
                        thread.join()

                if thread_errors:
                    mode, exc = thread_errors[0]
                    raise RuntimeError(f"{mode} playback failed: {exc}") from exc
                if should_cancel():
                    persist_request_status(
                        status="cancelled",
                        extra={
                            "stream_dir": str(stream_dir),
                            "modes": dict(mode_status),
                        },
                    )
                else:
                    persist_request_status(
                        status="finished",
                        extra={
                            "stream_dir": str(stream_dir),
                            "modes": dict(mode_status),
                        },
                    )
                persist_state(status="idle", extra={"last_request_id": request_id})
            except PlaybackCancelled as exc:
                persist_request_status(
                    status="cancelled",
                    error=str(exc),
                    extra={
                        "stream_dir": str(stream_dir),
                        "modes": dict(mode_status),
                    },
                )
                persist_state(status="idle", extra={"last_request_id": request_id, "last_cancelled": True})
            except Exception as exc:  # noqa: BLE001
                persist_request_status(
                    status="failed",
                    error=str(exc),
                    extra={
                        "stream_dir": str(stream_dir),
                        "modes": dict(mode_status),
                    },
                )
                persist_state(status="idle", extra={"last_request_id": request_id, "last_error": str(exc)})
            finally:
                processing_path.unlink(missing_ok=True)
    except KeyboardInterrupt:
        persist_state(status="stopped")
        return 0
    except Exception as exc:  # noqa: BLE001
        persist_state(status="failed", extra={"error": str(exc)})
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
