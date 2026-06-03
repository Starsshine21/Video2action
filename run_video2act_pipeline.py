#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parent
ENV_SCRIPT = ROOT / "video2act_env.sh"
CAMERA_SCRIPT = ROOT / "camera_start.sh"
RECORDER_SCRIPT = ROOT / "image_to_video_recoder.py"
CONVERTER_SCRIPT = ROOT / "scripts" / "video_to_human_action_commands.py"
SEND_SCRIPT = ROOT / "send.py"
WARM_RECORDER_SCRIPT = ROOT / "warm_image_recorder.py"
DEFAULT_MODEL = ROOT / "models" / "mediapipe" / "pose_landmarker_lite.task"
PIPELINE_LOG_ROOT = ROOT / "logs" / "pipeline"
WARM_RECORDER_PID_FILE = ROOT / "camera_warm_recorder.pid"
WARM_RECORDER_READY_FILE = ROOT / "camera_warm_recorder_ready.json"
WARM_RECORDER_STATE_FILE = ROOT / "camera_warm_recorder_state.json"
WARM_RECORDER_CONTROL_FILE = ROOT / "camera_warm_recorder_control.json"
ROBOT_OUTPUT_DAEMON_ROOT = ROOT / ".robot_output_daemon"
ROBOT_OUTPUT_DAEMON_PID_FILE = ROBOT_OUTPUT_DAEMON_ROOT / "daemon.pid"
ROBOT_OUTPUT_DAEMON_READY_FILE = ROBOT_OUTPUT_DAEMON_ROOT / "ready.json"
ROBOT_OUTPUT_DAEMON_STATE_FILE = ROBOT_OUTPUT_DAEMON_ROOT / "state.json"
ROBOT_OUTPUT_DAEMON_REQUESTS_DIR = ROBOT_OUTPUT_DAEMON_ROOT / "requests"
ROBOT_OUTPUT_DAEMON_VERSION = 5


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def build_ros_shell(command: list[str | Path]) -> list[str]:
    sourced = f"source {shlex.quote(str(ENV_SCRIPT))} && exec {shell_join(command)}"
    return ["bash", "-lc", sourced]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 1.0:
        return f"{seconds * 1000:.0f} 毫秒"
    if seconds < 60.0:
        return f"{seconds:.1f} 秒"
    minutes, remain = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)} 分 {remain:.1f} 秒"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours} 小时 {minutes} 分 {remain:.1f} 秒"


def log_stage_start(name: str) -> float:
    log(f"开始{name}。")
    return time.perf_counter()


def log_stage_end(name: str, started_at: float, *, detail: str | None = None) -> None:
    suffix = f" {detail}" if detail else ""
    log(f"{name}完成，耗时 {format_duration(time.perf_counter() - started_at)}。{suffix}".rstrip())


def log_file_tail(path: Path | None, *, label: str, max_lines: int = 80) -> None:
    if path is None:
        return
    if not path.exists():
        log(f"{label}日志不存在：{path}")
        return
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        log(f"读取{label}日志失败：{path} ({exc})")
        return
    if not lines:
        log(f"{label}日志为空：{path}")
        return
    log(f"{label}日志尾部（{path}）：")
    for line in lines[-max_lines:]:
        print(line, flush=True)


def as_float(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def as_int(value: object) -> int | None:
    return value if isinstance(value, int) else None


def format_latency_summary(payload: dict[str, object], *, label: str) -> str | None:
    count = as_int(payload.get("latency_sample_count"))
    latest = as_float(payload.get("capture_to_publish_latency_latest_seconds"))
    avg = as_float(payload.get("capture_to_publish_latency_avg_seconds"))
    std = as_float(payload.get("capture_to_publish_latency_std_seconds"))
    min_latency = as_float(payload.get("capture_to_publish_latency_min_seconds"))
    max_latency = as_float(payload.get("capture_to_publish_latency_max_seconds"))
    step_index = as_int(payload.get("latest_latency_step_index"))
    subscriber_count = as_int(payload.get("latest_latency_subscriber_count_at_send"))
    if not count or latest is None:
        return None

    parts = [
        f"{label}时延：step {step_index if step_index is not None else '?'}",
        f"拍摄->发布 {format_duration(latest)}",
    ]
    if avg is not None:
        parts.append(f"平均 {format_duration(avg)}")
    if std is not None:
        parts.append(f"抖动 {format_duration(std)}")
    if min_latency is not None and max_latency is not None:
        parts.append(f"范围 {format_duration(min_latency)}..{format_duration(max_latency)}")
    breakdown_parts: list[str] = []
    for key, stage_label in (
        ("latency_capture_to_frame_save_seconds", "到录制器"),
        ("latency_frame_save_to_inference_start_seconds", "等推理"),
        ("latency_inference_seconds", "推理"),
        ("latency_inference_to_step_write_seconds", "映射/写step"),
        ("latency_step_write_to_sender_read_seconds", "输出队列"),
        ("latency_sender_read_to_publish_start_seconds", "播放等待"),
        ("latency_ros_publish_call_seconds", "ROS publish"),
    ):
        value = as_float(payload.get(key))
        if value is not None:
            breakdown_parts.append(f"{stage_label} {format_duration(value)}")
    if breakdown_parts:
        parts.append("拆分 " + " / ".join(breakdown_parts))
    if subscriber_count is not None:
        parts.append(f"subscriber={subscriber_count}")
    return "；".join(parts) + "。"


def start_stream_latency_monitor(
    stream_dir: Path,
    *,
    modes: list[tuple[str, str]],
    poll_seconds: float,
) -> tuple[threading.Event, threading.Thread]:
    stop_event = threading.Event()
    last_seen: dict[str, tuple[int | None, float | None]] = {}

    def monitor() -> None:
        while not stop_event.is_set():
            for mode, label in modes:
                payload = load_stream_state(stream_dir / f"{mode}_playback_state.json")
                if not payload:
                    continue
                step_index = as_int(payload.get("latest_latency_step_index"))
                publish_time = as_float(payload.get("latest_latency_publish_wall_time"))
                key = (step_index, publish_time)
                if last_seen.get(mode) == key:
                    continue
                summary = format_latency_summary(payload, label=label)
                if summary is None:
                    continue
                last_seen[mode] = key
                log(summary)
                break
            stop_event.wait(max(0.01, poll_seconds))

    thread = threading.Thread(target=monitor, name="stream-latency-monitor", daemon=True)
    thread.start()
    return stop_event, thread


def run_checked(
    command: list[str | Path],
    *,
    needs_ros_env: bool = False,
    env: dict[str, str] | None = None,
    label: str | None = None,
    output_path: Path | None = None,
) -> None:
    argv = build_ros_shell(command) if needs_ros_env else [str(command[0]), *[str(part) for part in command[1:]]]
    started_at = log_stage_start(label) if label else None
    output_handle = None
    stdout = None
    stderr = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_handle = output_path.open("w", encoding="utf-8")
        stdout = output_handle
        stderr = subprocess.STDOUT
    try:
        subprocess.run(
            argv,
            check=True,
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=stderr,
        )
    except subprocess.CalledProcessError:
        if label and started_at is not None:
            log(f"{label}失败，耗时 {format_duration(time.perf_counter() - started_at)}。")
        log_file_tail(output_path, label=(label or "子进程"))
        raise
    finally:
        if output_handle is not None:
            output_handle.close()
    if label and started_at is not None:
        log_stage_end(label, started_at)


def wait_started_process(
    process: subprocess.Popen[str],
    *,
    name: str,
    started_at: float | None = None,
    log_tail_path: Path | None = None,
) -> None:
    try:
        return_code = process.wait()
    except KeyboardInterrupt:
        stop_process(process, name=name)
        raise
    if return_code != 0:
        if started_at is not None:
            log(f"{name}失败，耗时 {format_duration(time.perf_counter() - started_at)}。")
        log_file_tail(log_tail_path, label=name)
        raise subprocess.CalledProcessError(return_code, process.args)
    if started_at is not None:
        log_stage_end(name, started_at)


def tee_process_output(process: subprocess.Popen[str], output_path: Path) -> None:
    def forward() -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output_handle:
            if process.stdout is None:
                return
            for line in process.stdout:
                print(line, end="", flush=True)
                output_handle.write(line)
                output_handle.flush()

    threading.Thread(target=forward, name=f"tee-{process.pid}", daemon=True).start()


def start_process(
    command: list[str | Path],
    *,
    needs_ros_env: bool = False,
    env: dict[str, str] | None = None,
    output_path: Path | None = None,
    display_output: bool = False,
) -> subprocess.Popen[str]:
    argv = build_ros_shell(command) if needs_ros_env else [str(command[0]), *[str(part) for part in command[1:]]]
    output_handle = None
    stdout = None
    stderr = None
    if output_path is not None and display_output:
        stdout = subprocess.PIPE
        stderr = subprocess.STDOUT
    elif output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_handle = output_path.open("w", encoding="utf-8")
        stdout = output_handle
        stderr = subprocess.STDOUT
    try:
        process = subprocess.Popen(
            argv,
            cwd=ROOT,
            env=env,
            text=True,
            start_new_session=True,
            stdout=stdout,
            stderr=stderr,
        )
        if output_path is not None and display_output:
            tee_process_output(process, output_path)
        return process
    finally:
        if output_handle is not None:
            output_handle.close()


def stop_process(
    process: subprocess.Popen[str] | None,
    *,
    name: str,
    interrupt_timeout: float = 10.0,
    terminate_timeout: float = 5.0,
    announce: bool = True,
) -> None:
    if process is None or process.poll() is not None:
        return

    started_at = time.perf_counter()
    if announce:
        log(f"正在停止{name}。")
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=interrupt_timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=terminate_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
    if announce:
        log(f"{name}已停止，耗时 {format_duration(time.perf_counter() - started_at)}。")


def find_latest_video(recording_dir: Path, *, started_after: float) -> Path:
    candidates = sorted(recording_dir.glob("video_*.mp4"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No recorded mp4 found under {recording_dir}")

    for candidate in candidates:
        if candidate.stat().st_mtime >= started_after - 1.0:
            return candidate
    raise FileNotFoundError(f"No new recorded mp4 found under {recording_dir} after the current recording session started.")


def find_latest_recording_session(recording_dir: Path, *, started_after: float) -> dict:
    manifests = sorted(
        recording_dir.glob("recording_*/recording_session.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not manifests:
        raise FileNotFoundError(f"No recording_session.json found under {recording_dir}")

    for manifest_path in manifests:
        if manifest_path.stat().st_mtime < started_after - 1.0:
            continue
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            payload["manifest_path"] = str(manifest_path)
            return payload
    raise FileNotFoundError(f"No new recording_session.json found under {recording_dir} after the current recording session started.")


_FRAME_FILENAME_RE = re.compile(r"frame_\d+_(\d{8}_\d{6}_\d{6})\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def infer_capture_fps_from_frames(frames_dir: Path) -> float | None:
    frame_paths = sorted(
        path for path in frames_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(frame_paths) < 2:
        return None

    timestamps: list[float] = []
    for frame_path in frame_paths:
        match = _FRAME_FILENAME_RE.fullmatch(frame_path.name)
        if not match:
            continue
        try:
            dt = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S_%f")
        except ValueError:
            continue
        timestamps.append(dt.timestamp())
    if len(timestamps) < 2:
        return None

    duration = timestamps[-1] - timestamps[0]
    if duration <= 0.0:
        return None
    return (len(timestamps) - 1) / duration


def find_latest_recording_frames(recording_dir: Path, *, started_after: float) -> dict:
    candidates = sorted(
        (path for path in recording_dir.glob("recording_*/frames") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No recording frames directories found under {recording_dir}")

    for frames_dir in candidates:
        if frames_dir.stat().st_mtime < started_after - 1.0:
            continue
        frame_count = sum(
            1 for path in frames_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if frame_count < 1:
            continue
        capture_fps = infer_capture_fps_from_frames(frames_dir)
        return {
            "recording_name": frames_dir.parent.name,
            "session_dir": str(frames_dir.parent),
            "frames_dir": str(frames_dir),
            "frame_count": frame_count,
            "capture_fps": capture_fps,
            "manifest_path": None,
            "recovered_without_manifest": True,
        }
    raise FileNotFoundError(f"No usable recording frames found under {recording_dir} after the current recording session started.")


def find_recording_progress(recording_dir: Path, *, started_after: float) -> dict | None:
    candidates = sorted(
        (path for path in recording_dir.glob("recording_*/frames") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for frames_dir in candidates:
        if frames_dir.stat().st_mtime < started_after - 1.0:
            continue
        frame_paths = sorted(
            path for path in frames_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not frame_paths:
            continue
        return {
            "recording_name": frames_dir.parent.name,
            "frames_dir": str(frames_dir),
            "frame_count": len(frame_paths),
            "first_frame_path": str(frame_paths[0]),
        }
    return None


def has_usable_recording(video_path: Path | None) -> bool:
    return bool(video_path and video_path.exists() and video_path.is_file() and video_path.stat().st_size > 0)


def load_robot_motion_metadata(robot_json: Path) -> dict[str, float | int]:
    try:
        payload = json.loads(robot_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}

    metadata: dict[str, float | int] = {}
    command_fps = payload.get("command_fps")
    step_count = payload.get("step_count")
    if isinstance(command_fps, (int, float)) and float(command_fps) > 0.0:
        metadata["command_fps"] = float(command_fps)
    if isinstance(step_count, int) and step_count >= 0:
        metadata["step_count"] = step_count
    return metadata


def load_conversion_report(report_path: Path) -> dict[str, int | float | str]:
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}

    metadata: dict[str, int | float | str] = {}
    frame_count = payload.get("frame_count")
    if isinstance(frame_count, int) and frame_count >= 0:
        metadata["frame_count"] = frame_count
    source_frame_count = payload.get("source_frame_count")
    if isinstance(source_frame_count, int) and source_frame_count >= 0:
        metadata["source_frame_count"] = source_frame_count
    dropped_live_frame_count = payload.get("dropped_live_frame_count")
    if isinstance(dropped_live_frame_count, int) and dropped_live_frame_count >= 0:
        metadata["dropped_live_frame_count"] = dropped_live_frame_count
    effective_sample_fps = payload.get("effective_sample_fps")
    if isinstance(effective_sample_fps, (int, float)) and float(effective_sample_fps) > 0.0:
        metadata["effective_sample_fps"] = float(effective_sample_fps)
    inference_execution = payload.get("inference_execution")
    if isinstance(inference_execution, str) and inference_execution:
        metadata["inference_execution"] = inference_execution
    return metadata


def load_stream_state(stream_state_path: Path) -> dict[str, object]:
    try:
        payload = json.loads(stream_state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def is_pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def read_pid_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def load_warm_recorder_state() -> dict[str, object]:
    return load_stream_state(WARM_RECORDER_STATE_FILE)


def warm_recorder_is_available() -> bool:
    if not WARM_RECORDER_SCRIPT.exists():
        return False
    pid = read_pid_file(WARM_RECORDER_PID_FILE)
    if not is_pid_alive(pid):
        return False
    state = load_warm_recorder_state()
    status = str(state.get("status", "")).strip().lower()
    return bool(state) and bool(state.get("ready")) and status in {"idle", "finished"}


def output_daemon_is_available() -> bool:
    pid = read_pid_file(ROBOT_OUTPUT_DAEMON_PID_FILE)
    if not is_pid_alive(pid):
        return False
    ready = load_stream_state(ROBOT_OUTPUT_DAEMON_READY_FILE)
    if not ready:
        return False
    ready_version = ready.get("daemon_version")
    if not isinstance(ready_version, int) or ready_version != ROBOT_OUTPUT_DAEMON_VERSION:
        return False
    state = load_stream_state(ROBOT_OUTPUT_DAEMON_STATE_FILE)
    status = str(state.get("status", "")).strip().lower()
    state_version = state.get("daemon_version")
    if not isinstance(state_version, int) or state_version != ROBOT_OUTPUT_DAEMON_VERSION:
        return False
    return status in {"idle", "busy"}


def request_output_daemon_playback(
    *,
    request_id: str,
    stream_dir: Path,
    playback_gate_file: Path,
    status_file: Path,
    cancel_file: Path,
    wing_topic: str,
    wing_publish_count: int,
    neck_topic: str,
    neck_publish_count: int,
    publish_interval: float,
    fps: float | None,
    neck_step_interval: float | None,
    speed: float,
    quiet: bool,
    publish_immediately: bool = False,
) -> None:
    ROBOT_OUTPUT_DAEMON_REQUESTS_DIR.mkdir(parents=True, exist_ok=True)
    cancel_file.unlink(missing_ok=True)
    request_path = ROBOT_OUTPUT_DAEMON_REQUESTS_DIR / f"{request_id}.json"
    write_json_atomic(
        request_path,
        {
            "request_id": request_id,
            "stream_dir": str(stream_dir),
            "playback_gate_file": str(playback_gate_file),
            "status_file": str(status_file),
            "cancel_file": str(cancel_file),
            "parent_launch_monotonic": time.monotonic(),
            "quiet": quiet,
            "wing": {
                "topic": wing_topic,
                "publish_count": int(wing_publish_count),
                "publish_interval": float(publish_interval),
                "fps": (None if fps is None else float(fps)),
                "step_interval": (0.0 if publish_immediately else None),
                "speed": float(speed),
            },
            "neck": {
                "topic": neck_topic,
                "publish_count": int(neck_publish_count),
                "publish_interval": float(publish_interval),
                "fps": (
                    None
                    if publish_immediately or neck_step_interval is not None
                    else (None if fps is None else float(fps))
                ),
                "step_interval": (
                    0.0
                    if publish_immediately
                    else (None if neck_step_interval is None else float(neck_step_interval))
                ),
                "speed": float(speed),
            },
        },
    )


def wait_for_output_daemon_status(
    *,
    request_id: str,
    status_file: Path,
    acceptable_statuses: set[str],
    timeout: float | None = None,
    heartbeat_seconds: float = 3.0,
) -> dict[str, object]:
    deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
    last_heartbeat = 0.0

    def format_playback_state(mode: str, stream_dir: Path | None) -> str:
        if stream_dir is None:
            return f"{mode}=unknown"
        state = load_stream_state(stream_dir / f"{mode}_playback_state.json")
        if not state:
            return f"{mode}=unknown"
        published_steps = state.get("published_steps")
        emitted_steps = state.get("emitted_steps")
        zero_subscriber = state.get("zero_subscriber_publish_count")
        max_subscriber = state.get("max_subscriber_count_at_send")
        latest_latency = as_float(state.get("capture_to_publish_latency_latest_seconds"))
        status_text = str(state.get("status") or "unknown")
        pieces = [f"status={status_text}"]
        if isinstance(published_steps, int):
            pieces.append(f"published={published_steps}")
        if isinstance(emitted_steps, int):
            pieces.append(f"emitted={emitted_steps}")
        if isinstance(zero_subscriber, int):
            pieces.append(f"zero_subscriber={zero_subscriber}")
        if isinstance(max_subscriber, int):
            pieces.append(f"max_subscriber={max_subscriber}")
        if latest_latency is not None:
            pieces.append(f"latency={format_duration(latest_latency)}")
        return f"{mode}(" + ", ".join(pieces) + ")"

    while True:
        payload = load_stream_state(status_file)
        if payload:
            state_request_id = str(payload.get("request_id") or "")
            status = str(payload.get("status", "")).strip().lower()
            if state_request_id == request_id and status in acceptable_statuses:
                return payload
            if state_request_id == request_id and status in {"failed", "cancelled"}:
                raise RuntimeError(str(payload.get("error") or f"输出守护进程状态异常: {status}"))
            now = time.monotonic()
            if state_request_id == request_id and heartbeat_seconds > 0.0 and now - last_heartbeat >= heartbeat_seconds:
                last_heartbeat = now
                modes = payload.get("modes")
                stream_dir_value = payload.get("stream_dir")
                stream_dir = Path(str(stream_dir_value)) if stream_dir_value else None
                log(
                    "正在等待常驻输出守护进程完成："
                    f"status={status or 'unknown'} modes={modes} "
                    f"{format_playback_state('wing', stream_dir)} "
                    f"{format_playback_state('neck', stream_dir)}"
                )
        daemon_pid = read_pid_file(ROBOT_OUTPUT_DAEMON_PID_FILE)
        if not is_pid_alive(daemon_pid):
            raise RuntimeError("常驻输出守护进程已退出。")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for output daemon status: {sorted(acceptable_statuses)}")
        time.sleep(0.05)


def cancel_output_daemon_request(*, cancel_file: Path | None) -> None:
    if cancel_file is None:
        return
    write_json_atomic(
        cancel_file,
        {
            "cancelled_at": time.time(),
        },
    )


def request_warm_recording_start(
    *,
    request_id: str,
    recording_name: str,
    output_dir: Path,
    fps: float,
) -> None:
    write_json_atomic(
        WARM_RECORDER_CONTROL_FILE,
        {
            "action": "start",
            "request_id": request_id,
            "recording_name": recording_name,
            "output_dir": str(output_dir),
            "fps": float(fps),
        },
    )


def request_warm_recording_stop(*, request_id: str) -> None:
    write_json_atomic(
        WARM_RECORDER_CONTROL_FILE,
        {
            "action": "stop",
            "request_id": request_id,
        },
    )


def wait_for_warm_recording_state(
    *,
    request_id: str,
    acceptable_statuses: set[str],
    timeout: float | None = None,
) -> dict[str, object]:
    deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
    while True:
        state = load_warm_recorder_state()
        if state:
            state_request_id = str(state.get("request_id") or "")
            status = str(state.get("status", "")).strip().lower()
            if state_request_id == request_id and status in acceptable_statuses:
                return state
            if state_request_id == request_id and status == "failed":
                raise RuntimeError(str(state.get("error") or "待命录制器录制失败"))
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for warm recorder state: {sorted(acceptable_statuses)}")
        time.sleep(0.05)


def log_playback_stall_summary(state_path: Path, *, label: str) -> None:
    payload = load_stream_state(state_path)
    if not payload:
        return
    wait_event_count = payload.get("wait_event_count")
    wait_total_seconds = payload.get("wait_total_seconds")
    wait_max_seconds = payload.get("wait_max_seconds")
    stall_count = payload.get("stall_count")
    stall_total_seconds = payload.get("stall_total_seconds")
    emitted_steps = payload.get("emitted_steps")
    emitted_suffix = ""
    if isinstance(emitted_steps, int) and emitted_steps >= 0:
        emitted_suffix = f"，共发送 {emitted_steps} 步"
    if not isinstance(stall_count, int) or stall_count <= 0:
        if isinstance(wait_event_count, int) and wait_event_count > 0:
            total_wait = float(wait_total_seconds) if isinstance(wait_total_seconds, (int, float)) else 0.0
            max_wait = float(wait_max_seconds) if isinstance(wait_max_seconds, (int, float)) else 0.0
            log(
                f"{label}未检测到超过 500 毫秒的阻塞，但等待后续 step {wait_event_count} 次，"
                f"累计等待 {format_duration(total_wait)}，单次最长 {format_duration(max_wait)}{emitted_suffix}。"
            )
        else:
            log(f"{label}未检测到等待后续 step 的阻塞{emitted_suffix}。")
    else:
        total_seconds = float(stall_total_seconds) if isinstance(stall_total_seconds, (int, float)) else 0.0
        log(
            f"{label}在流式输出过程中等待后续 step {stall_count} 次，"
            f"累计阻塞 {format_duration(total_seconds)}{emitted_suffix}。"
        )

    published_steps = payload.get("published_steps")
    target_rate_hz = payload.get("target_rate_hz")
    actual_rate_hz = payload.get("actual_rate_hz")
    startup_delay_seconds = payload.get("startup_delay_seconds")
    pre_script_startup_seconds = payload.get("pre_script_startup_seconds")
    tail_after_last_publish_seconds = payload.get("tail_after_last_publish_seconds")
    process_total_runtime_seconds = payload.get("process_total_runtime_seconds")
    deadline_miss_count = payload.get("deadline_miss_count")
    deadline_miss_max_seconds = payload.get("deadline_miss_max_seconds")
    publish_call_avg_seconds = payload.get("publish_call_avg_seconds")
    publish_call_max_seconds = payload.get("publish_call_max_seconds")
    zero_subscriber_publish_count = payload.get("zero_subscriber_publish_count")
    min_subscriber_count_at_send = payload.get("min_subscriber_count_at_send")
    max_subscriber_count_at_send = payload.get("max_subscriber_count_at_send")
    if isinstance(published_steps, int) and published_steps > 0:
        if isinstance(zero_subscriber_publish_count, int):
            min_subscriber_text = "未知"
            max_subscriber_text = "未知"
            if isinstance(min_subscriber_count_at_send, int):
                min_subscriber_text = str(min_subscriber_count_at_send)
            if isinstance(max_subscriber_count_at_send, int):
                max_subscriber_text = str(max_subscriber_count_at_send)
            if zero_subscriber_publish_count > 0:
                log(
                    f"{label}接收端检查：{zero_subscriber_publish_count}/{published_steps} 次发送时 "
                    f"subscribers_at_send=0，机器人很可能没有收到这些消息；"
                    f"发送时 subscriber 数范围 {min_subscriber_text}..{max_subscriber_text}。"
                )
            else:
                log(
                    f"{label}接收端检查：所有发送时都检测到 subscriber，"
                    f"发送时 subscriber 数范围 {min_subscriber_text}..{max_subscriber_text}。"
                )
        latency_summary = format_latency_summary(payload, label=label)
        if latency_summary is not None:
            log(latency_summary)
        actual_rate_text = "inf"
        if isinstance(actual_rate_hz, (int, float)):
            actual_rate_text = f"{float(actual_rate_hz):.3f}"
        elif isinstance(actual_rate_hz, str):
            actual_rate_text = actual_rate_hz
        target_rate_text = "未知"
        if isinstance(target_rate_hz, (int, float)) and float(target_rate_hz) > 0.0:
            target_rate_text = f"{float(target_rate_hz):.3f}"
        startup_text = "未知"
        if isinstance(startup_delay_seconds, (int, float)):
            startup_text = format_duration(float(startup_delay_seconds))
        pre_startup_text = "未知"
        if isinstance(pre_script_startup_seconds, (int, float)):
            pre_startup_text = format_duration(float(pre_script_startup_seconds))
        tail_text = "未知"
        if isinstance(tail_after_last_publish_seconds, (int, float)):
            tail_text = format_duration(float(tail_after_last_publish_seconds))
        process_runtime_text = "未知"
        if isinstance(process_total_runtime_seconds, (int, float)):
            process_runtime_text = format_duration(float(process_total_runtime_seconds))
        deadline_miss_text = "未知"
        if isinstance(deadline_miss_count, int):
            deadline_miss_text = str(deadline_miss_count)
        deadline_miss_max_text = "未知"
        if isinstance(deadline_miss_max_seconds, (int, float)):
            deadline_miss_max_text = format_duration(float(deadline_miss_max_seconds))
        avg_call_text = "未知"
        if isinstance(publish_call_avg_seconds, (int, float)):
            avg_call_text = format_duration(float(publish_call_avg_seconds))
        max_call_text = "未知"
        if isinstance(publish_call_max_seconds, (int, float)):
            max_call_text = format_duration(float(publish_call_max_seconds))
        log(
            f"{label}发送统计：目标 {target_rate_text} 条/秒，实际 {actual_rate_text} 条/秒，"
            f"父进程拉起到脚本启动 {pre_startup_text}，脚本启动到首条 {startup_text}，"
            f"末条到进程退出 {tail_text}，进程总耗时 {process_runtime_text}，"
            f"deadline 超时 {deadline_miss_text} 次，"
            f"单步发送平均耗时 {avg_call_text}，单步最慢 {max_call_text}，"
            f"最大超时 {deadline_miss_max_text}。"
        )


def wait_for_stream_buffer(
    stream_state_path: Path,
    *,
    producer: subprocess.Popen[str],
    min_steps: int,
) -> dict[str, object]:
    required_steps = max(1, int(min_steps))
    while True:
        state = load_stream_state(stream_state_path)
        status = str(state.get("status", "")).strip().lower()
        written_steps = state.get("written_step_count")
        if isinstance(written_steps, int) and written_steps >= required_steps:
            return state
        if status == "finished":
            return state
        if status == "failed":
            raise RuntimeError(str(state.get("error") or "转换流式输出失败"))
        return_code = producer.poll()
        if return_code is not None:
            if return_code != 0:
                raise subprocess.CalledProcessError(return_code, producer.args)
            return load_stream_state(stream_state_path)
        time.sleep(0.05)


def wait_for_camera_warmup(
    camera_process: subprocess.Popen[str],
    warmup_seconds: float,
    *,
    announce: bool = True,
) -> None:
    if warmup_seconds <= 0.0:
        return

    started_at = time.perf_counter()
    if announce:
        log(f"摄像头预热中（{warmup_seconds:.1f} 秒）。")
    deadline = time.monotonic() + warmup_seconds
    while True:
        if camera_process.poll() is not None:
            raise RuntimeError(f"camera_start.sh exited early with code {camera_process.returncode}")
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(0.2, remaining))
    if announce:
        log(f"摄像头预热结束，耗时 {format_duration(time.perf_counter() - started_at)}。")


def make_pipeline_log_dir() -> Path:
    log_dir = PIPELINE_LOG_ROOT / f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def resolve_stream_buffer_seconds(
    *,
    requested_buffer_seconds: float | None,
    recorded_duration_seconds: float | None,
) -> tuple[float, bool]:
    if requested_buffer_seconds is not None:
        return max(0.0, float(requested_buffer_seconds)), False
    if recorded_duration_seconds is not None:
        return max(0.0, float(recorded_duration_seconds) * 0.1), True
    return 1.0, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full video2act pipeline: camera -> recording -> action export -> neck/wing publish."
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="Use an existing video and skip camera startup + recording.",
    )
    parser.add_argument(
        "--recording-dir",
        type=Path,
        default=ROOT / "recording",
        help="Directory used by image_to_video_recoder.py.",
    )
    parser.add_argument(
        "--action-out-root",
        type=Path,
        default=ROOT / "outputs",
        help="Root directory for generated action outputs; a per-video subdirectory will be created inside it.",
    )
    parser.add_argument(
        "--camera-warmup",
        type=float,
        default=0.0,
        help="Seconds to wait after starting camera_start.sh before recording. Set to 0 to skip.",
    )
    parser.add_argument(
        "--reuse-camera",
        action="store_true",
        help="Assume the camera ROS node is already running in another terminal and skip camera_start.sh.",
    )
    parser.add_argument(
        "--record-fps",
        type=float,
        default=30.0,
        help="Recorder output fps for image_to_video_recoder.py.",
    )
    parser.add_argument(
        "--record-topic",
        default="/image_web",
        help="ROS image topic used by image_to_video_recoder.py.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        help="Target command fps. The pipeline samples the video at this rate and sends neck commands at the same rate.",
    )
    parser.add_argument(
        "--extract-fps",
        type=float,
        help="Advanced override for video sampling rate. Prefer --fps for normal use.",
    )
    parser.add_argument(
        "--mapping-strategy",
        choices=["direct", "stable", "expressive"],
        default="stable",
        help="Human mapping strategy.",
    )
    parser.add_argument(
        "--human-model",
        type=Path,
        default=DEFAULT_MODEL,
        help="MediaPipe PoseLandmarker .task model path.",
    )
    parser.add_argument(
        "--human-max-long-side",
        type=int,
        default=512,
        help="Resize frames before MediaPipe inference so the long side does not exceed this value. Use 0 to disable resizing.",
    )
    parser.add_argument(
        "--converter-python",
        type=Path,
        default=(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv" / "bin" / "python").exists() else Path(sys.executable),
        help="Python interpreter used for video_to_human_action_commands.py.",
    )
    parser.add_argument(
        "--ros-python",
        default="python3",
        help="Python interpreter used for ROS-based recorder and sender scripts.",
    )
    parser.add_argument(
        "--wing-topic",
        default="/scheduler_json",
        help="ROS topic for wing_action publishing.",
    )
    parser.add_argument(
        "--neck-topic",
        default="/cmd_hed",
        help="ROS topic for neck_action publishing.",
    )
    parser.add_argument(
        "--wing-publish-count",
        type=int,
        default=1,
        help="How many times to publish the wing payload. Set to 0 to skip.",
    )
    parser.add_argument(
        "--neck-publish-count",
        type=int,
        default=1,
        help="How many times to publish the full neck sequence. Set to 0 to skip.",
    )
    parser.add_argument(
        "--publish-interval",
        type=float,
        default=0.0,
        help="Interval in seconds between repeated full publishes.",
    )
    parser.add_argument(
        "--neck-step-interval",
        type=float,
        help="Optional explicit interval between consecutive neck cmd_hed_n steps. If omitted, use 1/fps.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Output playback speed multiplier. 0.5 means half speed and doubles total playback time; 2.0 means double speed.",
    )
    parser.add_argument(
        "--dry-run-send",
        action="store_true",
        help="Validate send payloads but do not publish to ROS2.",
    )
    parser.add_argument(
        "--wait-for-subscriber-timeout",
        type=float,
        default=3.0,
        help="Seconds each sender waits for a ROS subscriber before publishing.",
    )
    parser.add_argument(
        "--require-subscriber",
        action="store_true",
        help="Fail before publishing if no ROS subscriber is visible before the timeout.",
    )
    parser.add_argument(
        "--post-publish-spin-seconds",
        type=float,
        default=0.1,
        help="Seconds to spin after each publish before recording subscriber count.",
    )
    parser.add_argument(
        "--print-send-payload",
        action="store_true",
        help="Print exact wing/neck payloads into the sender log files.",
    )
    parser.add_argument(
        "--show-send-logs",
        action="store_true",
        help="Mirror sender logs to the main terminal while still writing the sender log files.",
    )
    parser.add_argument(
        "--latency-log",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print live capture-to-publish latency from stream playback state.",
    )
    parser.add_argument(
        "--latency-log-poll-seconds",
        type=float,
        default=0.05,
        help="How often the main pipeline polls stream playback state for latency logs.",
    )
    parser.add_argument(
        "--inference-workers",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="How many MediaPipe worker processes to use during conversion.",
    )
    parser.add_argument(
        "--inference-chunk-size",
        type=int,
        default=64,
        help="How many sampled frames each MediaPipe worker handles per chunk.",
    )
    parser.add_argument(
        "--stream-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start output once a small step buffer is ready instead of waiting for the whole conversion to finish.",
    )
    parser.add_argument(
        "--stream-buffer-seconds",
        type=float,
        help="How much motion to buffer before starting stream output. Batch mode defaults to 10%% of the recorded duration; live recording mode defaults to the first available step.",
    )
    parser.add_argument(
        "--live-drop-stale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "In live camera mode, drop sampled frames that became stale before inference could process them. "
            "Keeps robot motion close to the current camera frame instead of replaying backlog."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.fps is not None and args.fps <= 0.0:
        raise SystemExit("--fps must be > 0 when provided.")
    if args.extract_fps is not None and args.extract_fps <= 0.0:
        raise SystemExit("--extract-fps must be > 0 when provided.")
    if (
        args.fps is not None
        and args.extract_fps is not None
        and not math.isclose(float(args.fps), float(args.extract_fps), rel_tol=0.0, abs_tol=1e-6)
    ):
        raise SystemExit("--fps and --extract-fps currently must be the same value when both are provided.")
    if args.camera_warmup < 0.0:
        raise SystemExit("--camera-warmup must be >= 0.")
    if args.publish_interval < 0.0:
        raise SystemExit("--publish-interval must be >= 0.")
    if args.neck_step_interval is not None and args.neck_step_interval < 0.0:
        raise SystemExit("--neck-step-interval must be >= 0.")
    if args.speed <= 0.0:
        raise SystemExit("--speed must be > 0.")
    if args.wing_publish_count < 0:
        raise SystemExit("--wing-publish-count must be >= 0.")
    if args.neck_publish_count < 0:
        raise SystemExit("--neck-publish-count must be >= 0.")
    if args.inference_workers <= 0:
        raise SystemExit("--inference-workers must be > 0.")
    if args.inference_chunk_size <= 0:
        raise SystemExit("--inference-chunk-size must be > 0.")
    if args.human_max_long_side < 0:
        raise SystemExit("--human-max-long-side must be >= 0.")
    if args.stream_buffer_seconds is not None and args.stream_buffer_seconds < 0.0:
        raise SystemExit("--stream-buffer-seconds must be >= 0.")
    if args.latency_log_poll_seconds <= 0.0:
        raise SystemExit("--latency-log-poll-seconds must be > 0.")
    if args.wait_for_subscriber_timeout < 0.0:
        raise SystemExit("--wait-for-subscriber-timeout must be >= 0.")
    if args.post_publish_spin_seconds < 0.0:
        raise SystemExit("--post-publish-spin-seconds must be >= 0.")

    pipeline_log_dir = make_pipeline_log_dir()
    pipeline_started_at = time.perf_counter()
    log("开始执行 video2act 流水线。")
    try:
        env = dict(os.environ)
        env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        env.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
        args.action_out_root.mkdir(parents=True, exist_ok=True)
        send_needs_ros_env = not args.dry_run_send
        use_output_daemon = bool(args.reuse_camera and not args.dry_run_send and output_daemon_is_available())
        if args.show_send_logs and use_output_daemon:
            use_output_daemon = False
            log("已启用 --show-send-logs，本次改用独立输出进程，以便把每条发送日志同步打印到终端。")
        stream_output_requested = (
            args.stream_output
            and not args.dry_run_send
            and (args.wing_publish_count > 0 or args.neck_publish_count > 0)
        )
        if args.reuse_camera and stream_output_requested and not args.dry_run_send and not use_output_daemon:
            log("未检测到可用的常驻输出守护进程，回退为独立输出进程。")

        camera_process: subprocess.Popen[str] | None = None
        camera_shutdown_thread: threading.Thread | None = None
        wing_process: subprocess.Popen[str] | None = None
        neck_process: subprocess.Popen[str] | None = None
        converter_process: subprocess.Popen[str] | None = None
        recorded_video: Path | None = None
        recorded_frames_dir: Path | None = None
        recorded_session_name: str | None = None
        recorded_source_fps: float | None = None
        recorded_duration_seconds: float | None = None
        recording_session: dict | None = None
        capture_started_at: float | None = None
        recorder_process: subprocess.Popen[str] | None = None
        warm_recorder_request_id: str | None = None
        action_out_dir: Path | None = None
        stream_dir: Path | None = None
        stream_state_path: Path | None = None
        playback_gate_file: Path | None = None
        live_recording_finished_file: Path | None = None
        output_started_at: float | None = None
        stream_senders_announced = False
        live_processing_enabled = bool(args.video is None and stream_output_requested)
        requested_recording_name: str | None = None
        conversion_started_at: float | None = None
        live_initial_buffer_steps: int | None = None
        live_buffer_seconds: float | None = None
        command_fps: float = float((args.fps if args.fps is not None else args.extract_fps) or 2.0)
        buffered_step_count: int | None = None
        output_daemon_request_id: str | None = None
        output_daemon_status_file: Path | None = None
        output_daemon_cancel_file: Path | None = None
        latency_monitor_stop: threading.Event | None = None
        latency_monitor_thread: threading.Thread | None = None

        def append_send_diagnostics(command: list) -> None:
            command.extend(
                [
                    "--wait-for-subscriber-timeout",
                    str(args.wait_for_subscriber_timeout),
                    "--post-publish-spin-seconds",
                    str(args.post_publish_spin_seconds),
                ]
            )
            if args.require_subscriber and not args.dry_run_send:
                command.append("--require-subscriber")
            if args.print_send_payload:
                command.append("--print-payload")

        def ensure_latency_monitor() -> None:
            nonlocal latency_monitor_stop
            nonlocal latency_monitor_thread
            if not args.latency_log or not stream_output_requested or stream_dir is None:
                return
            if latency_monitor_stop is not None:
                return
            modes: list[tuple[str, str]] = []
            if args.wing_publish_count > 0:
                modes.append(("wing", "动作"))
            elif args.neck_publish_count > 0:
                modes.append(("neck", "动作"))
            if not modes:
                return
            latency_monitor_stop, latency_monitor_thread = start_stream_latency_monitor(
                stream_dir,
                modes=modes,
                poll_seconds=args.latency_log_poll_seconds,
            )

        def start_legacy_stream_sender_processes() -> None:
            nonlocal wing_process
            nonlocal neck_process
            if stream_dir is None:
                raise RuntimeError("stream_dir is missing for legacy stream sender startup")

            if wing_process is None and args.wing_publish_count > 0:
                wing_command = [
                    args.ros_python,
                    SEND_SCRIPT,
                    "--stream-dir",
                    stream_dir,
                    "--mode",
                    "wing",
                    "--topic",
                    args.wing_topic,
                    "--publish-count",
                    str(args.wing_publish_count),
                    "--publish-interval",
                    str(args.publish_interval),
                    "--speed",
                    str(args.speed),
                    "--stream-state-timeout",
                    "0",
                    "--playback-gate-file",
                    playback_gate_file,
                    "--parent-launch-monotonic",
                    str(time.monotonic()),
                    "--quiet",
                ]
                append_send_diagnostics(wing_command)
                if live_processing_enabled:
                    wing_command.extend(["--step-interval", "0"])
                wing_process = start_process(
                    wing_command,
                    needs_ros_env=send_needs_ros_env,
                    env=env,
                    output_path=pipeline_log_dir / "wing_send.log",
                    display_output=args.show_send_logs,
                )

            if neck_process is None and args.neck_publish_count > 0:
                neck_command = [
                    args.ros_python,
                    SEND_SCRIPT,
                    "--stream-dir",
                    stream_dir,
                    "--mode",
                    "neck",
                    "--topic",
                    args.neck_topic,
                    "--publish-count",
                    str(args.neck_publish_count),
                    "--publish-interval",
                    str(args.publish_interval),
                    "--speed",
                    str(args.speed),
                    "--stream-state-timeout",
                    "0",
                    "--playback-gate-file",
                    playback_gate_file,
                    "--parent-launch-monotonic",
                    str(time.monotonic()),
                    "--quiet",
                ]
                append_send_diagnostics(neck_command)
                if live_processing_enabled:
                    neck_command.extend(["--step-interval", "0"])
                elif args.neck_step_interval is not None:
                    neck_command.extend(["--step-interval", str(args.neck_step_interval)])
                neck_process = start_process(
                    neck_command,
                    needs_ros_env=send_needs_ros_env,
                    env=env,
                    output_path=pipeline_log_dir / "neck_send.log",
                    display_output=args.show_send_logs,
                )

        def ensure_stream_sender_processes(source_name: str) -> None:
            nonlocal action_out_dir
            nonlocal stream_dir
            nonlocal stream_state_path
            nonlocal playback_gate_file
            nonlocal wing_process
            nonlocal neck_process
            nonlocal stream_senders_announced
            nonlocal output_daemon_request_id
            nonlocal output_daemon_status_file
            nonlocal output_daemon_cancel_file

            if not stream_output_requested:
                return

            if action_out_dir is None:
                action_out_dir = args.action_out_root / source_name
                action_out_dir.mkdir(parents=True, exist_ok=True)
            if stream_dir is None:
                stream_dir = action_out_dir / "_stream"
                stream_dir.mkdir(parents=True, exist_ok=True)
            if stream_state_path is None:
                stream_state_path = stream_dir / "stream_state.json"
            if playback_gate_file is None:
                playback_gate_file = stream_dir / "playback_gate.json"
                playback_gate_file.unlink(missing_ok=True)
            ensure_latency_monitor()

            if use_output_daemon:
                if output_daemon_request_id is None:
                    output_daemon_request_id = f"{int(time.time() * 1000)}_{os.getpid()}"
                    output_daemon_status_file = stream_dir / "output_daemon_status.json"
                    output_daemon_cancel_file = stream_dir / "output_daemon_cancel.json"
                    if output_daemon_status_file is not None:
                        output_daemon_status_file.unlink(missing_ok=True)
                    if output_daemon_cancel_file is not None:
                        output_daemon_cancel_file.unlink(missing_ok=True)
                    request_output_daemon_playback(
                        request_id=output_daemon_request_id,
                        stream_dir=stream_dir,
                        playback_gate_file=playback_gate_file,
                        status_file=output_daemon_status_file,
                        cancel_file=output_daemon_cancel_file,
                        wing_topic=args.wing_topic,
                        wing_publish_count=args.wing_publish_count,
                        neck_topic=args.neck_topic,
                        neck_publish_count=args.neck_publish_count,
                        publish_interval=args.publish_interval,
                        fps=(args.fps if args.fps is not None else args.extract_fps),
                        neck_step_interval=args.neck_step_interval,
                        speed=args.speed,
                        quiet=True,
                        publish_immediately=live_processing_enabled,
                    )
                if not stream_senders_announced:
                    stream_senders_announced = True
                    log("已连接常驻输出守护进程，正在后台等待转换结果和缓冲放行。")
                return

            start_legacy_stream_sender_processes()
            if not stream_senders_announced and (wing_process is not None or neck_process is not None):
                stream_senders_announced = True
                log("已预启动输出进程，正在后台等待转换结果和缓冲放行。")

        def release_playback_gate() -> None:
            if playback_gate_file is None:
                return
            write_json_atomic(
                playback_gate_file,
                {
                    "released_at": time.time(),
                },
            )

        def build_converter_command(
            *,
            source_name: str,
            live_watch: bool,
            target_fps: float | None = None,
        ) -> list[str | Path]:
            if action_out_dir is None:
                raise RuntimeError("action_out_dir is missing for converter startup")
            command: list[str | Path] = [
                args.converter_python,
                CONVERTER_SCRIPT,
                "--out-dir",
                action_out_dir,
                "--name",
                source_name,
                "--mapping-strategy",
                args.mapping_strategy,
                "--human-model",
                args.human_model,
                "--human-max-long-side",
                str(args.human_max_long_side),
                "--preserve-frame-steps",
                "--inference-workers",
                str(args.inference_workers),
                "--inference-chunk-size",
                str(args.inference_chunk_size),
            ]
            if recorded_video is not None:
                command.extend(["--video", recorded_video])
            else:
                if recorded_frames_dir is None:
                    raise RuntimeError("recorded_frames_dir is missing for converter startup")
                command.extend(["--frames-dir", recorded_frames_dir])
                if recorded_source_fps is not None:
                    command.extend(["--source-fps", str(recorded_source_fps)])
            effective_target_fps = target_fps if target_fps is not None else (args.fps if args.fps is not None else args.extract_fps)
            if effective_target_fps is not None:
                command.extend(["--extract-fps", str(effective_target_fps)])
            if stream_output_requested:
                if stream_dir is None:
                    raise RuntimeError("stream_dir is missing for converter startup")
                command.extend(["--stream-dir", stream_dir])
            if live_watch:
                if live_recording_finished_file is None:
                    raise RuntimeError("live_recording_finished_file is missing for live converter startup")
                command.extend(
                    [
                        "--live-watch",
                        "--live-finished-file",
                        live_recording_finished_file,
                    ]
                )
                command.append("--live-drop-stale" if args.live_drop_stale else "--no-live-drop-stale")
            return command

        def start_live_converter_if_needed(source_name: str) -> None:
            nonlocal converter_process
            nonlocal conversion_started_at
            nonlocal live_initial_buffer_steps
            nonlocal live_buffer_seconds
            if not live_processing_enabled or converter_process is not None:
                return
            if recorded_frames_dir is None:
                return
            converter_command = build_converter_command(source_name=source_name, live_watch=True)
            converter_process = start_process(
                converter_command,
                env=env,
                output_path=pipeline_log_dir / "converter.log",
            )
            conversion_started_at = time.perf_counter()
            log("开始转换。")
            if args.stream_buffer_seconds is not None:
                live_buffer_seconds = max(0.0, float(args.stream_buffer_seconds))
                log(f"流式输出缓冲时长为 {live_buffer_seconds:.3f} 秒。")
            else:
                live_buffer_seconds = 0.0
                log("实时模式下未显式设置缓冲，收到首个动作 step 后立即开始输出。")
            requested_fps = args.fps if args.fps is not None else args.extract_fps
            effective_command_fps = float(requested_fps or 2.0)
            live_initial_buffer_steps = max(1, math.ceil(effective_command_fps * live_buffer_seconds))

        def maybe_start_stream_output() -> None:
            nonlocal output_started_at
            nonlocal buffered_step_count
            nonlocal command_fps
            if output_started_at is not None or not stream_output_requested:
                return
            if stream_state_path is None:
                return
            state = load_stream_state(stream_state_path)
            if not state:
                return
            status = str(state.get("status", "")).strip().lower()
            if status == "failed":
                raise RuntimeError(str(state.get("error") or "转换流式输出失败"))
            required_steps = max(1, int(live_initial_buffer_steps or 1))
            written_step_count = state.get("written_step_count")
            if not (isinstance(written_step_count, int) and written_step_count >= required_steps):
                if status != "finished":
                    return
            state_command_fps = state.get("command_fps")
            if isinstance(state_command_fps, (int, float)) and float(state_command_fps) > 0.0:
                command_fps = float(state_command_fps)
            if isinstance(written_step_count, int) and written_step_count >= 0:
                buffered_step_count = written_step_count
            release_playback_gate()
            output_started_at = time.perf_counter()
            if isinstance(buffered_step_count, int) and buffered_step_count > 0:
                log(
                    f"开始输出。已缓冲 {buffered_step_count} 步，目标节奏为 {command_fps:.3f} 条/秒，"
                    f"播放倍速为 {args.speed:.3f}x。"
                )
            else:
                log(f"开始输出。目标节奏为 {command_fps:.3f} 条/秒，播放倍速为 {args.speed:.3f}x。")

        try:
            if args.video is not None:
                recorded_video = args.video.resolve()
                if not recorded_video.exists():
                    raise FileNotFoundError(f"Video does not exist: {recorded_video}")
                log(f"跳过相机与录制，直接使用现有视频：{recorded_video}")
            else:
                args.recording_dir.mkdir(parents=True, exist_ok=True)

                if args.reuse_camera:
                    log("复用外部已启动的摄像头进程，跳过 camera_start.sh。")
                    if args.camera_warmup > 0.0:
                        log(f"已忽略 --camera-warmup={args.camera_warmup:.1f}，因为当前不会启动新的摄像头进程。")
                    log("正在等待图像流。")
                else:
                    log("正在准备摄像头。")
                    camera_process = start_process(
                        [CAMERA_SCRIPT, "--foreground"],
                        needs_ros_env=False,
                        env=env,
                        output_path=pipeline_log_dir / "camera.log",
                    )
                    wait_for_camera_warmup(camera_process, args.camera_warmup, announce=True)
                    log("摄像头进程已启动，正在等待图像流。")

                use_warm_recorder = bool(args.reuse_camera and warm_recorder_is_available())
                recording_started_at = time.time()
                requested_recording_name = datetime.now().strftime("recording_%Y%m%d_%H%M%S")
                recorded_session_name = requested_recording_name
                recorded_frames_dir = (args.recording_dir / requested_recording_name / "frames").resolve()
                action_out_dir = args.action_out_root / requested_recording_name
                action_out_dir.mkdir(parents=True, exist_ok=True)
                if stream_output_requested:
                    stream_dir = action_out_dir / "_stream"
                    stream_dir.mkdir(parents=True, exist_ok=True)
                    stream_state_path = stream_dir / "stream_state.json"
                    playback_gate_file = stream_dir / "playback_gate.json"
                    playback_gate_file.unlink(missing_ok=True)
                    live_recording_finished_file = stream_dir / "recording_finished.json"
                    live_recording_finished_file.unlink(missing_ok=True)
                if use_warm_recorder:
                    warm_recorder_request_id = f"{int(recording_started_at * 1000)}_{os.getpid()}"
                    request_warm_recording_start(
                        request_id=warm_recorder_request_id,
                        recording_name=requested_recording_name,
                        output_dir=args.recording_dir,
                        fps=args.record_fps,
                    )
                    log("检测到外部待命录制器，直接复用常驻订阅者开始录制。")
                else:
                    if args.reuse_camera:
                        log("未检测到可用的待命录制器，回退为新建录制订阅者。")
                    recorder_process = start_process(
                        [
                            args.ros_python,
                            RECORDER_SCRIPT,
                            "--output-dir",
                            args.recording_dir,
                            "--fps",
                            str(args.record_fps),
                            "--topic",
                            args.record_topic,
                            "--cleanup-delay",
                            "0",
                            "--recording-name",
                            requested_recording_name,
                        ],
                        needs_ros_env=True,
                        env=env,
                        output_path=pipeline_log_dir / "recorder.log",
                    )
                recording_stage_started_at = time.perf_counter()
                capture_announced = False
                log(f"正在等待首帧，图像话题为 {args.record_topic}。按一次 Ctrl+C 可结束录制。")
                try:
                    while True:
                        if not capture_announced:
                            if use_warm_recorder:
                                state = load_warm_recorder_state()
                                state_request_id = str(state.get("request_id") or "")
                                frame_count = state.get("frame_count")
                                status = str(state.get("status", "")).strip().lower()
                                if state_request_id == warm_recorder_request_id and isinstance(frame_count, int) and frame_count > 0:
                                    capture_announced = True
                                    capture_started_at = time.perf_counter()
                                    log("开始录制。")
                                elif state_request_id == warm_recorder_request_id and status == "failed":
                                    raise RuntimeError(str(state.get("error") or "待命录制器录制失败"))
                            else:
                                progress = find_recording_progress(args.recording_dir, started_after=recording_started_at)
                                if progress is not None:
                                    progress_name = str(progress.get("recording_name") or "")
                                    if progress_name:
                                        recorded_session_name = progress_name
                                    capture_announced = True
                                    capture_started_at = time.perf_counter()
                                    log("开始录制。")
                        if capture_announced and recorded_session_name is not None:
                            ensure_stream_sender_processes(recorded_session_name)
                            start_live_converter_if_needed(recorded_session_name)
                            maybe_start_stream_output()
                        if use_warm_recorder:
                            state = load_warm_recorder_state()
                            state_request_id = str(state.get("request_id") or "")
                            status = str(state.get("status", "")).strip().lower()
                            if state_request_id == warm_recorder_request_id and status == "failed":
                                raise RuntimeError(str(state.get("error") or "待命录制器录制失败"))
                        else:
                            recorder_exit = recorder_process.poll()
                            if recorder_exit is not None:
                                break
                        time.sleep(0.1)
                except KeyboardInterrupt:
                    log("收到 Ctrl+C，正在结束录制。")
                    if use_warm_recorder:
                        if warm_recorder_request_id is None:
                            raise RuntimeError("Warm recorder request id is missing.")
                        request_warm_recording_stop(request_id=warm_recorder_request_id)
                        recording_session = wait_for_warm_recording_state(
                            request_id=warm_recorder_request_id,
                            acceptable_statuses={"finished"},
                            timeout=60.0,
                        )
                        recorder_exit = 0
                    else:
                        stop_process(
                            recorder_process,
                            name="录制进程",
                            interrupt_timeout=60.0,
                            terminate_timeout=10.0,
                            announce=False,
                        )
                        recorder_exit = recorder_process.returncode or 0

                if use_warm_recorder:
                    if not isinstance(recording_session, dict):
                        if warm_recorder_request_id is None:
                            raise RuntimeError("Warm recorder request id is missing.")
                        recording_session = wait_for_warm_recording_state(
                            request_id=warm_recorder_request_id,
                            acceptable_statuses={"finished"},
                            timeout=60.0,
                        )
                    recorder_exit = 0
                else:
                    try:
                        recording_session = find_latest_recording_session(args.recording_dir, started_after=recording_started_at)
                    except FileNotFoundError:
                        try:
                            recording_session = find_latest_recording_frames(args.recording_dir, started_after=recording_started_at)
                        except FileNotFoundError:
                            recording_session = None

                if not use_warm_recorder and recorder_exit not in {0, -signal.SIGINT, 128 + signal.SIGINT}:
                    session_frames_dir = None
                    if isinstance(recording_session, dict):
                        session_frames_dir = Path(str(recording_session.get("frames_dir", ""))).resolve()
                    if session_frames_dir and session_frames_dir.exists():
                        log(
                            f"录制进程退出码为 {recorder_exit}，"
                            "但帧目录已经成功落盘，继续执行后续步骤。"
                        )
                    else:
                        raise RuntimeError(f"image_to_video_recoder.py exited with code {recorder_exit}")

                if not isinstance(recording_session, dict):
                    raise FileNotFoundError(f"No usable recording session found under {args.recording_dir}")

                if use_warm_recorder:
                    manifest_path = recording_session.get("manifest_path")
                    if isinstance(manifest_path, str) and manifest_path:
                        manifest_file = Path(manifest_path).resolve()
                        if manifest_file.exists():
                            try:
                                payload = json.loads(manifest_file.read_text(encoding="utf-8"))
                            except (OSError, json.JSONDecodeError):
                                payload = None
                            if isinstance(payload, dict):
                                recording_session = payload
                                recording_session["manifest_path"] = str(manifest_file)
                if (
                    not capture_announced
                    and isinstance(recording_session.get("frame_count"), int)
                    and int(recording_session["frame_count"]) > 0
                ):
                    capture_announced = True
                    capture_started_at = time.perf_counter()
                    log("开始录制。")
                if recorded_session_name is not None:
                    ensure_stream_sender_processes(recorded_session_name)

                recorded_frames_dir = Path(str(recording_session.get("frames_dir", ""))).resolve()
                if not recorded_frames_dir.exists():
                    raise FileNotFoundError(f"Recorded frames directory does not exist: {recorded_frames_dir}")
                recorded_session_name = str(recording_session.get("recording_name") or recorded_frames_dir.parent.name)
                ensure_stream_sender_processes(recorded_session_name)
                capture_fps = recording_session.get("capture_fps")
                if isinstance(capture_fps, (int, float)) and float(capture_fps) > 0.0:
                    recorded_source_fps = float(capture_fps)

                recording_elapsed = format_duration(time.perf_counter() - recording_stage_started_at)
                frame_count = recording_session.get("frame_count")
                wait_for_first_frame = None
                if capture_started_at is not None:
                    wait_for_first_frame = max(0.0, capture_started_at - recording_stage_started_at)
                actual_capture_seconds = None
                first_frame_time = recording_session.get("first_frame_time")
                last_frame_time = recording_session.get("last_frame_time")
                if isinstance(first_frame_time, (int, float)) and isinstance(last_frame_time, (int, float)):
                    actual_capture_seconds = max(0.0, float(last_frame_time) - float(first_frame_time))
                elif (
                    isinstance(frame_count, int)
                    and frame_count > 1
                    and recorded_source_fps is not None
                    and recorded_source_fps > 0.0
                ):
                    actual_capture_seconds = max(0.0, (frame_count - 1) / recorded_source_fps)

                summary = f"结束录制，录制阶段总耗时 {recording_elapsed}。"
                if isinstance(frame_count, int) and frame_count >= 0:
                    summary = f"结束录制，共保存 {frame_count} 帧，录制阶段总耗时 {recording_elapsed}。"
                details: list[str] = []
                if wait_for_first_frame is not None:
                    details.append(f"等待首帧 {format_duration(wait_for_first_frame)}")
                if actual_capture_seconds is not None:
                    details.append(f"实际录制 {format_duration(actual_capture_seconds)}")
                if details:
                    summary = summary[:-1] + " " + "，".join(details) + "。"
                if recorded_source_fps is not None:
                    summary = summary[:-1] + f" 实测输入帧率约为 {recorded_source_fps:.3f} fps。"
                log(summary)
                recorded_duration_seconds = actual_capture_seconds
                if live_recording_finished_file is not None:
                    write_json_atomic(
                        live_recording_finished_file,
                        {
                            "recording_name": recorded_session_name,
                            "frames_dir": str(recorded_frames_dir),
                            "frame_count": frame_count,
                            "capture_fps": recorded_source_fps,
                            "record_finished_at": recording_session.get("record_finished_at"),
                            "written_at": time.time(),
                        },
                    )
        finally:
            if camera_process is not None and recorded_frames_dir is None:
                stop_process(camera_process, name="摄像头", announce=False)

        if recorded_video is None and recorded_frames_dir is None:
            raise RuntimeError("No input video or recorded frames are available for conversion.")

        if camera_process is not None:
            camera_shutdown_thread = threading.Thread(
                target=stop_process,
                kwargs={
                    "process": camera_process,
                    "name": "摄像头",
                    "announce": False,
                },
                daemon=True,
            )
            camera_shutdown_thread.start()
            camera_process = None

        source_name = recorded_video.stem if recorded_video is not None else (recorded_session_name or recorded_frames_dir.parent.name)
        if action_out_dir is None:
            action_out_dir = args.action_out_root / source_name
            action_out_dir.mkdir(parents=True, exist_ok=True)
        if stream_output_requested:
            ensure_stream_sender_processes(source_name)

        requested_command_fps = args.fps if args.fps is not None else args.extract_fps
        target_command_fps = requested_command_fps
        if recorded_source_fps is not None and target_command_fps is not None and target_command_fps > recorded_source_fps:
            log(
                f"请求 fps={target_command_fps:.3f} 超过录制实测帧率 {recorded_source_fps:.3f}，"
                f"已自动下调为 {recorded_source_fps:.3f}。"
            )
            target_command_fps = recorded_source_fps

        if args.dry_run_send:
            log("当前为 dry-run 模式：只校验动作 JSON，不会真正发布 ROS2 消息。")
        stream_output_enabled = stream_output_requested

        command_fps = float(target_command_fps or 2.0)
        step_count: int | None = None
        try:
            if converter_process is not None and live_processing_enabled:
                maybe_start_stream_output()
                if stream_output_enabled and output_started_at is None and stream_state_path is not None:
                    buffered_state = wait_for_stream_buffer(
                        stream_state_path,
                        producer=converter_process,
                        min_steps=max(1, int(live_initial_buffer_steps or 1)),
                    )
                    state_command_fps = buffered_state.get("command_fps")
                    if isinstance(state_command_fps, (int, float)) and float(state_command_fps) > 0.0:
                        command_fps = float(state_command_fps)
                    written_step_count = buffered_state.get("written_step_count")
                    if isinstance(written_step_count, int) and written_step_count >= 0:
                        buffered_step_count = written_step_count
                    ensure_stream_sender_processes(source_name)
                    release_playback_gate()
                    output_started_at = time.perf_counter()
                    if isinstance(buffered_step_count, int) and buffered_step_count > 0:
                        log(
                            f"开始输出。已缓冲 {buffered_step_count} 步，目标节奏为 {command_fps:.3f} 条/秒，"
                            f"播放倍速为 {args.speed:.3f}x。"
                        )
                    else:
                        log(f"开始输出。目标节奏为 {command_fps:.3f} 条/秒，播放倍速为 {args.speed:.3f}x。")
                wait_started_process(
                    converter_process,
                    name="转换进程",
                    log_tail_path=pipeline_log_dir / "converter.log",
                )
            else:
                converter_command = build_converter_command(
                    source_name=source_name,
                    live_watch=False,
                    target_fps=target_command_fps,
                )
                conversion_started_at = time.perf_counter()
                log("开始转换。")
                if stream_output_enabled:
                    converter_process = start_process(
                        converter_command,
                        env=env,
                        output_path=pipeline_log_dir / "converter.log",
                    )
                    effective_stream_buffer_seconds, auto_buffer = resolve_stream_buffer_seconds(
                        requested_buffer_seconds=args.stream_buffer_seconds,
                        recorded_duration_seconds=recorded_duration_seconds,
                    )
                    initial_buffer_steps = max(1, math.ceil(command_fps * effective_stream_buffer_seconds))
                    if auto_buffer:
                        log(
                            f"流式输出缓冲时长自动设为实际录制时长的 10%："
                            f"{effective_stream_buffer_seconds:.3f} 秒。"
                        )
                    else:
                        log(f"流式输出缓冲时长为 {effective_stream_buffer_seconds:.3f} 秒。")
                    buffered_state = wait_for_stream_buffer(
                        stream_state_path,
                        producer=converter_process,
                        min_steps=initial_buffer_steps,
                    )
                    state_command_fps = buffered_state.get("command_fps")
                    if isinstance(state_command_fps, (int, float)) and float(state_command_fps) > 0.0:
                        command_fps = float(state_command_fps)
                    written_step_count = buffered_state.get("written_step_count")
                    if isinstance(written_step_count, int) and written_step_count >= 0:
                        buffered_step_count = written_step_count
                    ensure_stream_sender_processes(source_name)
                    release_playback_gate()
                    output_started_at = time.perf_counter()
                    if isinstance(buffered_step_count, int) and buffered_step_count > 0:
                        log(
                            f"开始输出。已缓冲 {buffered_step_count} 步，目标节奏为 {command_fps:.3f} 条/秒，"
                            f"播放倍速为 {args.speed:.3f}x。"
                        )
                    else:
                        log(f"开始输出。目标节奏为 {command_fps:.3f} 条/秒，播放倍速为 {args.speed:.3f}x。")

                    wait_started_process(
                        converter_process,
                        name="转换进程",
                        log_tail_path=pipeline_log_dir / "converter.log",
                    )
                else:
                    run_checked(
                        converter_command,
                        env=env,
                        output_path=pipeline_log_dir / "converter.log",
                    )

            conversion_report = load_conversion_report(action_out_dir / "video_pipeline_report.json")
            conversion_summary = f"结束转换，耗时 {format_duration(time.perf_counter() - float(conversion_started_at or time.perf_counter()))}。"
            analyzed_frames = conversion_report.get("frame_count")
            source_frames = conversion_report.get("source_frame_count")
            dropped_live_frames = conversion_report.get("dropped_live_frame_count")
            effective_sample_fps = conversion_report.get("effective_sample_fps")
            inference_execution = conversion_report.get("inference_execution")
            details: list[str] = []
            if isinstance(analyzed_frames, int) and analyzed_frames >= 0:
                if isinstance(source_frames, int) and source_frames >= 0:
                    details.append(f"实际分析 {analyzed_frames}/{source_frames} 帧")
                else:
                    details.append(f"实际分析 {analyzed_frames} 帧")
            if isinstance(dropped_live_frames, int) and dropped_live_frames > 0:
                details.append(f"实时丢弃过期动作帧 {dropped_live_frames} 帧")
            if isinstance(effective_sample_fps, float):
                details.append(f"分析帧率 {effective_sample_fps:.3f} fps")
            if isinstance(inference_execution, str) and inference_execution:
                details.append(f"推理执行方式 {inference_execution}")
            if (
                isinstance(effective_sample_fps, float)
                and recorded_source_fps is not None
                and recorded_source_fps > 0.0
                and effective_sample_fps < recorded_source_fps
            ):
                details.append(f"按 {effective_sample_fps:.3f}/{recorded_source_fps:.3f} fps 抽样")
            if details:
                conversion_summary = conversion_summary[:-1] + " " + "，".join(details) + "。"
            log(conversion_summary)

            robot_json = action_out_dir / f"{source_name}_robot_commands.json"
            if not robot_json.exists():
                raise FileNotFoundError(f"Expected robot command file not found: {robot_json}")
            robot_motion_metadata = load_robot_motion_metadata(robot_json)
            command_fps = float(
                robot_motion_metadata.get("command_fps")
                or command_fps
                or 2.0
            )
            raw_step_count = robot_motion_metadata.get("step_count")
            if isinstance(raw_step_count, int):
                step_count = raw_step_count

            if not stream_output_enabled:
                output_started_at = time.perf_counter()
                if isinstance(step_count, int):
                    log(
                        f"开始输出。当前动作共 {step_count} 步，节奏为 {command_fps:.3f} 条/秒，"
                        f"播放倍速为 {args.speed:.3f}x。"
                    )
                else:
                    log(f"开始输出。当前动作节奏为 {command_fps:.3f} 条/秒，播放倍速为 {args.speed:.3f}x。")

                if args.wing_publish_count > 0:
                    wing_command = [
                        args.ros_python,
                        SEND_SCRIPT,
                        "--json-file",
                        robot_json,
                        "--mode",
                        "wing",
                        "--topic",
                        args.wing_topic,
                        "--publish-count",
                        str(args.wing_publish_count),
                        "--publish-interval",
                        str(args.publish_interval),
                        "--stepwise",
                        "--fps",
                        str(command_fps),
                        "--speed",
                        str(args.speed),
                        "--parent-launch-monotonic",
                        str(time.monotonic()),
                        "--quiet",
                    ]
                    append_send_diagnostics(wing_command)
                    if args.dry_run_send:
                        wing_command.append("--dry-run")
                    wing_process = start_process(
                        wing_command,
                        needs_ros_env=send_needs_ros_env,
                        env=env,
                        output_path=pipeline_log_dir / "wing_send.log",
                        display_output=args.show_send_logs,
                    )

                if args.neck_publish_count > 0:
                    neck_command = [
                        args.ros_python,
                        SEND_SCRIPT,
                        "--json-file",
                        robot_json,
                        "--mode",
                        "neck",
                        "--topic",
                        args.neck_topic,
                        "--publish-count",
                        str(args.neck_publish_count),
                        "--publish-interval",
                        str(args.publish_interval),
                        "--speed",
                        str(args.speed),
                        "--parent-launch-monotonic",
                        str(time.monotonic()),
                        "--quiet",
                    ]
                    append_send_diagnostics(neck_command)
                    if args.neck_step_interval is not None:
                        neck_command.extend(["--step-interval", str(args.neck_step_interval)])
                    else:
                        neck_command.extend(["--fps", str(command_fps)])
                    if args.dry_run_send:
                        neck_command.append("--dry-run")
                    neck_process = start_process(
                        neck_command,
                        needs_ros_env=send_needs_ros_env,
                        env=env,
                        output_path=pipeline_log_dir / "neck_send.log",
                        display_output=args.show_send_logs,
                    )

            if wing_process is not None:
                wait_started_process(
                    wing_process,
                    name="输出进程（翅膀）",
                    log_tail_path=pipeline_log_dir / "wing_send.log",
                )
            if neck_process is not None:
                wait_started_process(
                    neck_process,
                    name="输出进程（头部）",
                    log_tail_path=pipeline_log_dir / "neck_send.log",
                )
            if output_daemon_request_id is not None and output_daemon_status_file is not None:
                try:
                    log("正在等待常驻输出守护进程完成。")
                    wait_for_output_daemon_status(
                        request_id=output_daemon_request_id,
                        status_file=output_daemon_status_file,
                        acceptable_statuses={"finished"},
                        timeout=None,
                    )
                except Exception as exc:
                    log(f"常驻输出守护进程失败，回退为独立输出进程：{exc}")
                    use_output_daemon = False
                    start_legacy_stream_sender_processes()
                    if wing_process is not None:
                        wait_started_process(
                            wing_process,
                            name="输出进程（翅膀）",
                            log_tail_path=pipeline_log_dir / "wing_send.log",
                        )
                    if neck_process is not None:
                        wait_started_process(
                            neck_process,
                            name="输出进程（头部）",
                            log_tail_path=pipeline_log_dir / "neck_send.log",
                        )
        finally:
            stop_process(converter_process, name="转换进程", announce=False)
            stop_process(wing_process, name="输出进程（翅膀）", announce=False)
            stop_process(neck_process, name="输出进程（头部）", announce=False)
            if latency_monitor_stop is not None:
                latency_monitor_stop.set()
            if latency_monitor_thread is not None:
                latency_monitor_thread.join(timeout=1.0)

        if stream_output_enabled:
            log_playback_stall_summary(stream_dir / "wing_playback_state.json", label="翅膀输出")
            log_playback_stall_summary(stream_dir / "neck_playback_state.json", label="头部输出")
        if camera_shutdown_thread is not None:
            camera_shutdown_thread.join()
        if output_started_at is not None:
            log(f"结束输出，耗时 {format_duration(time.perf_counter() - output_started_at)}。")
        elif args.wing_publish_count > 0 or args.neck_publish_count > 0:
            log("未执行输出。")
        log(f"全部完成，总耗时 {format_duration(time.perf_counter() - pipeline_started_at)}。")
        if recorded_video is not None:
            log(f"输入视频：{recorded_video}")
        else:
            log(f"输入帧目录：{recorded_frames_dir}")
        log(f"动作输出目录：{action_out_dir}")
        log(f"机器人动作文件：{robot_json}")
        log(f"详细子进程日志目录：{pipeline_log_dir}")
        return 0
    except Exception:
        if output_daemon_request_id is not None:
            cancel_output_daemon_request(cancel_file=output_daemon_cancel_file)
        if warm_recorder_request_id is not None and recorded_frames_dir is None:
            try:
                request_warm_recording_stop(request_id=warm_recorder_request_id)
                wait_for_warm_recording_state(
                    request_id=warm_recorder_request_id,
                    acceptable_statuses={"finished"},
                    timeout=10.0,
                )
            except Exception:
                pass
        if camera_process is not None:
            stop_process(camera_process, name="摄像头", announce=False)
        if camera_shutdown_thread is not None:
            camera_shutdown_thread.join()
        log(f"video2act 流水线失败，已运行 {format_duration(time.perf_counter() - pipeline_started_at)}。")
        log(f"详细子进程日志目录：{pipeline_log_dir}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
