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
DEFAULT_MODEL = ROOT / "models" / "mediapipe" / "pose_landmarker_lite.task"
PIPELINE_LOG_ROOT = ROOT / "logs" / "pipeline"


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
        raise
    finally:
        if output_handle is not None:
            output_handle.close()
    if label and started_at is not None:
        log_stage_end(label, started_at)


def wait_started_process(process: subprocess.Popen[str], *, name: str, started_at: float | None = None) -> None:
    try:
        return_code = process.wait()
    except KeyboardInterrupt:
        stop_process(process, name=name)
        raise
    if return_code != 0:
        if started_at is not None:
            log(f"{name}失败，耗时 {format_duration(time.perf_counter() - started_at)}。")
        raise subprocess.CalledProcessError(return_code, process.args)
    if started_at is not None:
        log_stage_end(name, started_at)


def start_process(
    command: list[str | Path],
    *,
    needs_ros_env: bool = False,
    env: dict[str, str] | None = None,
    output_path: Path | None = None,
) -> subprocess.Popen[str]:
    argv = build_ros_shell(command) if needs_ros_env else [str(command[0]), *[str(part) for part in command[1:]]]
    output_handle = None
    stdout = None
    stderr = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_handle = output_path.open("w", encoding="utf-8")
        stdout = output_handle
        stderr = subprocess.STDOUT
    try:
        return subprocess.Popen(
            argv,
            cwd=ROOT,
            env=env,
            text=True,
            start_new_session=True,
            stdout=stdout,
            stderr=stderr,
        )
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


def load_conversion_report(report_path: Path) -> dict[str, int | float]:
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}

    metadata: dict[str, int | float] = {}
    frame_count = payload.get("frame_count")
    if isinstance(frame_count, int) and frame_count >= 0:
        metadata["frame_count"] = frame_count
    source_frame_count = payload.get("source_frame_count")
    if isinstance(source_frame_count, int) and source_frame_count >= 0:
        metadata["source_frame_count"] = source_frame_count
    effective_sample_fps = payload.get("effective_sample_fps")
    if isinstance(effective_sample_fps, (int, float)) and float(effective_sample_fps) > 0.0:
        metadata["effective_sample_fps"] = float(effective_sample_fps)
    return metadata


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
        "--dry-run-send",
        action="store_true",
        help="Validate send payloads but do not publish to ROS2.",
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
    if args.wing_publish_count < 0:
        raise SystemExit("--wing-publish-count must be >= 0.")
    if args.neck_publish_count < 0:
        raise SystemExit("--neck-publish-count must be >= 0.")

    pipeline_log_dir = make_pipeline_log_dir()
    pipeline_started_at = time.perf_counter()
    log("开始执行 video2act 流水线。")
    try:
        env = dict(os.environ)
        env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        env.setdefault("XDG_CACHE_HOME", "/tmp/.cache")

        camera_process: subprocess.Popen[str] | None = None
        camera_shutdown_thread: threading.Thread | None = None
        recorded_video: Path | None = None
        recorded_frames_dir: Path | None = None
        recorded_session_name: str | None = None
        recorded_source_fps: float | None = None
        recording_session: dict | None = None
        capture_started_at: float | None = None

        try:
            if args.video is not None:
                recorded_video = args.video.resolve()
                if not recorded_video.exists():
                    raise FileNotFoundError(f"Video does not exist: {recorded_video}")
                log(f"跳过相机与录制，直接使用现有视频：{recorded_video}")
            else:
                args.recording_dir.mkdir(parents=True, exist_ok=True)

                log("正在准备摄像头。")
                camera_process = start_process(
                    [CAMERA_SCRIPT, "--foreground"],
                    needs_ros_env=False,
                    env=env,
                    output_path=pipeline_log_dir / "camera.log",
                )
                wait_for_camera_warmup(camera_process, args.camera_warmup, announce=True)
                log("摄像头进程已启动，正在等待图像流。")

                recording_started_at = time.time()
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
                            progress = find_recording_progress(args.recording_dir, started_after=recording_started_at)
                            if progress is not None:
                                capture_announced = True
                                capture_started_at = time.perf_counter()
                                log("开始录制。")
                        recorder_exit = recorder_process.poll()
                        if recorder_exit is not None:
                            break
                        time.sleep(0.1)
                except KeyboardInterrupt:
                    log("收到 Ctrl+C，正在结束录制。")
                    stop_process(
                        recorder_process,
                        name="录制进程",
                        interrupt_timeout=60.0,
                        terminate_timeout=10.0,
                        announce=False,
                    )
                    recorder_exit = recorder_process.returncode or 0

                try:
                    recording_session = find_latest_recording_session(args.recording_dir, started_after=recording_started_at)
                except FileNotFoundError:
                    try:
                        recording_session = find_latest_recording_frames(args.recording_dir, started_after=recording_started_at)
                    except FileNotFoundError:
                        recording_session = None

                if recorder_exit not in {0, -signal.SIGINT, 128 + signal.SIGINT}:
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

                recorded_frames_dir = Path(str(recording_session.get("frames_dir", ""))).resolve()
                if not recorded_frames_dir.exists():
                    raise FileNotFoundError(f"Recorded frames directory does not exist: {recorded_frames_dir}")
                recorded_session_name = str(recording_session.get("recording_name") or recorded_frames_dir.parent.name)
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

        args.action_out_root.mkdir(parents=True, exist_ok=True)
        source_name = recorded_video.stem if recorded_video is not None else (recorded_session_name or recorded_frames_dir.parent.name)
        action_out_dir = args.action_out_root / source_name
        action_out_dir.mkdir(parents=True, exist_ok=True)

        requested_command_fps = args.fps if args.fps is not None else args.extract_fps
        target_command_fps = requested_command_fps
        if recorded_source_fps is not None and target_command_fps is not None and target_command_fps > recorded_source_fps:
            log(
                f"请求 fps={target_command_fps:.3f} 超过录制实测帧率 {recorded_source_fps:.3f}，"
                f"已自动下调为 {recorded_source_fps:.3f}。"
            )
            target_command_fps = recorded_source_fps

        converter_command: list[str | Path] = [
            args.converter_python,
            CONVERTER_SCRIPT,
            "--out-dir",
            action_out_dir,
            "--mapping-strategy",
            args.mapping_strategy,
            "--human-model",
            args.human_model,
            "--preserve-frame-steps",
        ]
        if recorded_video is not None:
            converter_command.extend(["--video", recorded_video])
        else:
            converter_command.extend(["--frames-dir", recorded_frames_dir])
            if recorded_source_fps is not None:
                converter_command.extend(["--source-fps", str(recorded_source_fps)])
        if target_command_fps is not None:
            converter_command.extend(["--extract-fps", str(target_command_fps)])
        convert_started_at = time.perf_counter()
        log("开始转换。")
        run_checked(
            converter_command,
            env=env,
            output_path=pipeline_log_dir / "converter.log",
        )
        conversion_report = load_conversion_report(action_out_dir / "video_pipeline_report.json")
        conversion_summary = f"结束转换，耗时 {format_duration(time.perf_counter() - convert_started_at)}。"
        analyzed_frames = conversion_report.get("frame_count")
        source_frames = conversion_report.get("source_frame_count")
        effective_sample_fps = conversion_report.get("effective_sample_fps")
        details: list[str] = []
        if isinstance(analyzed_frames, int) and analyzed_frames >= 0:
            if isinstance(source_frames, int) and source_frames >= 0:
                details.append(f"实际分析 {analyzed_frames}/{source_frames} 帧")
            else:
                details.append(f"实际分析 {analyzed_frames} 帧")
        if isinstance(effective_sample_fps, float):
            details.append(f"分析帧率 {effective_sample_fps:.3f} fps")
        if details:
            conversion_summary = conversion_summary[:-1] + " " + "，".join(details) + "。"
        log(conversion_summary)

        robot_json = action_out_dir / f"{source_name}_robot_commands.json"
        if not robot_json.exists():
            raise FileNotFoundError(f"Expected robot command file not found: {robot_json}")
        robot_motion_metadata = load_robot_motion_metadata(robot_json)
        command_fps = float(
            robot_motion_metadata.get("command_fps")
            or target_command_fps
            or 2.0
        )
        step_count = robot_motion_metadata.get("step_count")
        if camera_shutdown_thread is not None:
            camera_shutdown_thread.join()

        send_needs_ros_env = not args.dry_run_send
        if args.dry_run_send:
            log("当前为 dry-run 模式：只校验动作 JSON，不会真正发布 ROS2 消息。")

        wing_process: subprocess.Popen[str] | None = None
        neck_process: subprocess.Popen[str] | None = None
        output_started_at = time.perf_counter()
        if isinstance(step_count, int):
            log(f"开始输出。当前动作共 {step_count} 步，节奏为 {command_fps:.3f} 条/秒。")
        else:
            log(f"开始输出。当前动作节奏为 {command_fps:.3f} 条/秒。")
        try:
            if args.wing_publish_count > 0:
                wing_command: list[str | Path] = [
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
                    "--quiet",
                ]
                if args.dry_run_send:
                    wing_command.append("--dry-run")
                wing_process = start_process(
                    wing_command,
                    needs_ros_env=send_needs_ros_env,
                    env=env,
                    output_path=pipeline_log_dir / "wing_send.log",
                )

            if args.neck_publish_count > 0:
                neck_command: list[str | Path] = [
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
                    "--quiet",
                ]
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
                )

            if wing_process is not None:
                wait_started_process(
                    wing_process,
                    name="输出进程（翅膀）",
                )
            if neck_process is not None:
                wait_started_process(
                    neck_process,
                    name="输出进程（头部）",
                )
        finally:
            stop_process(wing_process, name="输出进程（翅膀）", announce=False)
            stop_process(neck_process, name="输出进程（头部）", announce=False)

        log(f"结束输出，耗时 {format_duration(time.perf_counter() - output_started_at)}。")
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
        if camera_process is not None:
            stop_process(camera_process, name="摄像头", announce=False)
        if camera_shutdown_thread is not None:
            camera_shutdown_thread.join()
        log(f"video2act 流水线失败，已运行 {format_duration(time.perf_counter() - pipeline_started_at)}。")
        log(f"详细子进程日志目录：{pipeline_log_dir}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
