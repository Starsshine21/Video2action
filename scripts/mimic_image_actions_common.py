#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper import ActionCommandMapper, ActionCommandMapperConfig
from soulin_mapper.human import HumanPoseRuntimeConfig, HumanPoseRuntimeError, PersistentHumanPoseRunner


SEND_SCRIPT = ROOT / "send.py"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class MimicExportResult:
    source_name: str
    image_paths: list[Path]
    output_dir: Path
    action_commands_json: Path
    action_channels_txt: Path
    robot_commands_json: Path
    detected_frame_count: int
    total_frame_count: int


def add_common_mapping_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--name",
        help="Optional export prefix. Defaults to the image stem or folder name.",
    )
    parser.add_argument(
        "--mapping-strategy",
        choices=["direct", "stable", "expressive"],
        default="stable",
        help="Same human mapping strategy used by the current pipeline.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=6.0,
        help="Command fps. In folder mode, one image becomes one step every 1/fps seconds.",
    )
    parser.add_argument(
        "--human-min-visibility",
        type=float,
        default=0.35,
        help="Minimum MediaPipe landmark visibility kept in canonical keypoints.",
    )
    parser.add_argument(
        "--human-model",
        type=Path,
        default=None,
        help="Optional MediaPipe PoseLandmarker .task model path.",
    )
    parser.add_argument(
        "--human-max-long-side",
        type=int,
        default=512,
        help="Resize image before MediaPipe inference. Use 0 to disable resizing.",
    )


def add_common_send_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ros-python",
        default=sys.executable,
        help="Python executable used to run send.py. Override this if ROS2 lives in another env.",
    )
    parser.add_argument(
        "--wing-topic",
        default="/scheduler_json",
        help="ROS2 topic for wing commands.",
    )
    parser.add_argument(
        "--neck-topic",
        default="/cmd_hed",
        help="ROS2 topic for neck commands.",
    )
    parser.add_argument(
        "--publish-count",
        type=int,
        default=1,
        help="How many times to replay the generated image command sequence.",
    )
    parser.add_argument(
        "--publish-interval",
        type=float,
        default=0.5,
        help="Interval in seconds between repeated full publishes.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier passed through to send.py.",
    )
    parser.add_argument(
        "--neck-step-interval",
        type=float,
        help="Optional explicit neck step interval in seconds. Defaults to 1/fps.",
    )
    parser.add_argument(
        "--wait-for-subscriber-timeout",
        type=float,
        default=3.0,
        help="Seconds each sender waits for a ROS subscriber before publishing.",
    )
    parser.add_argument(
        "--allow-no-subscriber",
        action="store_true",
        help="Publish even if no ROS subscriber is visible. By default mimic commands fail instead.",
    )
    parser.add_argument(
        "--post-publish-spin-seconds",
        type=float,
        default=0.1,
        help="Seconds to spin after each publish before printing the post-send subscriber count.",
    )
    parser.add_argument(
        "--print-payload",
        action="store_true",
        help="Print the exact wing/neck ROS payloads sent by send.py.",
    )
    parser.add_argument(
        "--no-send",
        action="store_true",
        help="Only generate command files. Do not publish to ROS2.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Pass --quiet to send.py and suppress sender progress logs.",
    )


def validate_common_args(args: argparse.Namespace) -> None:
    if args.fps <= 0.0:
        raise SystemExit("--fps must be > 0.")
    if args.human_min_visibility < 0.0:
        raise SystemExit("--human-min-visibility must be >= 0.")
    if args.human_max_long_side < 0:
        raise SystemExit("--human-max-long-side must be >= 0.")
    if args.publish_count < 1:
        raise SystemExit("--publish-count must be >= 1.")
    if args.speed <= 0.0:
        raise SystemExit("--speed must be > 0.")
    if args.publish_interval < 0.0:
        raise SystemExit("--publish-interval must be >= 0.")
    if args.neck_step_interval is not None and args.neck_step_interval <= 0.0:
        raise SystemExit("--neck-step-interval must be > 0.")
    if args.wait_for_subscriber_timeout < 0.0:
        raise SystemExit("--wait-for-subscriber-timeout must be >= 0.")
    if args.post_publish_spin_seconds < 0.0:
        raise SystemExit("--post-publish-spin-seconds must be >= 0.")


def default_single_output_dir(image_path: Path) -> Path:
    return ROOT / "outputs" / "mimic_image" / image_path.stem


def default_folder_output_dir(images_dir: Path) -> Path:
    return ROOT / "outputs" / "mimic_image_sequence" / images_dir.name


def collect_image_paths(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {images_dir}")
    if not images_dir.is_dir():
        raise NotADirectoryError(f"Expected a folder of images, got: {images_dir}")
    image_paths = sorted(
        (
            path for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.name.lower(),
    )
    if not image_paths:
        raise FileNotFoundError(f"No supported images found under {images_dir}")
    return image_paths


def build_runtime_config(args: argparse.Namespace) -> HumanPoseRuntimeConfig:
    return HumanPoseRuntimeConfig(
        min_visibility=float(args.human_min_visibility),
        task_model_path=args.human_model,
        resize_long_side=(None if int(args.human_max_long_side) == 0 else int(args.human_max_long_side)),
    )


def export_images_to_robot_commands(
    *,
    image_paths: list[Path],
    source_name: str,
    out_dir: Path,
    fps: float,
    mapping_strategy: str,
    runtime: HumanPoseRuntimeConfig,
) -> MimicExportResult:
    total_images = len(image_paths)
    print(f"[1/2] Running MediaPipe on {total_images} image(s)...", flush=True)

    progress_stride = 1 if total_images <= 20 else 25

    def report_progress(done: int, total: int, frame_path: Path) -> None:
        if done == 1 or done == total or done % progress_stride == 0:
            print(f"[1/2] Processed {done}/{total}: {frame_path.name}", flush=True)

    runner = PersistentHumanPoseRunner(runtime)
    try:
        frames = runner.process_chunk(
            image_paths,
            fps=float(fps),
            start_index=0,
            progress_callback=report_progress,
        )
    finally:
        runner.close()

    detected_frame_count = sum(1 for frame in frames if bool(frame.get("detected")))
    if detected_frame_count <= 0:
        raise HumanPoseRuntimeError("No pose detected in the provided image input.")

    mapper = ActionCommandMapper(
        ActionCommandMapperConfig(
            mapping_strategy=mapping_strategy,
            emit_navigation=False,
            preserve_frame_steps=True,
        )
    )
    sequence = {
        "name": source_name,
        "schema": "human_mediapipe",
        "fps": float(fps),
        "frames": frames,
    }
    exported = mapper.export_sequence(sequence)

    out_dir.mkdir(parents=True, exist_ok=True)
    mapper.write_export(exported, out_dir, prefix=source_name)

    action_commands_json = out_dir / f"{source_name}_action_commands.json"
    action_channels_txt = out_dir / f"{source_name}_action_channels.txt"
    robot_commands_json = out_dir / f"{source_name}_robot_commands.json"
    if not robot_commands_json.exists():
        raise RuntimeError(f"Expected robot command export not written: {robot_commands_json}")

    source_list_path = out_dir / f"{source_name}_source_images.txt"
    source_list_path.write_text(
        "".join(f"{path}\n" for path in image_paths),
        encoding="utf-8",
    )

    print(
        f"[1/2] Export complete. detected={detected_frame_count}/{len(frames)}  robot_json={robot_commands_json}",
        flush=True,
    )

    return MimicExportResult(
        source_name=source_name,
        image_paths=list(image_paths),
        output_dir=out_dir,
        action_commands_json=action_commands_json,
        action_channels_txt=action_channels_txt,
        robot_commands_json=robot_commands_json,
        detected_frame_count=detected_frame_count,
        total_frame_count=len(frames),
    )


def build_sender_commands(
    *,
    robot_commands_json: Path,
    ros_python: str,
    wing_topic: str,
    neck_topic: str,
    fps: float,
    publish_count: int,
    publish_interval: float,
    speed: float,
    neck_step_interval: float | None,
    wait_for_subscriber_timeout: float,
    require_subscriber: bool,
    post_publish_spin_seconds: float,
    print_payload: bool,
    quiet: bool,
) -> dict[str, list[str]]:
    wing_command = [
        str(ros_python),
        str(SEND_SCRIPT),
        "--json-file",
        str(robot_commands_json),
        "--mode",
        "wing",
        "--topic",
        wing_topic,
        "--publish-count",
        str(publish_count),
        "--publish-interval",
        str(publish_interval),
        "--fps",
        str(fps),
        "--speed",
        str(speed),
        "--stepwise",
        "--wait-for-subscriber-timeout",
        str(wait_for_subscriber_timeout),
        "--post-publish-spin-seconds",
        str(post_publish_spin_seconds),
    ]
    neck_command = [
        str(ros_python),
        str(SEND_SCRIPT),
        "--json-file",
        str(robot_commands_json),
        "--mode",
        "neck",
        "--topic",
        neck_topic,
        "--publish-count",
        str(publish_count),
        "--publish-interval",
        str(publish_interval),
        "--speed",
        str(speed),
        "--wait-for-subscriber-timeout",
        str(wait_for_subscriber_timeout),
        "--post-publish-spin-seconds",
        str(post_publish_spin_seconds),
    ]
    if neck_step_interval is not None:
        neck_command.extend(["--step-interval", str(neck_step_interval)])
    else:
        neck_command.extend(["--fps", str(fps)])
    if quiet:
        wing_command.append("--quiet")
        neck_command.append("--quiet")
    if require_subscriber:
        wing_command.append("--require-subscriber")
        neck_command.append("--require-subscriber")
    if print_payload:
        wing_command.append("--print-payload")
        neck_command.append("--print-payload")
    return {
        "wing": wing_command,
        "neck": neck_command,
    }


def command_strings(commands: dict[str, list[str]]) -> dict[str, str]:
    return {name: shlex.join(command) for name, command in commands.items()}


def publish_robot_commands(commands: dict[str, list[str]]) -> None:
    for name, command in commands.items():
        print(f"[2/2] Starting {name} sender: {shlex.join(command)}", flush=True)

    processes = {
        name: subprocess.Popen(command, cwd=ROOT)
        for name, command in commands.items()
    }
    failed_name: str | None = None
    failed_code: int | None = None
    failed_command: list[str] | None = None
    try:
        for name, process in processes.items():
            return_code = process.wait()
            if return_code == 0:
                print(f"[2/2] {name} sender exited successfully.", flush=True)
            else:
                print(f"[2/2] {name} sender failed with exit code {return_code}.", flush=True)
            if return_code != 0 and failed_name is None:
                failed_name = name
                failed_code = return_code
                failed_command = process.args if isinstance(process.args, list) else commands[name]
        if failed_name is not None:
            command_text = shlex.join(failed_command or commands[failed_name])
            raise RuntimeError(f"{failed_name} sender failed with exit code {failed_code or 1}: {command_text}")
    finally:
        if failed_name is not None:
            for name, process in processes.items():
                if process.poll() is None:
                    process.terminate()
            for process in processes.values():
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()


def estimate_playback_seconds(*, image_count: int, fps: float, speed: float, publish_count: int) -> float:
    sequence_duration = float(image_count) / max(float(fps), 1e-6)
    repeated_duration = sequence_duration * max(int(publish_count), 1)
    return repeated_duration / max(float(speed), 1e-6)


def build_summary(
    *,
    result: MimicExportResult,
    commands: dict[str, list[str]],
    sent: bool,
) -> dict[str, object]:
    return {
        "source_name": result.source_name,
        "image_count": result.total_frame_count,
        "detected_frame_count": result.detected_frame_count,
        "output_dir": str(result.output_dir),
        "action_commands_json": str(result.action_commands_json),
        "action_channels_txt": str(result.action_channels_txt),
        "robot_commands_json": str(result.robot_commands_json),
        "source_images": [str(path) for path in result.image_paths],
        "sent": bool(sent),
        "send_commands": command_strings(commands),
    }
