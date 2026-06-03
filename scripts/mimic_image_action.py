#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mimic_image_actions_common import (
    build_runtime_config,
    build_sender_commands,
    build_summary,
    default_single_output_dir,
    estimate_playback_seconds,
    export_images_to_robot_commands,
    publish_robot_commands,
    add_common_mapping_args,
    add_common_send_args,
    validate_common_args,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Imitate a single human image, export the current robot command, and optionally publish it to ROS2."
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Input human image path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Directory for generated command files. Defaults to outputs/mimic_image/<image_stem>.",
    )
    add_common_mapping_args(parser)
    add_common_send_args(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_common_args(args)

    image_path = args.image.resolve()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")
    if not image_path.is_file():
        raise SystemExit(f"Expected an image file, got: {image_path}")

    source_name = args.name or image_path.stem
    out_dir = (args.out_dir or default_single_output_dir(image_path)).resolve()
    runtime = build_runtime_config(args)

    result = export_images_to_robot_commands(
        image_paths=[image_path],
        source_name=source_name,
        out_dir=out_dir,
        fps=float(args.fps),
        mapping_strategy=args.mapping_strategy,
        runtime=runtime,
    )
    commands = build_sender_commands(
        robot_commands_json=result.robot_commands_json,
        ros_python=str(args.ros_python),
        wing_topic=str(args.wing_topic),
        neck_topic=str(args.neck_topic),
        fps=float(args.fps),
        publish_count=int(args.publish_count),
        publish_interval=float(args.publish_interval),
        speed=float(args.speed),
        neck_step_interval=args.neck_step_interval,
        wait_for_subscriber_timeout=float(args.wait_for_subscriber_timeout),
        require_subscriber=(not bool(args.allow_no_subscriber)),
        post_publish_spin_seconds=float(args.post_publish_spin_seconds),
        print_payload=bool(args.print_payload),
        quiet=bool(args.quiet),
    )

    if not args.no_send:
        eta = estimate_playback_seconds(
            image_count=result.total_frame_count,
            fps=float(args.fps),
            speed=float(args.speed),
            publish_count=int(args.publish_count),
        )
        print(f"[2/2] Publishing {result.total_frame_count} step(s). Estimated playback time: {eta:.1f}s", flush=True)
        publish_robot_commands(commands)

    summary = build_summary(
        result=result,
        commands=commands,
        sent=(not args.no_send),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
