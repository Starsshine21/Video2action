#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper import (
    ActionCommandMapper,
    ActionCommandMapperConfig,
    load_3ddogs_optical_sequence,
    load_badja_sequence,
    load_digidogs_sequence,
    load_human_mediapipe_sequence,
    load_liftpose3d_sequence,
    load_mvsydog_bvh_sequence,
)
from soulin_mapper.digidogs_runtime import DigiDogsRuntimeError, ensure_digidogs_ready, preflight_digidogs_release
from soulin_mapper.human import HumanPoseRuntimeConfig, HumanPoseRuntimeError, ensure_human_mediapipe_ready
from soulin_mapper.video import extract_frames, write_extraction_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames from a video/GIF and convert them into robot action trajectories.")
    parser.add_argument("--video", type=Path, required=True, help="Input video or GIF path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write frames and trajectory outputs.")
    parser.add_argument(
        "--extract-fps",
        type=float,
        default=2.0,
        help="Frame sampling rate used when extracting frames from the source video. Default is 2 fps.",
    )
    parser.add_argument(
        "--pose-backend",
        choices=["extract-only", "badja", "digidogs-json", "3ddogs-optical", "mvsydog-bvh", "digidogs-official", "human-mediapipe", "liftpose3d-json"],
        default="extract-only",
        help="How to obtain pose/keypoint trajectories from the extracted frames.",
    )
    parser.add_argument("--fps", type=float, help="Override sequence fps used for pose sequence loading.")
    parser.add_argument("--name", help="Override output sequence name prefix.")
    parser.add_argument("--badja-json", type=Path, help="BADJA annotation JSON aligned with the video.")
    parser.add_argument("--pose-json", type=Path, help="Precomputed 3D pose sequence JSON.")
    parser.add_argument("--optical-txt", type=Path, help="3DDogs optical_sync_align txt aligned with the video.")
    parser.add_argument("--bvh", type=Path, help="MV-SyDog BVH file aligned with the video.")
    parser.add_argument("--liftpose3d-json", type=Path, help="LiftPose3D 3D sequence JSON/NPZ aligned with the video.")
    parser.add_argument(
        "--digidogs-release",
        type=Path,
        default=Path("/tmp/DigiDogs_release"),
        help="Path to the DigiDogs official release checkout.",
    )
    parser.add_argument(
        "--mapping-strategy",
        choices=["direct", "stable", "playful"],
        default="direct",
        help="Mapping strategy used when exporting action channels.",
    )
    parser.add_argument(
        "--no-navigation",
        action="store_true",
        help="Do not emit navigation; the first line in the output will be empty.",
    )
    parser.add_argument(
        "--human-min-visibility",
        type=float,
        default=0.35,
        help="Minimum MediaPipe landmark visibility kept in the human sequence.",
    )
    parser.add_argument(
        "--human-model",
        type=Path,
        help="Optional MediaPipe PoseLandmarker .task model path for the human backend.",
    )
    return parser.parse_args()


def load_sequence_from_backend(args: argparse.Namespace, *, frames_dir: Path, default_fps: float) -> dict | None:
    sequence_name = args.name or args.video.stem
    if args.pose_backend == "extract-only":
        return None
    if args.pose_backend == "badja":
        if args.badja_json is None:
            raise SystemExit("--badja-json is required when --pose-backend badja.")
        return load_badja_sequence(args.badja_json, fps=args.fps or default_fps, name=sequence_name)
    if args.pose_backend == "digidogs-json":
        if args.pose_json is None:
            raise SystemExit("--pose-json is required when --pose-backend digidogs-json.")
        return load_digidogs_sequence(args.pose_json, fps=args.fps or default_fps, name=sequence_name)
    if args.pose_backend == "3ddogs-optical":
        if args.optical_txt is None:
            raise SystemExit("--optical-txt is required when --pose-backend 3ddogs-optical.")
        return load_3ddogs_optical_sequence(args.optical_txt, fps=args.fps or default_fps, name=sequence_name)
    if args.pose_backend == "mvsydog-bvh":
        if args.bvh is None:
            raise SystemExit("--bvh is required when --pose-backend mvsydog-bvh.")
        return load_mvsydog_bvh_sequence(args.bvh, fps=args.fps, name=sequence_name)
    if args.pose_backend == "liftpose3d-json":
        if args.liftpose3d_json is None:
            raise SystemExit("--liftpose3d-json is required when --pose-backend liftpose3d-json.")
        return load_liftpose3d_sequence(args.liftpose3d_json, fps=args.fps or default_fps, name=sequence_name)
    if args.pose_backend == "human-mediapipe":
        try:
            ensure_human_mediapipe_ready()
        except HumanPoseRuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        return load_human_mediapipe_sequence(
            frames_dir,
            fps=args.fps or default_fps,
            name=sequence_name,
            config=HumanPoseRuntimeConfig(
                min_visibility=args.human_min_visibility,
                task_model_path=args.human_model,
            ),
        )

    try:
        ensure_digidogs_ready(args.digidogs_release)
    except DigiDogsRuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    raise SystemExit("DigiDogs official frame inference is not implemented yet in this workspace.")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / "frames"

    extraction = extract_frames(args.video, frames_dir, sample_fps=args.extract_fps)
    if args.pose_backend == "digidogs-official":
        extraction["digidogs_preflight"] = preflight_digidogs_release(args.digidogs_release)
    default_fps = float(
        args.fps
        or extraction.get("effective_sample_fps")
        or extraction.get("extracted_fps")
        or extraction.get("source_fps")
        or 30.0
    )

    sequence = load_sequence_from_backend(args, frames_dir=frames_dir, default_fps=default_fps)
    prefix = args.name or args.video.stem

    if sequence is not None:
        sequence_path = args.out_dir / f"{prefix}_sequence.json"
        sequence_path.write_text(json.dumps(sequence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        extraction["sequence_path"] = str(sequence_path)
        extraction["sequence_frame_count"] = len(sequence["frames"])
        extraction["sequence_fps"] = sequence.get("fps")
        extraction["frame_count_matches_sequence"] = extraction["frame_count"] == len(sequence["frames"])

        exported = ActionCommandMapper(
            ActionCommandMapperConfig(
                mapping_strategy=args.mapping_strategy,
                emit_navigation=not args.no_navigation,
            )
        ).export_sequence(sequence)
        ActionCommandMapper().write_export(exported, args.out_dir, prefix=prefix)
        extraction["action_channels_path"] = str(args.out_dir / f"{prefix}_action_channels.txt")
        extraction["action_commands_path"] = str(args.out_dir / f"{prefix}_action_commands.json")

    report_path = args.out_dir / "video_pipeline_report.json"
    write_extraction_report(extraction, report_path)
    print(f"Extracted {extraction['frame_count']} frames to {frames_dir}")
    print(f"Saved {report_path}")
    if sequence is not None:
        print(f"Saved {args.out_dir / f'{prefix}_action_channels.txt'}")
        print(f"Saved {args.out_dir / f'{prefix}_action_commands.json'}")


if __name__ == "__main__":
    main()
