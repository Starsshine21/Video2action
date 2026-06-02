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
    load_liftpose3d_sequence,
    load_mvsydog_bvh_sequence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a pet video plus aligned pose annotations into action trajectories."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input pet video path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write trajectory outputs.")
    parser.add_argument(
        "--pose-backend",
        choices=["badja", "digidogs-json", "3ddogs-optical", "mvsydog-bvh", "liftpose3d-json"],
        required=True,
        help="Backend used to load aligned pet pose annotations.",
    )
    parser.add_argument(
        "--traj-fps",
        "--fps",
        dest="traj_fps",
        type=float,
        default=2.0,
        help="Target fps used for output trajectory timing. Also controls trajectory temporal granularity.",
    )
    parser.add_argument("--name", help="Override output prefix.")
    parser.add_argument("--badja-json", type=Path, help="BADJA annotation JSON aligned with the video.")
    parser.add_argument("--pose-json", type=Path, help="DigiDogs 3D sequence JSON aligned with the video.")
    parser.add_argument("--optical-txt", type=Path, help="3DDogs optical txt aligned with the video.")
    parser.add_argument("--bvh", type=Path, help="MV-SyDog BVH aligned with the video.")
    parser.add_argument("--liftpose3d-json", type=Path, help="LiftPose3D 3D sequence JSON/NPZ aligned with the video.")
    parser.add_argument(
        "--mapping-strategy",
        choices=["direct", "stable", "playful"],
        default="stable",
        help="Pet mapping strategy.",
    )
    parser.add_argument(
        "--emit-navigation",
        action="store_true",
        help="Emit navigation in the first line. Default is off.",
    )
    return parser.parse_args()


def _load_sequence(args: argparse.Namespace) -> dict:
    sequence_name = args.name or args.video.stem
    if args.pose_backend == "badja":
        if args.badja_json is None:
            raise SystemExit("--badja-json is required when --pose-backend badja.")
        return load_badja_sequence(args.badja_json, name=sequence_name)
    if args.pose_backend == "digidogs-json":
        if args.pose_json is None:
            raise SystemExit("--pose-json is required when --pose-backend digidogs-json.")
        return load_digidogs_sequence(args.pose_json, name=sequence_name)
    if args.pose_backend == "3ddogs-optical":
        if args.optical_txt is None:
            raise SystemExit("--optical-txt is required when --pose-backend 3ddogs-optical.")
        return load_3ddogs_optical_sequence(args.optical_txt, name=sequence_name)
    if args.pose_backend == "mvsydog-bvh":
        if args.bvh is None:
            raise SystemExit("--bvh is required when --pose-backend mvsydog-bvh.")
        return load_mvsydog_bvh_sequence(args.bvh, name=sequence_name)
    if args.pose_backend == "liftpose3d-json":
        if args.liftpose3d_json is None:
            raise SystemExit("--liftpose3d-json is required when --pose-backend liftpose3d-json.")
        return load_liftpose3d_sequence(args.liftpose3d_json, fps=args.traj_fps, name=sequence_name)
    raise SystemExit(f"Unsupported pose backend: {args.pose_backend}")


def _resample_sequence(sequence: dict, target_fps: float) -> dict:
    frames = sequence.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Input sequence must contain a non-empty frames list.")

    source_fps = float(sequence.get("fps") or target_fps)
    if target_fps <= 0.0:
        raise ValueError("--traj-fps must be positive.")
    if target_fps >= source_fps - 1e-6:
        updated = json.loads(json.dumps(sequence))
        updated["fps"] = source_fps
        return updated

    source_times = [float(frame.get("t", index / source_fps)) for index, frame in enumerate(frames)]
    duration = source_times[-1] if source_times else 0.0
    target_count = max(1, int(round(duration * target_fps)) + 1)

    resampled_frames = []
    source_index = 0
    for target_index in range(target_count):
        target_t = round(target_index / target_fps, 6)
        while (
            source_index + 1 < len(frames)
            and abs(source_times[source_index + 1] - target_t) <= abs(source_times[source_index] - target_t)
        ):
            source_index += 1
        frame_copy = json.loads(json.dumps(frames[source_index]))
        frame_copy["t"] = target_t
        resampled_frames.append(frame_copy)

    updated = json.loads(json.dumps(sequence))
    updated["fps"] = float(target_fps)
    updated["frames"] = resampled_frames
    return updated


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.name or args.video.stem

    loaded = _load_sequence(args)
    source_fps = float(loaded.get("fps") or args.traj_fps)
    sequence = _resample_sequence(loaded, args.traj_fps)

    sequence_path = args.out_dir / f"{prefix}_sequence.json"
    sequence_path.write_text(json.dumps(sequence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    exported = ActionCommandMapper(
        ActionCommandMapperConfig(
            mapping_strategy=args.mapping_strategy,
            emit_navigation=args.emit_navigation,
        )
    ).export_sequence(sequence)
    ActionCommandMapper().write_export(exported, args.out_dir, prefix=prefix)

    report = {
        "source_video_path": str(args.video),
        "pose_backend": args.pose_backend,
        "source_sequence_fps": source_fps,
        "target_traj_fps": float(args.traj_fps),
        "source_frame_count": len(loaded["frames"]),
        "output_frame_count": len(sequence["frames"]),
        "sequence_path": str(sequence_path),
        "action_channels_path": str(args.out_dir / f"{prefix}_action_channels.txt"),
        "action_commands_path": str(args.out_dir / f"{prefix}_action_commands.json"),
    }
    report_path = args.out_dir / "video_pipeline_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print(f"Saved {sequence_path}")
    print(f"Saved {args.out_dir / f'{prefix}_action_channels.txt'}")
    print(f"Saved {args.out_dir / f'{prefix}_action_commands.json'}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
