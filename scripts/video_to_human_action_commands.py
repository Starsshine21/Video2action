#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper import ActionCommandMapper, ActionCommandMapperConfig, load_human_mediapipe_sequence
from soulin_mapper.human import HumanPoseRuntimeConfig, HumanPoseRuntimeError, ensure_human_mediapipe_ready
from soulin_mapper.video import extract_frames, write_extraction_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a monocular human video into look / waveleft / waveright action channels."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input human video path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write frames and action outputs.")
    parser.add_argument("--fps", type=float, help="Override sequence fps used for pose timestamps.")
    parser.add_argument(
        "--extract-fps",
        type=float,
        default=2.0,
        help="Frame sampling rate used when extracting frames from the source video. Default is 2 fps.",
    )
    parser.add_argument("--name", help="Override output file prefix.")
    parser.add_argument(
        "--mapping-strategy",
        choices=["direct", "stable", "expressive"],
        default="stable",
        help="Human mapping strategy. `stable` is smoother; `expressive` is stronger but still smoothed.",
    )
    parser.add_argument(
        "--human-min-visibility",
        type=float,
        default=0.35,
        help="Minimum MediaPipe landmark visibility kept in the exported human sequence.",
    )
    parser.add_argument(
        "--human-model",
        type=Path,
        default=ROOT / "models" / "mediapipe" / "pose_landmarker_lite.task",
        help="MediaPipe PoseLandmarker .task model path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / "frames"

    extraction = extract_frames(args.video, frames_dir, sample_fps=args.extract_fps)
    default_fps = float(
        args.fps
        or extraction.get("effective_sample_fps")
        or extraction.get("extracted_fps")
        or extraction.get("source_fps")
        or 30.0
    )
    prefix = args.name or args.video.stem

    try:
        ensure_human_mediapipe_ready()
    except HumanPoseRuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    sequence = load_human_mediapipe_sequence(
        frames_dir,
        fps=default_fps,
        name=prefix,
        config=HumanPoseRuntimeConfig(
            min_visibility=args.human_min_visibility,
            task_model_path=args.human_model,
        ),
    )
    sequence_path = args.out_dir / f"{prefix}_sequence.json"
    sequence_path.write_text(json.dumps(sequence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    exported = ActionCommandMapper(
        ActionCommandMapperConfig(
            mapping_strategy=args.mapping_strategy,
            emit_navigation=False,
        )
    ).export_sequence(sequence)
    ActionCommandMapper().write_export(exported, args.out_dir, prefix=prefix)

    extraction["sequence_path"] = str(sequence_path)
    extraction["sequence_frame_count"] = len(sequence["frames"])
    extraction["sequence_fps"] = sequence.get("fps")
    extraction["frame_count_matches_sequence"] = extraction["frame_count"] == len(sequence["frames"])
    extraction["action_channels_path"] = str(args.out_dir / f"{prefix}_action_channels.txt")
    extraction["action_commands_path"] = str(args.out_dir / f"{prefix}_action_commands.json")

    report_path = args.out_dir / "video_pipeline_report.json"
    write_extraction_report(extraction, report_path)

    print(f"Extracted {extraction['frame_count']} frames to {frames_dir}")
    print(f"Saved {sequence_path}")
    print(f"Saved {args.out_dir / f'{prefix}_action_channels.txt'}")
    print(f"Saved {args.out_dir / f'{prefix}_action_commands.json'}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
