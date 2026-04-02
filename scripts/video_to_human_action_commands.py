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
from soulin_mapper.human import load_human_mediapipe_sequence_from_paths
from soulin_mapper.video import collect_frame_paths, extract_frames, write_extraction_report


def sample_frame_paths(frame_paths: list[Path], *, source_fps: float, target_fps: float) -> list[Path]:
    if target_fps <= 0.0:
        raise ValueError("target_fps must be > 0.")
    if source_fps <= 0.0 or target_fps >= source_fps:
        return list(frame_paths)

    selected: list[Path] = []
    next_index = 0
    total = len(frame_paths)
    step = source_fps / target_fps
    while True:
        index = int(round(next_index))
        if index >= total:
            break
        selected.append(frame_paths[index])
        next_index += step
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a monocular human video into look / waveleft / waveright action channels."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--video", type=Path, help="Input human video path.")
    source_group.add_argument("--frames-dir", type=Path, help="Use an existing frame directory and skip ffmpeg extraction.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write frames and action outputs.")
    parser.add_argument("--fps", type=float, help="Override sequence fps used for pose timestamps.")
    parser.add_argument(
        "--extract-fps",
        type=float,
        default=2.0,
        help="Frame sampling rate used for analysis. When using --frames-dir, this samples the recorded frame sequence.",
    )
    parser.add_argument("--source-fps", type=float, help="Required with --frames-dir when you want sampling to respect the recorded capture fps.")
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
    parser.add_argument(
        "--preserve-frame-steps",
        action="store_true",
        help="Export one robot step per analyzed frame instead of segmenting/merging adjacent frames.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / "frames"
    selected_frame_paths: list[Path] | None = None

    if args.video is not None:
        extraction = extract_frames(args.video, frames_dir, sample_fps=args.extract_fps)
        default_fps = float(
            args.fps
            or extraction.get("effective_sample_fps")
            or extraction.get("extracted_fps")
            or extraction.get("source_fps")
            or 30.0
        )
        prefix = args.name or args.video.stem
    else:
        source_frames_dir = args.frames_dir.resolve()
        source_frame_paths = collect_frame_paths(source_frames_dir)
        source_fps = float(args.source_fps or args.fps or 30.0)
        effective_sample_fps = min(float(args.extract_fps), source_fps)
        selected_frame_paths = sample_frame_paths(
            source_frame_paths,
            source_fps=source_fps,
            target_fps=effective_sample_fps,
        )
        extraction = {
            "extractor": "existing_frames",
            "source_path": str(source_frames_dir),
            "frames_dir": str(source_frames_dir),
            "source_fps": float(source_fps),
            "requested_sample_fps": float(args.extract_fps),
            "effective_sample_fps": float(effective_sample_fps),
            "frame_count": len(selected_frame_paths),
            "frame_paths": [str(path) for path in selected_frame_paths],
            "source_frame_count": len(source_frame_paths),
        }
        default_fps = float(args.fps or effective_sample_fps or source_fps)
        prefix = args.name or source_frames_dir.parent.name

    try:
        ensure_human_mediapipe_ready()
    except HumanPoseRuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    runtime_config = HumanPoseRuntimeConfig(
        min_visibility=args.human_min_visibility,
        task_model_path=args.human_model,
    )
    if selected_frame_paths is None:
        sequence = load_human_mediapipe_sequence(
            frames_dir,
            fps=default_fps,
            name=prefix,
            config=runtime_config,
        )
    else:
        sequence = load_human_mediapipe_sequence_from_paths(
            selected_frame_paths,
            fps=default_fps,
            name=prefix,
            config=runtime_config,
        )
    sequence_path = args.out_dir / f"{prefix}_sequence.json"
    sequence_path.write_text(json.dumps(sequence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    exported = ActionCommandMapper(
        ActionCommandMapperConfig(
            mapping_strategy=args.mapping_strategy,
            emit_navigation=False,
            preserve_frame_steps=args.preserve_frame_steps,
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

    if args.video is not None:
        print(f"Extracted {extraction['frame_count']} frames to {frames_dir}")
    else:
        print(
            f"Selected {extraction['frame_count']}/{extraction['source_frame_count']} frames "
            f"from {args.frames_dir} at {extraction['effective_sample_fps']:.3f} fps"
        )
    print(f"Saved {sequence_path}")
    print(f"Saved {args.out_dir / f'{prefix}_action_channels.txt'}")
    print(f"Saved {args.out_dir / f'{prefix}_action_commands.json'}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
