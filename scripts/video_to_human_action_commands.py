#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import time

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper import ActionCommandMapper, ActionCommandMapperConfig
from soulin_mapper.human import (
    HumanPoseRuntimeConfig,
    HumanPoseRuntimeError,
    PersistentHumanPoseRunner,
    _fill_missing_frames_across_chunks,
    ensure_human_mediapipe_ready,
    human_inference_daemon_available,
    human_inference_daemon_capacity,
    iter_human_mediapipe_frame_batches_from_paths,
)
from soulin_mapper.video import collect_frame_paths, extract_frames, write_extraction_report


FRAME_FILENAME_RE = re.compile(r"frame_\d+_(\d{8}_\d{6}_\d{6})\.(?:jpg|jpeg|png)$", re.IGNORECASE)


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


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def build_stream_state(
    *,
    mapper: ActionCommandMapper,
    prefix: str,
    command_fps: float,
    status: str,
    written_step_count: int,
    extraction: dict,
    error: str | None = None,
    output_dir: Path | None = None,
) -> dict:
    state = {
        "status": status,
        "source_name": prefix,
        "command_fps": round(float(command_fps), 6),
        "step_interval_seconds": round(1.0 / max(float(command_fps), 1e-6), 6),
        "mapping_strategy": mapper.config.mapping_strategy,
        "preserve_frame_steps": mapper.config.preserve_frame_steps,
        "written_step_count": int(written_step_count),
        "wing_name": "actions_1",
        "wing_priority": mapper.config.robot_wing_priority,
        "neck_priority": mapper.config.robot_neck_priority,
        "selected_frame_count": int(extraction.get("frame_count", 0) or 0),
        "source_frame_count": int(extraction.get("source_frame_count", extraction.get("frame_count", 0)) or 0),
        "dropped_live_frame_count": int(extraction.get("dropped_live_frame_count", 0) or 0),
    }
    effective_sample_fps = extraction.get("effective_sample_fps")
    if isinstance(effective_sample_fps, (int, float)):
        state["effective_sample_fps"] = float(effective_sample_fps)
    if output_dir is not None:
        state["output_dir"] = str(output_dir)
    if error:
        state["error"] = error
    return state


def parse_frame_timestamp(path: Path) -> float:
    match = FRAME_FILENAME_RE.fullmatch(path.name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S_%f").timestamp()
        except ValueError:
            pass
    try:
        return path.stat().st_mtime
    except OSError:
        return time.time()


def parse_frame_capture_metadata(path: Path) -> dict[str, float | str | None]:
    metadata_path = path.with_suffix(path.suffix + ".json")
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = None
        if isinstance(metadata, dict):
            value = metadata.get("capture_timestamp")
            if isinstance(value, (int, float)):
                return {
                    "capture_timestamp": float(value),
                    "capture_timestamp_source": str(metadata.get("capture_timestamp_source") or "sidecar"),
                    "frame_saved_at": (
                        float(metadata["saved_at"])
                        if isinstance(metadata.get("saved_at"), (int, float))
                        else None
                    ),
                }
    return {
        "capture_timestamp": parse_frame_timestamp(path),
        "capture_timestamp_source": "filename_or_mtime",
        "frame_saved_at": None,
    }


def frame_file_is_ready(path: Path, *, min_age_seconds: float = 0.05) -> bool:
    try:
        stat = path.stat()
    except OSError:
        return False
    if stat.st_size <= 0:
        return False
    if time.time() - stat.st_mtime < min_age_seconds:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, ValueError, UnidentifiedImageError):
        return False
    return True


def list_frame_paths(frames_dir: Path, *, ready_only: bool = False) -> list[Path]:
    if not frames_dir.exists():
        return []
    return sorted(
        path for path in frames_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        and not path.name.endswith(".tmp")
        and (not ready_only or frame_file_is_ready(path))
    )


def iter_live_selected_frame_batches(
    frames_dir: Path,
    *,
    target_fps: float,
    chunk_size: int,
    finished_file: Path,
    poll_seconds: float,
    drop_stale: bool,
):
    if target_fps <= 0.0:
        raise ValueError("target_fps must be > 0.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0.")
    if poll_seconds <= 0.0:
        raise ValueError("poll_seconds must be > 0.")

    processed_names: set[str] = set()
    pending_selected: list[Path] = []
    source_frame_count = 0
    selected_frame_count = 0
    dropped_selected_count = 0
    sample_interval = 1.0 / float(target_fps)
    next_sample_at: float | None = None

    while True:
        new_frame_seen = False
        new_selected: list[Path] = []
        for frame_path in list_frame_paths(frames_dir, ready_only=False):
            if frame_path.name in processed_names:
                continue
            if not frame_file_is_ready(frame_path):
                continue
            processed_names.add(frame_path.name)
            new_frame_seen = True
            source_frame_count += 1
            frame_timestamp = parse_frame_timestamp(frame_path)
            if next_sample_at is None:
                new_selected.append(frame_path)
                next_sample_at = frame_timestamp + sample_interval
            elif frame_timestamp + 1e-6 >= next_sample_at:
                new_selected.append(frame_path)
                while next_sample_at <= frame_timestamp + 1e-6:
                    next_sample_at += sample_interval

        if drop_stale and len(new_selected) > chunk_size:
            dropped_selected_count += len(new_selected) - chunk_size
            new_selected = new_selected[-chunk_size:]

        for frame_path in new_selected:
            pending_selected.append(frame_path)
            selected_frame_count += 1
            if len(pending_selected) >= chunk_size:
                yield {
                    "frame_paths": list(pending_selected),
                    "source_frame_count": source_frame_count,
                    "selected_frame_count": selected_frame_count,
                    "dropped_selected_count": dropped_selected_count,
                }
                pending_selected.clear()

        if finished_file.exists():
            if pending_selected:
                yield {
                    "frame_paths": list(pending_selected),
                    "source_frame_count": source_frame_count,
                    "selected_frame_count": selected_frame_count,
                    "dropped_selected_count": dropped_selected_count,
                }
                pending_selected.clear()
            elif not new_frame_seen:
                yield {
                    "frame_paths": [],
                    "source_frame_count": source_frame_count,
                    "selected_frame_count": selected_frame_count,
                    "dropped_selected_count": dropped_selected_count,
                }
                break

        time.sleep(poll_seconds)


def infer_live_batch_frames(
    frame_paths: list[Path],
    *,
    fps: float,
    name: str,
    runtime_config: HumanPoseRuntimeConfig,
    start_index: int,
    use_daemon: bool,
    persistent_runner: PersistentHumanPoseRunner | None,
    previous_keypoints: dict[str, dict[str, list[float]]] | None,
) -> tuple[list[dict], dict[str, dict[str, list[float]]] | None, str]:
    if not frame_paths:
        return [], previous_keypoints, ("daemon" if use_daemon else "local")

    inference_started_at = time.time()
    if use_daemon:
        batches = list(
            iter_human_mediapipe_frame_batches_from_paths(
                frame_paths,
                fps=fps,
                name=name,
                config=runtime_config,
                workers=1,
                chunk_size=len(frame_paths),
            )
        )
        frames = batches[0] if batches else []
        execution = "daemon"
    else:
        if persistent_runner is None:
            raise RuntimeError("persistent_runner is required for live local inference")
        frames = persistent_runner.process_chunk(
            frame_paths,
            fps=fps,
            start_index=start_index,
        )
        execution = "local_persistent"
    inference_finished_at = time.time()
    for frame in frames:
        frame["inference_started_at"] = round(inference_started_at, 6)
        frame["inference_finished_at"] = round(inference_finished_at, 6)
        frame["inference_duration_seconds"] = round(max(0.0, inference_finished_at - inference_started_at), 6)

    previous_keypoints = _fill_missing_frames_across_chunks(
        frames,
        previous_keypoints=previous_keypoints,
        carry_forward_missing=runtime_config.carry_forward_missing,
    )
    return frames, previous_keypoints, execution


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
    parser.add_argument(
        "--inference-workers",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="How many worker processes to use for MediaPipe inference.",
    )
    parser.add_argument(
        "--inference-chunk-size",
        type=int,
        default=64,
        help="How many sampled frames each inference worker processes per chunk.",
    )
    parser.add_argument(
        "--human-max-long-side",
        type=int,
        default=512,
        help="Resize frames before MediaPipe inference so the long side does not exceed this value. Use 0 to disable resizing.",
    )
    parser.add_argument(
        "--stream-dir",
        type=Path,
        help="Optional directory for incremental robot step streaming. Writes robot_steps.jsonl and stream_state.json while converting.",
    )
    parser.add_argument(
        "--live-watch",
        action="store_true",
        help="Continuously watch --frames-dir while it is still growing and convert frames incrementally.",
    )
    parser.add_argument(
        "--live-finished-file",
        type=Path,
        help="When using --live-watch, conversion finishes after this file appears and all current frames are consumed.",
    )
    parser.add_argument(
        "--live-poll-seconds",
        type=float,
        default=0.05,
        help="Polling interval used by --live-watch.",
    )
    parser.add_argument(
        "--live-drop-stale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "In --live-watch mode, drop sampled frames that became stale while inference was busy. "
            "This keeps latency bounded at the cost of skipping some motion frames."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.inference_workers <= 0:
        raise SystemExit("--inference-workers must be > 0.")
    if args.inference_chunk_size <= 0:
        raise SystemExit("--inference-chunk-size must be > 0.")
    if args.human_max_long_side < 0:
        raise SystemExit("--human-max-long-side must be >= 0.")
    if args.stream_dir is not None and not args.preserve_frame_steps:
        raise SystemExit("--stream-dir requires --preserve-frame-steps.")
    if args.live_watch and args.video is not None:
        raise SystemExit("--live-watch currently only supports --frames-dir.")
    if args.live_watch and args.live_finished_file is None:
        raise SystemExit("--live-watch requires --live-finished-file.")
    if args.live_poll_seconds <= 0.0:
        raise SystemExit("--live-poll-seconds must be > 0.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / "frames"

    if args.video is not None:
        extraction = extract_frames(args.video, frames_dir, sample_fps=args.extract_fps)
        selected_frame_paths = collect_frame_paths(frames_dir)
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
        source_fps = float(args.source_fps or args.fps or 30.0)
        effective_sample_fps = float(args.extract_fps)
        if args.live_watch:
            selected_frame_paths = []
            source_frame_paths = []
        else:
            source_frame_paths = collect_frame_paths(source_frames_dir)
            effective_sample_fps = min(float(args.extract_fps), source_fps)
            selected_frame_paths = sample_frame_paths(
                source_frame_paths,
                source_fps=source_fps,
                target_fps=effective_sample_fps,
            )
        extraction = {
            "extractor": ("live_existing_frames" if args.live_watch else "existing_frames"),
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

    daemon_capacity = human_inference_daemon_capacity()
    daemon_in_use = bool(daemon_capacity > 0 and (args.live_watch or args.inference_workers <= daemon_capacity))
    if not daemon_in_use and not args.live_watch:
        try:
            ensure_human_mediapipe_ready()
        except HumanPoseRuntimeError as exc:
            raise SystemExit(str(exc)) from exc

    mapper = ActionCommandMapper(
        ActionCommandMapperConfig(
            mapping_strategy=args.mapping_strategy,
            emit_navigation=False,
            preserve_frame_steps=args.preserve_frame_steps,
        )
    )
    runtime_config = HumanPoseRuntimeConfig(
        min_visibility=args.human_min_visibility,
        task_model_path=args.human_model,
        resize_long_side=(None if args.human_max_long_side == 0 else int(args.human_max_long_side)),
    )
    stream_builder = mapper.begin_human_stream(
        source_name=prefix,
        source_schema="human_mediapipe",
        fps=default_fps,
        keypoint_names=None,
    )

    stream_state_path: Path | None = None
    stream_steps_path: Path | None = None
    step_stream = None
    if args.stream_dir is not None:
        args.stream_dir.mkdir(parents=True, exist_ok=True)
        stream_state_path = args.stream_dir / "stream_state.json"
        stream_steps_path = args.stream_dir / "robot_steps.jsonl"
        build_state = build_stream_state(
            mapper=mapper,
            prefix=prefix,
            command_fps=default_fps,
            status="running",
            written_step_count=0,
            extraction=extraction,
            output_dir=args.out_dir,
        )
        write_json_atomic(stream_state_path, build_state)
        step_stream = stream_steps_path.open("w", encoding="utf-8")

    persistent_runner: PersistentHumanPoseRunner | None = None
    previous_keypoints: dict[str, list[float]] | None = None
    live_inference_execution = "daemon" if daemon_in_use else "local"

    def consume_frames(batch: list[dict]) -> None:
        for frame in batch:
            step = stream_builder.consume_frame(frame)
            if step_stream is not None and step is not None:
                source_frame_path = frame.get("source_frame_path")
                capture_metadata: dict[str, float | str | None] = {
                    "capture_timestamp": None,
                    "capture_timestamp_source": "",
                    "frame_saved_at": None,
                }
                if isinstance(source_frame_path, str) and source_frame_path:
                    capture_metadata = parse_frame_capture_metadata(Path(source_frame_path))
                step_written_at = time.time()
                step_stream.write(
                    json.dumps(
                        {
                            "step_index": step.step_index,
                            "timestamp": step.timestamp,
                            "source_frame_path": source_frame_path,
                            "capture_timestamp": (
                                round(float(capture_metadata["capture_timestamp"]), 6)
                                if isinstance(capture_metadata.get("capture_timestamp"), (int, float))
                                else None
                            ),
                            "capture_timestamp_source": str(capture_metadata.get("capture_timestamp_source") or ""),
                            "frame_saved_at": (
                                round(float(capture_metadata["frame_saved_at"]), 6)
                                if isinstance(capture_metadata.get("frame_saved_at"), (int, float))
                                else None
                            ),
                            "inference_started_at": frame.get("inference_started_at"),
                            "inference_finished_at": frame.get("inference_finished_at"),
                            "inference_duration_seconds": frame.get("inference_duration_seconds"),
                            "step_written_at": round(step_written_at, 6),
                            "neck": step.neck,
                            "pose": step.pose,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
        if step_stream is not None:
            step_stream.flush()
        if stream_state_path is not None:
            write_json_atomic(
                stream_state_path,
                build_stream_state(
                    mapper=mapper,
                    prefix=prefix,
                    command_fps=default_fps,
                    status="running",
                    written_step_count=stream_builder.step_count,
                    extraction=extraction,
                    output_dir=args.out_dir,
                ),
            )

    try:
        if args.live_watch:
            if not daemon_in_use:
                persistent_runner = PersistentHumanPoseRunner(runtime_config)
                live_inference_execution = persistent_runner.backend
            selected_processed = 0
            for live_batch in iter_live_selected_frame_batches(
                source_frames_dir,
                target_fps=default_fps,
                chunk_size=args.inference_chunk_size,
                finished_file=args.live_finished_file,
                poll_seconds=args.live_poll_seconds,
                drop_stale=args.live_drop_stale,
            ):
                batch_frame_paths = live_batch["frame_paths"]
                extraction["source_frame_count"] = int(live_batch["source_frame_count"])
                extraction["frame_count"] = int(live_batch["selected_frame_count"])
                extraction["dropped_live_frame_count"] = int(live_batch.get("dropped_selected_count", 0))
                if not batch_frame_paths:
                    if stream_state_path is not None:
                        write_json_atomic(
                            stream_state_path,
                            build_stream_state(
                                mapper=mapper,
                                prefix=prefix,
                                command_fps=default_fps,
                                status="running",
                                written_step_count=stream_builder.step_count,
                                extraction=extraction,
                                output_dir=args.out_dir,
                            ),
                        )
                    continue
                frames, previous_keypoints, live_inference_execution = infer_live_batch_frames(
                    batch_frame_paths,
                    fps=default_fps,
                    name=prefix,
                    runtime_config=runtime_config,
                    start_index=selected_processed,
                    use_daemon=daemon_in_use,
                    persistent_runner=persistent_runner,
                    previous_keypoints=previous_keypoints,
                )
                selected_processed += len(frames)
                consume_frames(frames)
        else:
            for batch in iter_human_mediapipe_frame_batches_from_paths(
                selected_frame_paths,
                fps=default_fps,
                name=prefix,
                config=runtime_config,
                workers=args.inference_workers,
                chunk_size=args.inference_chunk_size,
            ):
                consume_frames(batch)

        sequence = stream_builder.build_sequence()
        exported = stream_builder.finalize()
        sequence_path = args.out_dir / f"{prefix}_sequence.json"
        sequence_path.write_text(json.dumps(sequence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        mapper.write_export(exported, args.out_dir, prefix=prefix)

        extraction["sequence_path"] = str(sequence_path)
        extraction["sequence_frame_count"] = len(sequence["frames"])
        extraction["sequence_fps"] = sequence.get("fps")
        extraction["frame_count_matches_sequence"] = extraction["frame_count"] == len(sequence["frames"])
        extraction["action_channels_path"] = str(args.out_dir / f"{prefix}_action_channels.txt")
        extraction["action_commands_path"] = str(args.out_dir / f"{prefix}_action_commands.json")
        extraction["robot_commands_path"] = str(args.out_dir / f"{prefix}_robot_commands.json")
        extraction["inference_workers"] = int(args.inference_workers)
        extraction["inference_chunk_size"] = int(args.inference_chunk_size)
        extraction["inference_execution"] = (
            live_inference_execution if args.live_watch else ("daemon" if daemon_in_use else "local")
        )

        report_path = args.out_dir / "video_pipeline_report.json"
        write_extraction_report(extraction, report_path)

        if stream_state_path is not None:
            write_json_atomic(
                stream_state_path,
                {
                    **build_stream_state(
                        mapper=mapper,
                        prefix=prefix,
                        command_fps=default_fps,
                        status="finished",
                        written_step_count=stream_builder.step_count,
                        extraction=extraction,
                        output_dir=args.out_dir,
                    ),
                    "step_count": stream_builder.step_count,
                    "report_path": str(report_path),
                    "robot_commands_path": extraction["robot_commands_path"],
                    "sequence_path": str(sequence_path),
                },
            )

    except Exception as exc:
        if stream_state_path is not None:
            write_json_atomic(
                stream_state_path,
                build_stream_state(
                    mapper=mapper,
                    prefix=prefix,
                    command_fps=default_fps,
                    status="failed",
                    written_step_count=stream_builder.step_count,
                    extraction=extraction,
                    error=str(exc),
                    output_dir=args.out_dir,
                ),
            )
        raise
    finally:
        if persistent_runner is not None:
            persistent_runner.close()
        if step_stream is not None:
            step_stream.close()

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
    print(f"Saved {args.out_dir / f'{prefix}_robot_commands.json'}")
    if args.stream_dir is not None:
        print(f"Saved stream state to {args.stream_dir / 'stream_state.json'}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
