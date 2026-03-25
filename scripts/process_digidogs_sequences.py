#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper import ActionCommandMapper, ActionCommandMapperConfig, load_digidogs_sequence
from soulin_mapper.video import frames_to_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate stable and slow command exports for raw DigiDogs sequences."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data",
        help="Root directory containing DigiDogs raw sequence folders and matching JSON files.",
    )
    parser.add_argument(
        "--sequence",
        action="append",
        help="Specific numeric sequence id(s), e.g. 00051. Omit to process all numeric directories in data-root.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=ROOT / "demos",
        help="Root directory for generated demos.",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Only export sequence/json/txt files, do not generate mp4 videos.",
    )
    return parser.parse_args()


def discover_sequences(data_root: Path, requested: list[str] | None) -> list[str]:
    if requested:
        return sorted({value.strip() for value in requested if value.strip()})
    ids: list[str] = []
    for path in sorted(data_root.iterdir()):
        if path.is_dir() and path.name.isdigit() and (data_root / f"{path.name}.json").exists():
            ids.append(path.name)
    return ids


def export_action_files(sequence: dict, out_dir: Path, *, emit_navigation: bool = False) -> tuple[Path, Path]:
    mapper = ActionCommandMapper(
        ActionCommandMapperConfig(
            mapping_strategy="stable",
            emit_navigation=emit_navigation,
        )
    )
    exported = mapper.export_sequence(sequence)
    prefix = sequence["name"]
    json_path = out_dir / f"{prefix}_action_commands.json"
    txt_path = out_dir / f"{prefix}_action_channels.txt"
    json_path.write_text(json.dumps(exported, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    txt_path.write_text(exported["parser_ready_text"], encoding="utf-8")
    return json_path, txt_path


def write_sequence_json(sequence: dict, out_dir: Path) -> Path:
    target = out_dir / f"{sequence['name']}_sequence.json"
    target.write_text(json.dumps(sequence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return target


def make_slow_sequence(sequence: dict) -> dict:
    slow = json.loads(json.dumps(sequence))
    slow["name"] = f"{sequence['name']}_slow"
    slow["fps"] = float(sequence["fps"]) / 2.0
    fps = float(slow["fps"])
    for index, frame in enumerate(slow["frames"]):
        frame["t"] = round(index / fps, 6)
    return slow


def process_sequence(sequence_id: str, data_root: Path, out_root: Path, *, skip_video: bool) -> dict[str, str]:
    source_json = data_root / f"{sequence_id}.json"
    source_dir = data_root / sequence_id

    sequence = load_digidogs_sequence(source_json, name=sequence_id)
    stable_dir = out_root / f"digidogs_{sequence_id}_stable"
    stable_dir.mkdir(parents=True, exist_ok=True)
    stable_seq_path = write_sequence_json(sequence, stable_dir)
    stable_json_path, stable_txt_path = export_action_files(sequence, stable_dir, emit_navigation=False)

    slow_sequence = make_slow_sequence(sequence)
    slow_dir = out_root / f"digidogs_{sequence_id}_stable_slow"
    slow_dir.mkdir(parents=True, exist_ok=True)
    slow_seq_path = write_sequence_json(slow_sequence, slow_dir)
    slow_json_path, slow_txt_path = export_action_files(slow_sequence, slow_dir, emit_navigation=False)

    stable_video_path = stable_dir / f"{sequence_id}_images.mp4"
    slow_video_path = slow_dir / f"{sequence_id}_images_slow.mp4"
    if not skip_video:
        frames_to_video(source_dir / "images", stable_video_path, fps=30.0, slow_factor=1.0, pattern="img_*")
        frames_to_video(source_dir / "images", slow_video_path, fps=30.0, slow_factor=2.0, pattern="img_*")

    return {
        "sequence_id": sequence_id,
        "stable_sequence": str(stable_seq_path),
        "stable_json": str(stable_json_path),
        "stable_txt": str(stable_txt_path),
        "stable_video": str(stable_video_path),
        "slow_sequence": str(slow_seq_path),
        "slow_json": str(slow_json_path),
        "slow_txt": str(slow_txt_path),
        "slow_video": str(slow_video_path),
    }


def main() -> None:
    args = parse_args()
    if shutil.which("ffmpeg") is None and not args.skip_video:
        raise RuntimeError("ffmpeg is required to generate mp4 videos.")

    sequence_ids = discover_sequences(args.data_root, args.sequence)
    if not sequence_ids:
        raise SystemExit("No DigiDogs raw sequences found.")

    results = []
    for sequence_id in sequence_ids:
        results.append(process_sequence(sequence_id, args.data_root, args.out_root, skip_video=args.skip_video))

    print(json.dumps(results, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
