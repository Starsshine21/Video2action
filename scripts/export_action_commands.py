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
    parser = argparse.ArgumentParser(description="Export pet trajectories to AI_action2_FV action command channels.")
    parser.add_argument("--input", type=Path, required=True, help="Input trajectory or BADJA annotation path.")
    parser.add_argument(
        "--input-type",
        choices=["json", "badja", "digidogs", "3ddogs", "mvsydog-bvh", "liftpose3d"],
        default="json",
        help="Input format.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write command exports.")
    parser.add_argument("--fps", type=float, help="Override fps for BADJA input.")
    parser.add_argument("--name", help="Override sequence name.")
    parser.add_argument("--image-dir", type=Path, help="Optional image directory for 3DDogs optical input.")
    parser.add_argument(
        "--mapping-strategy",
        choices=["direct", "stable", "playful"],
        default="direct",
        help="Mapping strategy to use for look/wave generation.",
    )
    parser.add_argument(
        "--no-navigation",
        action="store_true",
        help="Do not emit the navigation line; the first line becomes empty.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_type == "badja":
        sequence = load_badja_sequence(args.input, fps=args.fps or 10.0, name=args.name or args.input.stem)
    elif args.input_type == "digidogs":
        sequence = load_digidogs_sequence(args.input, fps=args.fps or 15.0, name=args.name or args.input.stem)
    elif args.input_type == "3ddogs":
        sequence = load_3ddogs_optical_sequence(
            args.input,
            image_dir=args.image_dir,
            fps=args.fps,
            name=args.name or args.input.stem,
        )
    elif args.input_type == "mvsydog-bvh":
        sequence = load_mvsydog_bvh_sequence(
            args.input,
            fps=args.fps,
            name=args.name or args.input.stem,
        )
    elif args.input_type == "liftpose3d":
        sequence = load_liftpose3d_sequence(
            args.input,
            fps=args.fps,
            name=args.name or args.input.stem,
        )
    else:
        sequence = json.loads(args.input.read_text(encoding="utf-8"))
        if args.name:
            sequence["name"] = args.name

    mapper = ActionCommandMapper(
        ActionCommandMapperConfig(
            mapping_strategy=args.mapping_strategy,
            emit_navigation=not args.no_navigation,
        )
    )
    exported = mapper.export_sequence(sequence)
    prefix = sequence.get("name", args.input.stem)
    json_path = args.out_dir / f"{prefix}_action_commands.json"
    txt_path = args.out_dir / f"{prefix}_action_channels.txt"
    json_path.write_text(json.dumps(exported, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    txt_path.write_text(exported["parser_ready_text"], encoding="utf-8")
    print(f"Saved {json_path}")
    print(f"Saved {txt_path}")


if __name__ == "__main__":
    main()
