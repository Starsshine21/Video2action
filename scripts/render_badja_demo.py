#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper import SoulinMapper, load_badja_sequence
from soulin_mapper.render import (
    combine_side_by_side,
    load_gif_frames,
    render_pet_skeleton_frames,
    render_soulin_frames,
    write_mp4,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render BADJA pet and Soulin mapping demo videos.")
    parser.add_argument("--badja-json", type=Path, required=True, help="Path to a BADJA joint annotation JSON.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for demo outputs.")
    parser.add_argument("--gif", type=Path, help="Optional BADJA GIF for the pet video panel.")
    parser.add_argument("--fps", type=float, help="Override fps. If omitted, infer from GIF or default to 15.")
    parser.add_argument(
        "--sequence-name",
        help="Override sequence name. Defaults to the BADJA JSON stem.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pet_frames = None
    gif_fps = None
    if args.gif and args.gif.exists():
        pet_frames, gif_fps = load_gif_frames(args.gif)

    fps = args.fps or gif_fps or 15.0
    sequence_name = args.sequence_name or args.badja_json.stem

    pet_sequence = load_badja_sequence(args.badja_json, fps=fps, name=sequence_name)
    mapper = SoulinMapper()
    robot_sequence = mapper.map_sequence(pet_sequence, include_debug=True)

    mapped_path = args.out_dir / f"{sequence_name}_soulin.json"
    mapped_path.write_text(json.dumps(robot_sequence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    skeleton_frames = render_pet_skeleton_frames(pet_sequence, title=f"{sequence_name} BADJA Skeleton")
    robot_frames = render_soulin_frames(robot_sequence, title=f"{sequence_name} -> Soulin")
    skeleton_preview_frames = render_pet_skeleton_frames(pet_sequence, title="", show_caption=True)
    robot_preview_frames = render_soulin_frames(robot_sequence, title="", show_caption=True)

    pet_video_path = args.out_dir / f"{sequence_name}_pet_skeleton.mp4"
    robot_video_path = args.out_dir / f"{sequence_name}_robot.mp4"
    write_mp4(skeleton_frames, pet_video_path, fps=fps)
    write_mp4(robot_frames, robot_video_path, fps=fps)

    if pet_frames:
        pet_panel_frames = pet_frames
        pet_panel_title = f"{sequence_name} BADJA GIF"
        pet_gif_mp4_path = args.out_dir / f"{sequence_name}_pet_video.mp4"
        write_mp4(pet_panel_frames, pet_gif_mp4_path, fps=gif_fps or fps)
    else:
        pet_panel_frames = skeleton_preview_frames
        pet_panel_title = f"{sequence_name} BADJA Skeleton"

    combined_frames = combine_side_by_side(
        pet_panel_frames,
        robot_preview_frames,
        left_title=pet_panel_title,
        right_title="Soulin Mapping",
    )
    side_by_side_path = args.out_dir / f"{sequence_name}_side_by_side.mp4"
    write_mp4(combined_frames, side_by_side_path, fps=gif_fps or fps)

    print(f"Saved mapped trajectory: {mapped_path}")
    print(f"Saved pet skeleton video: {pet_video_path}")
    print(f"Saved robot video: {robot_video_path}")
    if pet_frames:
        print(f"Saved pet GIF video: {pet_gif_mp4_path}")
    print(f"Saved side-by-side video: {side_by_side_path}")


if __name__ == "__main__":
    main()
