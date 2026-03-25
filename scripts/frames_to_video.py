#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper.video import frames_to_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a directory of image frames into a video."
    )
    parser.add_argument("--frames-dir", type=Path, required=True, help="Directory containing image frames.")
    parser.add_argument("--output", type=Path, required=True, help="Output video path.")
    parser.add_argument("--fps", type=float, default=30.0, help="Input frame rate used for the video.")
    parser.add_argument(
        "--slow-factor",
        type=float,
        default=1.0,
        help="Playback time stretch factor. 2.0 means 0.5x speed.",
    )
    parser.add_argument(
        "--pattern",
        help="Optional glob pattern under --frames-dir, e.g. 'img_*.tiff' or 'frame_*.png'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = frames_to_video(
        args.frames_dir,
        args.output,
        fps=args.fps,
        slow_factor=args.slow_factor,
        pattern=args.pattern,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
