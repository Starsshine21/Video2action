#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper import export_digidogs_liftpose_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare paired DigiDogs 2D/3D data for LiftPose3D training."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("data"),
        help="Root directory containing raw DigiDogs sequence folders.",
    )
    parser.add_argument(
        "--sequence",
        action="append",
        default=[],
        help="Sequence directory or sequence id under --source-root. Can be passed multiple times.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output .npz path written for LiftPose3D training.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Fallback fps used when MotionSequence.bvh is unavailable.",
    )
    return parser.parse_args()


def _discover_sequences(source_root: Path) -> list[Path]:
    discovered: list[Path] = []
    if not source_root.exists():
        return discovered
    for child in sorted(source_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "2DCoordinates.log").exists() and (child / "3DCoordinates.log").exists():
            discovered.append(child)
    return discovered


def _resolve_sequences(source_root: Path, requested: list[str]) -> list[Path]:
    if not requested:
        return _discover_sequences(source_root)

    resolved: list[Path] = []
    for item in requested:
        candidate = Path(item)
        if not candidate.exists():
            candidate = source_root / item
        if not candidate.exists():
            raise SystemExit(f"Sequence not found: {item}")
        resolved.append(candidate)
    return resolved


def main() -> None:
    args = parse_args()
    sequences = _resolve_sequences(args.source_root, args.sequence)
    if not sequences:
        raise SystemExit("No DigiDogs raw sequences found for LiftPose3D preparation.")

    summary = export_digidogs_liftpose_dataset(sequences, args.output, fps=args.fps)
    print(f"Saved {args.output}")
    print(f"Saved {summary['metadata_path']}")
    print(f"Sequences: {summary['sequence_count']}")
    print(f"Frames: {summary['frame_count']}")


if __name__ == "__main__":
    main()
