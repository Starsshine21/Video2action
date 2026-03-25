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
    SoulinMapper,
    generate_digidogs_3d_demo,
    generate_dog_trot_turn_demo,
    load_digidogs_sequence,
    load_mvsydog_bvh_sequence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Map pet keypoint trajectories to Soulin commands.")
    parser.add_argument("--input", type=Path, help="Path to a pet keypoint trajectory JSON file.")
    parser.add_argument(
        "--input-type",
        choices=["json", "digidogs", "mvsydog-bvh"],
        default="json",
        help="Input format for --input.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to the output Soulin trajectory JSON file.",
    )
    parser.add_argument(
        "--demo",
        choices=["dog_trot_turn", "digidogs_3d"],
        help="Generate and map a built-in demo sequence instead of reading --input.",
    )
    parser.add_argument(
        "--dump-demo-input",
        type=Path,
        help="Optional path to save the synthetic demo input sequence.",
    )
    parser.add_argument(
        "--include-debug",
        action="store_true",
        help="Include intermediate motion features in each output frame.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input and not args.demo:
        raise SystemExit("Provide either --input or --demo.")

    if args.demo == "dog_trot_turn":
        sequence = generate_dog_trot_turn_demo()
    elif args.demo == "digidogs_3d":
        sequence = generate_digidogs_3d_demo()
    elif args.input_type == "digidogs":
        sequence = load_digidogs_sequence(args.input)
    elif args.input_type == "mvsydog-bvh":
        sequence = load_mvsydog_bvh_sequence(args.input)
    else:
        sequence = json.loads(args.input.read_text(encoding="utf-8"))

    if args.demo:
        if args.dump_demo_input:
            args.dump_demo_input.parent.mkdir(parents=True, exist_ok=True)
            args.dump_demo_input.write_text(
                json.dumps(sequence, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )

    mapper = SoulinMapper()
    output = mapper.map_sequence(sequence, include_debug=args.include_debug)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output['frame_count']} frames to {args.output}")


if __name__ == "__main__":
    main()
