from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BADJA_INDEX_TO_NAME = {
    8: "right_shoulder",
    9: "right_elbow",
    10: "right_front_paw",
    12: "left_shoulder",
    13: "left_elbow",
    14: "left_front_paw",
    15: "neck",
    18: "right_hip",
    19: "right_knee",
    20: "right_back_paw",
    22: "left_hip",
    23: "left_knee",
    24: "left_back_paw",
    25: "root_tail",
    28: "tail_mid",
    31: "tail_tip",
    32: "chin",
    33: "nose",
    35: "right_ear",
    36: "left_ear",
}


def load_badja_sequence(
    path: str | Path,
    *,
    fps: float = 15.0,
    name: str | None = None,
) -> dict[str, Any]:
    source = Path(path)
    annotations = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(annotations, list) or not annotations:
        raise ValueError("BADJA annotation file must contain a non-empty list.")

    frames: list[dict[str, Any]] = []
    for index, annotation in enumerate(annotations):
        joints = annotation.get("joints")
        visibility = annotation.get("visibility")
        if not isinstance(joints, list) or not isinstance(visibility, list):
            raise ValueError("BADJA annotation item is missing joints or visibility.")

        keypoints: dict[str, list[float]] = {}
        for joint_index, canonical_name in BADJA_INDEX_TO_NAME.items():
            if joint_index >= len(joints) or joint_index >= len(visibility):
                continue
            if not visibility[joint_index]:
                continue
            x, y = joints[joint_index]
            keypoints[canonical_name] = [float(x), float(y), 1.0]

        frames.append(
            {
                "t": round(index / fps, 6),
                "keypoints": keypoints,
                "source_image_path": annotation.get("image_path"),
                "source_segmentation_path": annotation.get("segmentation_path"),
            }
        )

    return {
        "name": name or source.stem,
        "schema": "generic",
        "source_dataset": "BADJA",
        "fps": fps,
        "frames": frames,
    }
