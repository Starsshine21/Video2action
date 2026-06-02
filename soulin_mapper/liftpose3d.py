from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .mapper import Keypoint, canonicalize_keypoints


Point2 = tuple[float, float]
Point3 = tuple[float, float, float]

DIGIDOGS_RAW_41_KEYPOINT_NAMES = [
    "SKEL_ROOT",
    "SKEL_Spine_Root",
    "SKEL_Pelvis",
    "SKEL_Spine0",
    "SKEL_Spine1",
    "SKEL_Spine2",
    "SKEL_Spine3",
    "SKEL_Neck0",
    "SKEL_Neck1",
    "SKEL_Neck2",
    "SKEL_Head",
    "SKEL_L_Clavicle",
    "SKEL_L_UpperArm",
    "SKEL_L_Forearm",
    "SKEL_L_Hand",
    "SKEL_L_Finger00",
    "SKEL_L_Finger01",
    "SKEL_R_Clavicle",
    "SKEL_R_UpperArm",
    "SKEL_R_Forearm",
    "SKEL_R_Hand",
    "SKEL_R_Finger00",
    "SKEL_R_Finger01",
    "SKEL_L_Thigh",
    "SKEL_L_Calf",
    "SKEL_L_Foot",
    "SKEL_L_Toe0",
    "SKEL_L_Toe1",
    "SKEL_R_Thigh",
    "SKEL_R_Calf",
    "SKEL_R_Foot",
    "SKEL_R_Toe0",
    "SKEL_R_Toe1",
    "SKEL_TAIL0",
    "SKEL_TAIL1",
    "SKEL_TAIL2",
    "SKEL_TAIL_01",
    "SKEL_TAIL_02",
    "SKEL_TAIL_03",
    "SKEL_TAIL_04",
    "SKEL_TAIL_05",
]

LIFTPOSE3D_DOG_KEYPOINT_NAMES = [
    "neck",
    "nose",
    "left_shoulder",
    "left_elbow",
    "left_front_paw",
    "right_shoulder",
    "right_elbow",
    "right_front_paw",
    "root_tail",
    "left_hip",
    "left_knee",
    "left_back_paw",
    "right_hip",
    "right_knee",
    "right_back_paw",
]

LIFTPOSE3D_DOG_ROOT_NAMES = ["neck", "root_tail"]
LIFTPOSE3D_DOG_TARGET_SETS = {
    "neck": [
        "nose",
        "left_shoulder",
        "left_elbow",
        "left_front_paw",
        "right_shoulder",
        "right_elbow",
        "right_front_paw",
    ],
    "root_tail": [
        "left_hip",
        "left_knee",
        "left_back_paw",
        "right_hip",
        "right_knee",
        "right_back_paw",
    ],
}

_DIGIDOGS_FRAME_HEADER_RE = re.compile(r"^Frame #:\s*(\d+)\s*$")
_DIGIDOGS_2D_LINE_RE = re.compile(
    r'^"(?P<name>[^"]+)"\s*:\s*\[\s*(?P<x>-?\d+(?:\.\d+)?)\s*,\s*(?P<y>-?\d+(?:\.\d+)?)\s*,'
    r"\s*(?P<flag1>True|False)\s*,\s*(?P<flag2>True|False)\s*\],?\s*$"
)


def _guess_raw_fps(directory: Path, fallback: float) -> float:
    motion_path = directory / "MotionSequence.bvh"
    if not motion_path.exists():
        return fallback
    for line in motion_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if stripped.startswith("Frame Time:"):
            match = re.search(r"Frame Time:\s*([0-9.]+)", stripped)
            if match:
                frame_time = float(match.group(1))
                if frame_time > 0.0:
                    return 1.0 / frame_time
    return fallback


def _parse_raw_3d_log(log_path: Path) -> list[list[Point3 | None]]:
    frames: list[list[Point3 | None]] = []
    current: list[Point3 | None] = []
    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _DIGIDOGS_FRAME_HEADER_RE.match(line):
            current = []
            continue
        if line.startswith("-" * 5):
            if current:
                frames.append(current)
            current = []
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            raise ValueError(f"Unexpected DigiDogs raw 3D point line: {raw_line!r}")
        x, y, z = (float(value) for value in parts)
        if x == -1.0 and y == -1.0 and z == -1.0:
            current.append(None)
        else:
            current.append((x, y, z))
    if current:
        frames.append(current)
    if not frames:
        raise ValueError(f"No frames found in DigiDogs 3D log: {log_path}")
    return frames


def _parse_raw_2d_log(log_path: Path) -> list[list[Point2 | None]]:
    frames: list[list[Point2 | None]] = []
    current: list[Point2 | None] = []
    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _DIGIDOGS_FRAME_HEADER_RE.match(line):
            current = []
            continue
        if line.startswith("-" * 5):
            if current:
                frames.append(current)
            current = []
            continue

        match = _DIGIDOGS_2D_LINE_RE.match(line)
        if not match:
            raise ValueError(f"Unexpected DigiDogs raw 2D point line: {raw_line!r}")
        if len(current) >= len(DIGIDOGS_RAW_41_KEYPOINT_NAMES):
            raise ValueError(f"Too many points in DigiDogs raw 2D frame: {log_path}")
        expected_name = DIGIDOGS_RAW_41_KEYPOINT_NAMES[len(current)]
        if match.group("name") != expected_name:
            raise ValueError(
                f"Unexpected DigiDogs raw 2D joint order: expected {expected_name!r}, got {match.group('name')!r}."
            )
        x = float(match.group("x"))
        y = float(match.group("y"))
        if x == -1.0 and y == -1.0:
            current.append(None)
        else:
            current.append((x, y))
    if current:
        frames.append(current)
    if not frames:
        raise ValueError(f"No frames found in DigiDogs 2D log: {log_path}")
    return frames


def _first_valid(points: list[Point2 | Point3 | None], *indices: int) -> Point2 | Point3 | None:
    for index in indices:
        if 0 <= index < len(points):
            point = points[index]
            if point is not None:
                return point
    return None


def _mean_point(*points: Point2 | Point3 | None) -> list[float] | None:
    valid = [point for point in points if point is not None]
    if not valid:
        return None
    dims = len(valid[0])
    return [
        sum(point[axis] for point in valid) / len(valid)
        for axis in range(dims)
    ]


def _select_lateral_axis(a_root: Point3 | None, b_root: Point3 | None, fallback: int = 2) -> int:
    if a_root is None or b_root is None:
        return fallback
    diffs = [abs(a_root[idx] - b_root[idx]) for idx in range(3)]
    best = max(range(3), key=lambda idx: diffs[idx])
    return best if diffs[best] > 1e-6 else fallback


def _ordered_raw_chains(points_3d: list[Point3 | None]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if len(points_3d) < 41:
        raise ValueError("DigiDogs raw lift-pose preparation expects 41 raw joints per frame.")

    front_a = (11, 12, 13, 14, 15, 16)
    front_b = (17, 18, 19, 20, 21, 22)
    hind_a = (23, 24, 25, 26, 27)
    hind_b = (28, 29, 30, 31, 32)

    front_a_root = _mean_point(_first_valid(points_3d, 11), _first_valid(points_3d, 12))
    front_b_root = _mean_point(_first_valid(points_3d, 17), _first_valid(points_3d, 18))
    hind_a_root = _first_valid(points_3d, 23)
    hind_b_root = _first_valid(points_3d, 28)

    front_axis = _select_lateral_axis(front_a_root, front_b_root)
    hind_axis = _select_lateral_axis(hind_a_root, hind_b_root)

    left_front, right_front = (
        (front_a, front_b)
        if front_a_root is not None and front_b_root is not None and front_a_root[front_axis] >= front_b_root[front_axis]
        else (front_b, front_a)
    )
    left_hind, right_hind = (
        (hind_a, hind_b)
        if hind_a_root is not None and hind_b_root is not None and hind_a_root[hind_axis] >= hind_b_root[hind_axis]
        else (hind_b, hind_a)
    )
    return left_front, right_front, left_hind, right_hind


def _assign_point(
    canonical: dict[str, list[float]],
    name: str,
    point: list[float] | Point2 | Point3 | None,
) -> None:
    if point is None:
        return
    values = list(point)
    canonical[name] = values + [1.0]


def _canonical_from_raw_pair(
    points_2d: list[Point2 | None],
    points_3d: list[Point3 | None],
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    left_front, right_front, left_hind, right_hind = _ordered_raw_chains(points_3d)

    canonical_2d: dict[str, list[float]] = {}
    canonical_3d: dict[str, list[float]] = {}

    def assign(name: str, point_2d: list[float] | Point2 | None, point_3d: list[float] | Point3 | None) -> None:
        _assign_point(canonical_2d, name, point_2d)
        _assign_point(canonical_3d, name, point_3d)

    assign("neck", _first_valid(points_2d, 4, 3, 2), _first_valid(points_3d, 4, 3, 2))
    assign(
        "root_tail",
        _mean_point(_first_valid(points_2d, 23), _first_valid(points_2d, 28)),
        _mean_point(_first_valid(points_3d, 23), _first_valid(points_3d, 28)),
    )
    assign(
        "left_shoulder",
        _mean_point(_first_valid(points_2d, left_front[0]), _first_valid(points_2d, left_front[1])),
        _mean_point(_first_valid(points_3d, left_front[0]), _first_valid(points_3d, left_front[1])),
    )
    assign(
        "right_shoulder",
        _mean_point(_first_valid(points_2d, right_front[0]), _first_valid(points_2d, right_front[1])),
        _mean_point(_first_valid(points_3d, right_front[0]), _first_valid(points_3d, right_front[1])),
    )
    assign("left_elbow", _first_valid(points_2d, left_front[2]), _first_valid(points_3d, left_front[2]))
    assign("right_elbow", _first_valid(points_2d, right_front[2]), _first_valid(points_3d, right_front[2]))
    assign(
        "left_front_paw",
        _mean_point(
            _first_valid(points_2d, left_front[3]),
            _first_valid(points_2d, left_front[4]),
            _first_valid(points_2d, left_front[5]),
        ),
        _mean_point(
            _first_valid(points_3d, left_front[3]),
            _first_valid(points_3d, left_front[4]),
            _first_valid(points_3d, left_front[5]),
        ),
    )
    assign(
        "right_front_paw",
        _mean_point(
            _first_valid(points_2d, right_front[3]),
            _first_valid(points_2d, right_front[4]),
            _first_valid(points_2d, right_front[5]),
        ),
        _mean_point(
            _first_valid(points_3d, right_front[3]),
            _first_valid(points_3d, right_front[4]),
            _first_valid(points_3d, right_front[5]),
        ),
    )
    assign("left_hip", _first_valid(points_2d, left_hind[0]), _first_valid(points_3d, left_hind[0]))
    assign("right_hip", _first_valid(points_2d, right_hind[0]), _first_valid(points_3d, right_hind[0]))
    assign("left_knee", _first_valid(points_2d, left_hind[1]), _first_valid(points_3d, left_hind[1]))
    assign("right_knee", _first_valid(points_2d, right_hind[1]), _first_valid(points_3d, right_hind[1]))
    assign(
        "left_back_paw",
        _mean_point(
            _first_valid(points_2d, left_hind[2]),
            _first_valid(points_2d, left_hind[3]),
            _first_valid(points_2d, left_hind[4]),
        ),
        _mean_point(
            _first_valid(points_3d, left_hind[2]),
            _first_valid(points_3d, left_hind[3]),
            _first_valid(points_3d, left_hind[4]),
        ),
    )
    assign(
        "right_back_paw",
        _mean_point(
            _first_valid(points_2d, right_hind[2]),
            _first_valid(points_2d, right_hind[3]),
            _first_valid(points_2d, right_hind[4]),
        ),
        _mean_point(
            _first_valid(points_3d, right_hind[2]),
            _first_valid(points_3d, right_hind[3]),
            _first_valid(points_3d, right_hind[4]),
        ),
    )
    assign("nose", _first_valid(points_2d, 10, 9, 8), _first_valid(points_3d, 10, 9, 8))
    return canonical_2d, canonical_3d


def _load_image_paths(raw_json_path: Path | None, directory: Path) -> list[str]:
    image_paths: list[str] = []
    if raw_json_path is not None and raw_json_path.exists():
        raw_json = json.loads(raw_json_path.read_text(encoding="utf-8"))
        if isinstance(raw_json, dict) and isinstance(raw_json.get("images"), list):
            for image_entry in sorted(raw_json["images"], key=lambda item: item.get("id", 0)):
                filename = image_entry.get("file_name")
                if filename:
                    image_paths.append(str((directory / "images" / filename).resolve()))
    if not image_paths and (directory / "images").exists():
        image_paths = [str(path.resolve()) for path in sorted((directory / "images").glob("*"))]
    return image_paths


def load_digidogs_liftpose_pair(
    source_path: str | Path,
    *,
    fps: float = 30.0,
    name: str | None = None,
) -> dict[str, Any]:
    source = Path(source_path)
    if source.is_dir():
        directory = source
        raw_json_path = source.with_suffix(".json") if source.with_suffix(".json").exists() else None
    else:
        directory = source.with_suffix("")
        raw_json_path = source
    if not directory.exists():
        raise ValueError(f"DigiDogs raw directory not found: {directory}")

    frames_2d = _parse_raw_2d_log(directory / "2DCoordinates.log")
    frames_3d = _parse_raw_3d_log(directory / "3DCoordinates.log")
    if len(frames_2d) != len(frames_3d):
        raise ValueError(
            f"DigiDogs raw 2D/3D frame count mismatch: {len(frames_2d)} vs {len(frames_3d)} for {directory}."
        )

    resolved_fps = _guess_raw_fps(directory, fps)
    resolved_name = name or directory.name
    image_paths = _load_image_paths(raw_json_path, directory)

    frames: list[dict[str, Any]] = []
    for index, (points_2d, points_3d) in enumerate(zip(frames_2d, frames_3d, strict=True)):
        keypoints_2d, keypoints_3d = _canonical_from_raw_pair(points_2d, points_3d)
        frames.append(
            {
                "t": round(index / resolved_fps, 6),
                "keypoints2d": keypoints_2d,
                "keypoints3d": keypoints_3d,
                "source_image_path": image_paths[index] if index < len(image_paths) else None,
            }
        )

    return {
        "name": resolved_name,
        "schema": "liftpose3d_dog",
        "keypoint_names": LIFTPOSE3D_DOG_KEYPOINT_NAMES,
        "source_dataset": "DigiDogs",
        "fps": resolved_fps,
        "frames": frames,
    }


def export_digidogs_liftpose_dataset(
    sequence_sources: list[str | Path],
    output_path: str | Path,
    *,
    fps: float = 30.0,
) -> dict[str, Any]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    positions_2d: list[np.ndarray] = []
    positions_3d: list[np.ndarray] = []
    visibility: list[np.ndarray] = []
    frame_times: list[float] = []
    frame_sequence_ids: list[int] = []
    sequence_names: list[str] = []
    source_paths: list[str] = []

    for sequence_id, source in enumerate(sequence_sources):
        paired = load_digidogs_liftpose_pair(source, fps=fps)
        sequence_names.append(str(paired["name"]))
        source_paths.append(str(Path(source)))
        for frame in paired["frames"]:
            frame_2d = np.full((len(LIFTPOSE3D_DOG_KEYPOINT_NAMES), 2), np.nan, dtype=np.float32)
            frame_3d = np.full((len(LIFTPOSE3D_DOG_KEYPOINT_NAMES), 3), np.nan, dtype=np.float32)
            frame_vis = np.zeros(len(LIFTPOSE3D_DOG_KEYPOINT_NAMES), dtype=np.float32)
            for joint_index, joint_name in enumerate(LIFTPOSE3D_DOG_KEYPOINT_NAMES):
                point_2d = frame["keypoints2d"].get(joint_name)
                point_3d = frame["keypoints3d"].get(joint_name)
                if point_2d is None or point_3d is None:
                    continue
                frame_2d[joint_index] = np.asarray(point_2d[:2], dtype=np.float32)
                frame_3d[joint_index] = np.asarray(point_3d[:3], dtype=np.float32)
                frame_vis[joint_index] = 1.0
            positions_2d.append(frame_2d)
            positions_3d.append(frame_3d)
            visibility.append(frame_vis)
            frame_times.append(float(frame["t"]))
            frame_sequence_ids.append(sequence_id)

    if not positions_2d:
        raise ValueError("No lift-pose frames were collected from the requested DigiDogs sources.")

    np.savez_compressed(
        output,
        positions_2d=np.stack(positions_2d, axis=0),
        positions_3d=np.stack(positions_3d, axis=0),
        visibility=np.stack(visibility, axis=0),
        frame_times=np.asarray(frame_times, dtype=np.float32),
        frame_sequence_ids=np.asarray(frame_sequence_ids, dtype=np.int32),
        joint_names=np.asarray(LIFTPOSE3D_DOG_KEYPOINT_NAMES),
        sequence_names=np.asarray(sequence_names),
    )

    joint_valid_counts = {
        joint_name: int(sum(frame[joint_index] > 0.5 for frame in visibility))
        for joint_index, joint_name in enumerate(LIFTPOSE3D_DOG_KEYPOINT_NAMES)
    }
    metadata = {
        "output_path": str(output),
        "sequence_count": len(sequence_names),
        "frame_count": len(positions_2d),
        "joint_names": LIFTPOSE3D_DOG_KEYPOINT_NAMES,
        "source_paths": source_paths,
        "sequence_names": sequence_names,
        "root_names": LIFTPOSE3D_DOG_ROOT_NAMES,
        "root_indices": [LIFTPOSE3D_DOG_KEYPOINT_NAMES.index(name) for name in LIFTPOSE3D_DOG_ROOT_NAMES],
        "target_sets": LIFTPOSE3D_DOG_TARGET_SETS,
        "joint_valid_counts": joint_valid_counts,
    }
    metadata_path = output.with_suffix(".meta.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    metadata["metadata_path"] = str(metadata_path)
    return metadata


def _serialize_keypoints(keypoints: dict[str, Keypoint]) -> dict[str, list[float]]:
    return {
        name: [point.x, point.y, 0.0 if point.z is None else point.z, point.score]
        for name, point in keypoints.items()
    }


def _resolve_joint_names(raw: dict[str, Any]) -> list[str]:
    names = raw.get("keypoint_names") or raw.get("joint_names")
    if isinstance(names, list) and names:
        return [str(name) for name in names]
    return LIFTPOSE3D_DOG_KEYPOINT_NAMES


def _load_liftpose3d_json(source: Path, *, fps: float | None = None, name: str | None = None) -> dict[str, Any]:
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("LiftPose3D JSON must contain an object with a frames list.")
    frames_raw = raw.get("frames")
    if not isinstance(frames_raw, list) or not frames_raw:
        raise ValueError("LiftPose3D JSON must contain a non-empty frames list.")

    resolved_fps = float(raw.get("fps") or fps or 15.0)
    resolved_name = str(raw.get("name") or name or source.stem)
    joint_names = _resolve_joint_names(raw)
    schema = raw.get("schema")

    frames: list[dict[str, Any]] = []
    for index, frame in enumerate(frames_raw):
        if not isinstance(frame, dict):
            raise ValueError("Each LiftPose3D frame must be a JSON object.")
        raw_keypoints = frame.get("keypoints3d", frame.get("keypoints", frame))
        keypoints = canonicalize_keypoints(raw_keypoints, keypoint_names=joint_names, schema=schema)
        frames.append(
            {
                "t": round(float(frame.get("t", index / resolved_fps)), 6),
                "keypoints": _serialize_keypoints(keypoints),
            }
        )

    return {
        "name": resolved_name,
        "schema": "generic",
        "source_dataset": "LiftPose3D",
        "fps": resolved_fps,
        "frames": frames,
    }


def _load_liftpose3d_npz(source: Path, *, fps: float | None = None, name: str | None = None) -> dict[str, Any]:
    with np.load(source, allow_pickle=False) as raw:
        positions = None
        for key in ("positions_3d", "predictions_3d", "keypoints3d", "keypoints_3d"):
            if key in raw:
                positions = np.asarray(raw[key], dtype=np.float32)
                break
        if positions is None:
            raise ValueError("LiftPose3D NPZ must contain positions_3d or predictions_3d.")
        if positions.ndim != 3 or positions.shape[-1] < 3:
            raise ValueError("LiftPose3D NPZ positions_3d must have shape [frames, joints, 3].")

        if "joint_names" in raw:
            joint_names = [str(item) for item in raw["joint_names"].tolist()]
        else:
            joint_names = LIFTPOSE3D_DOG_KEYPOINT_NAMES

        if "frame_times" in raw and raw["frame_times"].shape[0] == positions.shape[0]:
            frame_times = [float(value) for value in raw["frame_times"].tolist()]
            if len(frame_times) >= 2 and fps is None:
                delta = frame_times[1] - frame_times[0]
                resolved_fps = float(1.0 / delta) if delta > 1e-6 else float(fps or 15.0)
            else:
                resolved_fps = float(fps or 15.0)
        else:
            resolved_fps = float(fps or 15.0)
            frame_times = [index / resolved_fps for index in range(positions.shape[0])]

    frames: list[dict[str, Any]] = []
    for frame_index in range(positions.shape[0]):
        keypoints: dict[str, list[float]] = {}
        for joint_index, joint_name in enumerate(joint_names):
            if joint_index >= positions.shape[1]:
                break
            point = positions[frame_index, joint_index, :3]
            if not np.isfinite(point).all():
                continue
            keypoints[joint_name] = [float(point[0]), float(point[1]), float(point[2]), 1.0]
        frames.append(
            {
                "t": round(frame_times[frame_index], 6),
                "keypoints": _serialize_keypoints(canonicalize_keypoints(keypoints)),
            }
        )

    return {
        "name": name or source.stem,
        "schema": "generic",
        "source_dataset": "LiftPose3D",
        "fps": resolved_fps,
        "frames": frames,
    }


def load_liftpose3d_sequence(
    source_path: str | Path,
    *,
    fps: float | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    source = Path(source_path)
    if source.suffix.lower() == ".npz":
        return _load_liftpose3d_npz(source, fps=fps, name=name)
    return _load_liftpose3d_json(source, fps=fps, name=name)
