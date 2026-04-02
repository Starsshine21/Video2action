from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .schemas import DIGIDOGS_32_KEYPOINT_NAMES, normalize_name


def _parse_point3d(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        x = value.get("x")
        y = value.get("y")
        z = value.get("z")
        score = value.get("score", value.get("confidence", 1.0))
    elif isinstance(value, (list, tuple)) and len(value) >= 4:
        x, y, z, score = value[:4]
    elif isinstance(value, (list, tuple)) and len(value) >= 3:
        x, y, z = value[:3]
        score = 1.0
    else:
        raise ValueError(f"Unsupported DigiDogs point value: {value!r}")
    if x is None or y is None or z is None:
        return None
    if float(score) <= 0.0:
        return None
    return (float(x), float(y), float(z), float(score))


def _midpoint(a: tuple[float, float, float, float] | None, b: tuple[float, float, float, float] | None) -> list[float] | None:
    if a is None and b is None:
        return None
    if a is None:
        return [b[0], b[1], b[2], b[3]]
    if b is None:
        return [a[0], a[1], a[2], a[3]]
    return [
        (a[0] + b[0]) * 0.5,
        (a[1] + b[1]) * 0.5,
        (a[2] + b[2]) * 0.5,
        min(a[3], b[3]),
    ]


def _resolve_named_points(raw_keypoints: Any) -> dict[str, tuple[float, float, float, float]]:
    if isinstance(raw_keypoints, dict):
        items = raw_keypoints.items()
    elif isinstance(raw_keypoints, list):
        items = zip(DIGIDOGS_32_KEYPOINT_NAMES, raw_keypoints, strict=False)
    else:
        raise ValueError("DigiDogs frames must provide keypoints as a dict or ordered list.")

    named: dict[str, tuple[float, float, float, float]] = {}
    for name, value in items:
        point = _parse_point3d(value)
        if point is None:
            continue
        named[normalize_name(str(name))] = point
    return named


def _pick(named: dict[str, tuple[float, float, float, float]], *names: str) -> tuple[float, float, float, float] | None:
    for name in names:
        point = named.get(normalize_name(name))
        if point is not None:
            return point
    return None


def _first_valid(points: list[tuple[float, float, float, float] | None], *indices: int) -> tuple[float, float, float, float] | None:
    for index in indices:
        if 0 <= index < len(points):
            point = points[index]
            if point is not None:
                return point
    return None


def _load_raw_release_frame_points(log_path: Path) -> list[list[tuple[float, float, float, float] | None]]:
    frames: list[list[tuple[float, float, float, float] | None]] = []
    current: list[tuple[float, float, float, float] | None] = []
    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Frame #:"):
            current = []
            continue
        if line.startswith("-" * 5):
            if current:
                frames.append(current)
            current = []
            continue

        coords = [part.strip() for part in line.split(",")]
        if len(coords) != 3:
            raise ValueError(f"Unexpected DigiDogs raw 3D point line: {raw_line!r}")
        x, y, z = (float(value) for value in coords)
        if x == -1.0 and y == -1.0 and z == -1.0:
            current.append(None)
        else:
            current.append((x, y, z, 1.0))
    if current:
        frames.append(current)
    if not frames:
        raise ValueError(f"No frames found in DigiDogs raw 3D log: {log_path}")
    return frames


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


def _select_lateral_axis(
    a_root: tuple[float, float, float, float] | None,
    b_root: tuple[float, float, float, float] | None,
    fallback: int = 2,
) -> int:
    if a_root is None or b_root is None:
        return fallback
    diffs = [abs(a_root[idx] - b_root[idx]) for idx in range(3)]
    best = max(range(3), key=lambda idx: diffs[idx])
    return best if diffs[best] > 1e-6 else fallback


def _ordered_pair_by_axis(
    points: list[tuple[float, float, float, float] | None],
    chain_a: tuple[int, ...],
    chain_b: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    a_root = _first_valid(points, chain_a[0])
    b_root = _first_valid(points, chain_b[0])
    axis = _select_lateral_axis(a_root, b_root)
    if a_root is None or b_root is None:
        return chain_a, chain_b
    return (chain_a, chain_b) if a_root[axis] >= b_root[axis] else (chain_b, chain_a)


def _mean_point(*points: tuple[float, float, float, float] | None) -> list[float] | None:
    valid = [point for point in points if point is not None]
    if not valid:
        return None
    return [
        sum(point[0] for point in valid) / len(valid),
        sum(point[1] for point in valid) / len(valid),
        sum(point[2] for point in valid) / len(valid),
        min(point[3] for point in valid),
    ]


def _canonical_from_raw_41(points: list[tuple[float, float, float, float] | None]) -> dict[str, list[float]]:
    if len(points) < 41:
        raise ValueError("DigiDogs raw release frames must contain 41 points.")

    # Raw DigiDogs 41-point sequences use 11-22 for the two forelimb chains and
    # 23-32 for the hindlimbs. Earlier heuristics inverted these ranges, which
    # caused "sit and raise paw" motions to be read from the hind legs.
    front_a = (11, 12, 13, 14, 15, 16)
    front_b = (17, 18, 19, 20, 21, 22)
    hind_a = (23, 24, 25, 26, 27)
    hind_b = (28, 29, 30, 31, 32)

    def chain_root(*indices: int) -> tuple[float, float, float, float] | None:
        return _mean_point(*(_first_valid(points, index) for index in indices))

    front_a_root = chain_root(11, 12)
    front_b_root = chain_root(17, 18)
    hind_a_root = _first_valid(points, 23)
    hind_b_root = _first_valid(points, 28)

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

    canonical: dict[str, list[float]] = {}

    def assign(name: str, point: tuple[float, float, float, float] | None) -> None:
        if point is not None:
            canonical[name] = [point[0], point[1], point[2], point[3]]

    assign("neck", _first_valid(points, 4, 3, 2))
    assign("root_tail", _mean_point(_first_valid(points, 23), _first_valid(points, 28)))

    assign("left_hip", _first_valid(points, left_hind[0]))
    assign("right_hip", _first_valid(points, right_hind[0]))
    assign("left_knee", _first_valid(points, left_hind[1]))
    assign("right_knee", _first_valid(points, right_hind[1]))
    assign("left_shoulder", _mean_point(_first_valid(points, left_front[0]), _first_valid(points, left_front[1])))
    assign("right_shoulder", _mean_point(_first_valid(points, right_front[0]), _first_valid(points, right_front[1])))
    assign("left_elbow", _first_valid(points, left_front[2]))
    assign("right_elbow", _first_valid(points, right_front[2]))

    left_back_paw = _mean_point(
        _first_valid(points, left_hind[2]),
        _first_valid(points, left_hind[3]),
        _first_valid(points, left_hind[4]),
    )
    right_back_paw = _mean_point(
        _first_valid(points, right_hind[2]),
        _first_valid(points, right_hind[3]),
        _first_valid(points, right_hind[4]),
    )
    left_front_paw = _mean_point(
        _first_valid(points, left_front[3]),
        _first_valid(points, left_front[4]),
        _first_valid(points, left_front[5]),
    )
    right_front_paw = _mean_point(
        _first_valid(points, right_front[3]),
        _first_valid(points, right_front[4]),
        _first_valid(points, right_front[5]),
    )

    if left_back_paw is not None:
        canonical["left_back_paw"] = left_back_paw
    if right_back_paw is not None:
        canonical["right_back_paw"] = right_back_paw
    if left_front_paw is not None:
        canonical["left_front_paw"] = left_front_paw
    if right_front_paw is not None:
        canonical["right_front_paw"] = right_front_paw

    nose = _first_valid(points, 10, 9, 8)
    chin = _first_valid(points, 8, 9, 10)
    left_ear = None
    right_ear = None

    if nose is not None:
        canonical["nose"] = [nose[0], nose[1], nose[2], nose[3]]
    if chin is not None:
        canonical["chin"] = [chin[0], chin[1], chin[2], chin[3]]
    if left_ear is not None:
        canonical["left_ear"] = left_ear
    if right_ear is not None:
        canonical["right_ear"] = right_ear

    return canonical


def _load_digidogs_raw_release(
    raw_json_path: Path | None,
    directory: Path,
    *,
    fps: float = 30.0,
    name: str | None = None,
) -> dict[str, Any]:
    if not directory.exists():
        raise ValueError(f"DigiDogs raw directory not found: {directory}")

    frames_3d = _load_raw_release_frame_points(directory / "3DCoordinates.log")
    fps = _guess_raw_fps(directory, fps)

    image_paths: list[str | None] = []
    if raw_json_path is not None and raw_json_path.exists():
        raw_json = json.loads(raw_json_path.read_text(encoding="utf-8"))
        if isinstance(raw_json, dict) and isinstance(raw_json.get("images"), list):
            for image_entry in sorted(raw_json["images"], key=lambda item: item.get("id", 0)):
                filename = image_entry.get("file_name")
                if filename:
                    image_paths.append(str((directory / "images" / filename).resolve()))
    if not image_paths:
        image_paths = [str(path.resolve()) for path in sorted((directory / "images").glob("*"))]

    frame_count = min(len(frames_3d), len(image_paths) or len(frames_3d))
    sequence_name = name or directory.name
    frames: list[dict[str, Any]] = []
    for index in range(frame_count):
        keypoints = _canonical_from_raw_41(frames_3d[index])
        frames.append(
            {
                "t": round(index / fps, 6),
                "keypoints": keypoints,
                "source_image_path": image_paths[index] if index < len(image_paths) else None,
            }
        )

    return {
        "name": sequence_name,
        "schema": "generic",
        "source_dataset": "DigiDogs",
        "fps": fps,
        "frames": frames,
    }


def _to_canonical_keypoints(named: dict[str, tuple[float, float, float, float]]) -> dict[str, list[float]]:
    canonical: dict[str, list[float]] = {}

    direct_pairs = {
        "neck": _pick(named, "neck"),
        "root_tail": _pick(named, "tailBase"),
        "tail_mid": _pick(named, "tailMid"),
        "tail_tip": _pick(named, "tailEnd"),
        "nose": _pick(named, "nose"),
        "chin": _pick(named, "chin"),
        "left_shoulder": _pick(named, "lShoulder"),
        "right_shoulder": _pick(named, "rShoulder"),
        "left_hip": _pick(named, "lHip"),
        "right_hip": _pick(named, "rHip"),
        "left_knee": _pick(named, "lKnee"),
        "right_knee": _pick(named, "rKnee"),
    }
    for key, point in direct_pairs.items():
        if point is not None:
            canonical[key] = [point[0], point[1], point[2], point[3]]

    left_elbow = _midpoint(_pick(named, "lArm"), _pick(named, "lForearm"))
    right_elbow = _midpoint(_pick(named, "rArm"), _pick(named, "rForearm"))
    left_front_paw = _midpoint(_pick(named, "lWrist"), _pick(named, "lHand"))
    right_front_paw = _midpoint(_pick(named, "rWrist"), _pick(named, "rHand"))
    left_back_paw = _midpoint(_pick(named, "lAnkle"), _pick(named, "lFoot"))
    right_back_paw = _midpoint(_pick(named, "rAnkle"), _pick(named, "rFoot"))
    left_ear = _midpoint(_pick(named, "lEarInner"), _pick(named, "lEarOuter"))
    right_ear = _midpoint(_pick(named, "rEarInner"), _pick(named, "rEarOuter"))

    for key, point in {
        "left_elbow": left_elbow,
        "right_elbow": right_elbow,
        "left_front_paw": left_front_paw,
        "right_front_paw": right_front_paw,
        "left_back_paw": left_back_paw,
        "right_back_paw": right_back_paw,
        "left_ear": left_ear,
        "right_ear": right_ear,
    }.items():
        if point is not None:
            canonical[key] = point

    return canonical


def load_digidogs_sequence(
    path: str | Path,
    *,
    fps: float = 15.0,
    name: str | None = None,
) -> dict[str, Any]:
    source = Path(path)
    if source.is_dir():
        return _load_digidogs_raw_release(None, source, fps=fps, name=name or source.name)

    raw = json.loads(source.read_text(encoding="utf-8"))

    if (
        isinstance(raw, dict)
        and "images" in raw
        and "annotations" in raw
        and "frames" not in raw
    ):
        sibling_dir = source.with_suffix("")
        return _load_digidogs_raw_release(source, sibling_dir, fps=fps, name=name or source.stem)

    if isinstance(raw, dict):
        frames_raw = raw.get("frames")
        if not isinstance(frames_raw, list) or not frames_raw:
            raise ValueError("DigiDogs sequence JSON must contain a non-empty frames list.")
        fps = float(raw.get("fps", fps))
        sequence_name = raw.get("name", name or source.stem)
    elif isinstance(raw, list) and raw:
        frames_raw = raw
        sequence_name = name or source.stem
    else:
        raise ValueError("DigiDogs sequence JSON must be a non-empty list or dict with frames.")

    frames: list[dict[str, Any]] = []
    for index, frame in enumerate(frames_raw):
        if not isinstance(frame, dict):
            raise ValueError("Each DigiDogs frame must be a JSON object.")
        timestamp = float(frame.get("t", index / fps))
        raw_keypoints = frame.get("keypoints3d", frame.get("keypoints", frame))
        named = _resolve_named_points(raw_keypoints)
        keypoints = _to_canonical_keypoints(named)
        frames.append(
            {
                "t": round(timestamp, 6),
                "keypoints": keypoints,
                "source_image_path": frame.get("image_path"),
            }
        )

    return {
        "name": sequence_name,
        "schema": "generic",
        "source_dataset": "DigiDogs",
        "fps": fps,
        "frames": frames,
    }
