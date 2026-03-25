from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _parse_float(value: str) -> float | None:
    text = value.strip()
    if not text or text.lower() == "nan":
        return None
    return float(text)


def _point_from_triplet(values: list[str]) -> tuple[float, float, float, float] | None:
    if len(values) != 3:
        raise ValueError(f"Expected 3 values for a 3D point, got {values!r}")
    parsed = [_parse_float(value) for value in values]
    if any(value is None or math.isnan(value) for value in parsed):
        return None
    x, y, z = parsed
    return (float(x), float(y), float(z), 1.0)


def _pick(markers: dict[str, tuple[float, float, float, float]], *names: str) -> tuple[float, float, float, float] | None:
    for name in names:
        point = markers.get(name)
        if point is not None:
            return point
    return None


def _to_list(point: tuple[float, float, float, float] | None) -> list[float] | None:
    if point is None:
        return None
    return [point[0], point[1], point[2], point[3]]


def _to_canonical_keypoints(markers: dict[str, tuple[float, float, float, float]]) -> dict[str, list[float]]:
    canonical: dict[str, list[float]] = {}
    direct_pairs = {
        # 3DDogs optical markers do not expose a nose tip or ears. We use poll/withers/sacrum
        # as the head/spine anchors so the 3D mapper can still derive coarse look motion.
        "nose": _pick(markers, "poll"),
        "neck": _pick(markers, "withers"),
        "root_tail": _pick(markers, "sacrum"),
        "left_shoulder": _pick(markers, "l_shdr", "l_acro"),
        "right_shoulder": _pick(markers, "r_shdr", "r_acro"),
        "left_elbow": _pick(markers, "l_elb"),
        "right_elbow": _pick(markers, "r_elb"),
        "left_front_paw": _pick(markers, "l_meta_carp"),
        "right_front_paw": _pick(markers, "r_meta_carp"),
        "left_hip": _pick(markers, "l_iliac", "l_grt_trc"),
        "right_hip": _pick(markers, "r_iliac", "r_grt_trc"),
        "left_knee": _pick(markers, "l_stifle"),
        "right_knee": _pick(markers, "r_stifle"),
        "left_back_paw": _pick(markers, "l_meta_tars"),
        "right_back_paw": _pick(markers, "r_meta_tars"),
    }
    for name, point in direct_pairs.items():
        serialized = _to_list(point)
        if serialized is not None:
            canonical[name] = serialized
    return canonical


def _parse_optical_text(text: str) -> tuple[float, list[dict[str, Any]]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 4:
        raise ValueError("3DDogs optical file is too short.")
    if not lines[0].startswith("fps "):
        raise ValueError("3DDogs optical file must start with an fps header.")

    fps = float(lines[0].split()[1])
    header = lines[3].split()
    if len(header) < 4 or header[0] != "frame_num":
        raise ValueError("3DDogs optical file has an unsupported header row.")

    marker_names = header[1:]
    frames: list[dict[str, Any]] = []
    for line in lines[4:]:
        parts = line.split()
        if len(parts) != 1 + 3 * len(marker_names):
            continue
        frame_num = int(parts[0])
        values = parts[1:]
        markers: dict[str, tuple[float, float, float, float]] = {}
        for index, marker_name in enumerate(marker_names):
            point = _point_from_triplet(values[index * 3 : index * 3 + 3])
            if point is not None:
                markers[marker_name] = point
        frames.append(
            {
                "frame_num": frame_num,
                "markers": markers,
                "keypoints": _to_canonical_keypoints(markers),
            }
        )
    if not frames:
        raise ValueError("3DDogs optical file did not yield any usable frames.")
    return fps, frames


def load_3ddogs_optical_sequence(
    optical_path: str | Path,
    *,
    image_dir: str | Path | None = None,
    fps: float | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    source = Path(optical_path)
    parsed_fps, parsed_frames = _parse_optical_text(source.read_text(encoding="utf-8"))
    resolved_fps = float(fps if fps is not None else parsed_fps)
    resolved_name = name or source.stem.removeprefix("optical_sync_align_")
    image_root = Path(image_dir) if image_dir is not None else None

    frames: list[dict[str, Any]] = []
    for index, frame in enumerate(parsed_frames):
        frame_num = int(frame["frame_num"])
        image_path = None
        if image_root is not None:
            candidate = image_root / f"{frame_num + 1:05d}.png"
            if candidate.exists():
                image_path = str(candidate)
        frames.append(
            {
                "t": round(index / resolved_fps, 6),
                "frame_num": frame_num,
                "keypoints": frame["keypoints"],
                "source_image_path": image_path,
            }
        )

    return {
        "name": resolved_name,
        "schema": "generic",
        "source_dataset": "3DDogs",
        "fps": resolved_fps,
        "frames": frames,
    }
