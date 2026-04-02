from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any


Point3 = tuple[float, float, float]
Matrix3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


@dataclass
class _BvhNode:
    name: str
    offset: Point3 = (0.0, 0.0, 0.0)
    channels: list[str] = field(default_factory=list)
    children: list["_BvhNode"] = field(default_factory=list)
    is_end_site: bool = False


def _add3(a: Point3, b: Point3) -> Point3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mat_identity() -> Matrix3:
    return (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def _mat_mul(a: Matrix3, b: Matrix3) -> Matrix3:
    return tuple(
        tuple(sum(a[row][k] * b[k][col] for k in range(3)) for col in range(3))
        for row in range(3)
    )  # type: ignore[return-value]


def _mat_apply(matrix: Matrix3, point: Point3) -> Point3:
    return (
        matrix[0][0] * point[0] + matrix[0][1] * point[1] + matrix[0][2] * point[2],
        matrix[1][0] * point[0] + matrix[1][1] * point[1] + matrix[1][2] * point[2],
        matrix[2][0] * point[0] + matrix[2][1] * point[1] + matrix[2][2] * point[2],
    )


def _rot_x(angle_deg: float) -> Matrix3:
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    return (
        (1.0, 0.0, 0.0),
        (0.0, c, -s),
        (0.0, s, c),
    )


def _rot_y(angle_deg: float) -> Matrix3:
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    return (
        (c, 0.0, s),
        (0.0, 1.0, 0.0),
        (-s, 0.0, c),
    )


def _rot_z(angle_deg: float) -> Matrix3:
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    return (
        (c, -s, 0.0),
        (s, c, 0.0),
        (0.0, 0.0, 1.0),
    )


def _parse_offset(line: str) -> Point3:
    parts = line.split()
    if len(parts) != 4 or parts[0] != "OFFSET":
        raise ValueError(f"Invalid BVH OFFSET line: {line!r}")
    return (float(parts[1]), float(parts[2]), float(parts[3]))


def _parse_channels(line: str) -> list[str]:
    parts = line.split()
    if len(parts) < 3 or parts[0] != "CHANNELS":
        raise ValueError(f"Invalid BVH CHANNELS line: {line!r}")
    count = int(parts[1])
    channels = parts[2 : 2 + count]
    if len(channels) != count:
        raise ValueError(f"BVH CHANNELS count mismatch: {line!r}")
    return channels


def _parse_node(lines: list[str], index: int, *, parent_name: str | None = None) -> tuple[_BvhNode, int]:
    line = lines[index]
    if line.startswith("ROOT "):
        name = line.split(maxsplit=1)[1]
        is_end_site = False
    elif line.startswith("JOINT "):
        name = line.split(maxsplit=1)[1]
        is_end_site = False
    elif line == "End Site":
        name = f"{parent_name or 'End'}_EndSite"
        is_end_site = True
    else:
        raise ValueError(f"Unexpected BVH node line: {line!r}")

    node = _BvhNode(name=name, is_end_site=is_end_site)
    index += 1
    if lines[index] != "{":
        raise ValueError(f"Expected '{{' after BVH node {name!r}.")
    index += 1

    while index < len(lines):
        line = lines[index]
        if line == "}":
            return node, index + 1
        keyword = line.split(maxsplit=1)[0] if line else ""
        if keyword == "OFFSET":
            node.offset = _parse_offset(line)
            index += 1
            continue
        if keyword == "CHANNELS":
            node.channels = _parse_channels(line)
            index += 1
            continue
        if line.startswith("JOINT ") or line == "End Site":
            child, index = _parse_node(lines, index, parent_name=name)
            node.children.append(child)
            continue
        raise ValueError(f"Unexpected BVH hierarchy line: {line!r}")

    raise ValueError(f"BVH node {name!r} was not closed.")


def _count_channels(node: _BvhNode) -> int:
    return len(node.channels) + sum(_count_channels(child) for child in node.children)


def _decode_motion_line(tokens: list[str], *, channel_count: int, root_channel_count: int) -> list[float]:
    values = [float(token) for token in tokens]
    if len(values) == channel_count:
        return values
    if len(values) < channel_count:
        raise ValueError(f"BVH motion line is truncated: expected at least {channel_count} values, got {len(values)}.")

    child_channel_count = channel_count - root_channel_count
    tail_values = len(values) - root_channel_count
    if child_channel_count <= 0 or tail_values % child_channel_count != 0:
        raise ValueError(
            "Unsupported BVH motion layout: extra values do not align to repeated non-root channel blocks."
        )

    repeat_count = tail_values // child_channel_count
    chunks = [
        values[root_channel_count + index * child_channel_count : root_channel_count + (index + 1) * child_channel_count]
        for index in range(repeat_count)
    ]
    reference_chunk = chunks[0]
    if any(chunk != reference_chunk for chunk in chunks[1:]):
        raise ValueError(
            "Unsupported BVH motion layout: repeated non-root channel blocks are not identical."
        )
    return values[:root_channel_count] + reference_chunk


def _parse_bvh(text: str) -> tuple[_BvhNode, int, float, list[list[float]]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 6 or lines[0] != "HIERARCHY":
        raise ValueError("BVH must start with a HIERARCHY section.")
    root, index = _parse_node(lines, 1)
    if lines[index] != "MOTION":
        raise ValueError("BVH is missing the MOTION section.")
    if not lines[index + 1].startswith("Frames:"):
        raise ValueError("BVH MOTION section is missing Frames.")
    if not lines[index + 2].startswith("Frame Time:"):
        raise ValueError("BVH MOTION section is missing Frame Time.")

    frame_count = int(lines[index + 1].split(":", maxsplit=1)[1].strip())
    frame_time = float(lines[index + 2].split(":", maxsplit=1)[1].strip())
    channel_count = _count_channels(root)
    motion_lines = lines[index + 3 : index + 3 + frame_count]
    if len(motion_lines) != frame_count:
        raise ValueError(f"BVH motion data is truncated: expected {frame_count} lines, got {len(motion_lines)}.")

    root_channel_count = len(root.channels)
    frames = [
        _decode_motion_line(line.split(), channel_count=channel_count, root_channel_count=root_channel_count)
        for line in motion_lines
    ]
    return root, frame_count, frame_time, frames


def _frame_positions(root: _BvhNode, frame_values: list[float]) -> dict[str, Point3]:
    values = iter(frame_values)
    positions: dict[str, Point3] = {}

    def visit(node: _BvhNode, parent_position: Point3 | None, parent_rotation: Matrix3 | None) -> None:
        translation = [node.offset[0], node.offset[1], node.offset[2]]
        rotation = _mat_identity()
        for channel in node.channels:
            value = next(values)
            if channel == "Xposition":
                translation[0] += value
            elif channel == "Yposition":
                translation[1] += value
            elif channel == "Zposition":
                translation[2] += value
            elif channel == "Xrotation":
                rotation = _mat_mul(rotation, _rot_x(value))
            elif channel == "Yrotation":
                rotation = _mat_mul(rotation, _rot_y(value))
            elif channel == "Zrotation":
                rotation = _mat_mul(rotation, _rot_z(value))
            else:
                raise ValueError(f"Unsupported BVH channel {channel!r}.")

        local_translation = (translation[0], translation[1], translation[2])
        if parent_position is None or parent_rotation is None:
            global_position = local_translation
            global_rotation = rotation
        else:
            global_position = _add3(parent_position, _mat_apply(parent_rotation, local_translation))
            global_rotation = _mat_mul(parent_rotation, rotation)

        if not node.is_end_site:
            positions[node.name] = global_position
        for child in node.children:
            visit(child, global_position, global_rotation)

    visit(root, None, None)
    return positions


def _serialize(point: Point3 | None) -> list[float] | None:
    if point is None:
        return None
    return [point[0], point[1], point[2], 1.0]


def _midpoint(a: Point3 | None, b: Point3 | None) -> Point3 | None:
    if a is None and b is None:
        return None
    if a is None:
        return b
    if b is None:
        return a
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5)


def _to_canonical_keypoints(joints: dict[str, Point3]) -> dict[str, list[float]]:
    left_ear = _midpoint(joints.get("LeftEarBase"), joints.get("LeftEarTip"))
    right_ear = _midpoint(joints.get("RightEarBase"), joints.get("RightEarTip"))

    canonical: dict[str, list[float]] = {}
    pairs = {
        "neck": joints.get("Neck"),
        "nose": joints.get("Nose"),
        "chin": joints.get("Chin"),
        "left_eye": joints.get("LeftEye"),
        "right_eye": joints.get("RightEye"),
        "left_ear": left_ear,
        "right_ear": right_ear,
        "left_shoulder": joints.get("LeftShoulder"),
        "right_shoulder": joints.get("RightShoulder"),
        "left_elbow": joints.get("LeftForeArm"),
        "right_elbow": joints.get("RightForeArm"),
        "left_front_paw": joints.get("LeftHandSite", joints.get("LeftHand")),
        "right_front_paw": joints.get("RightHandSite", joints.get("RightHand")),
        "left_hip": joints.get("LeftUpLeg"),
        "right_hip": joints.get("RightUpLeg"),
        "left_knee": joints.get("LeftLeg"),
        "right_knee": joints.get("RightLeg"),
        "left_back_paw": joints.get("LeftFootSite", joints.get("LeftFoot")),
        "right_back_paw": joints.get("RightFootSite", joints.get("RightFoot")),
        "root_tail": joints.get("Tail"),
        "tail_mid": joints.get("Tail1"),
        "tail_tip": joints.get("Tail1Site"),
    }
    for name, point in pairs.items():
        serialized = _serialize(point)
        if serialized is not None:
            canonical[name] = serialized
    return canonical


def load_mvsydog_bvh_sequence(
    path: str | Path,
    *,
    fps: float | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    source = Path(path)
    root, frame_count, frame_time, motion_frames = _parse_bvh(source.read_text(encoding="utf-8"))
    resolved_fps = float(fps if fps is not None else 1.0 / max(frame_time, 1e-9))
    resolved_name = name or source.stem

    frames: list[dict[str, Any]] = []
    for index, motion_frame in enumerate(motion_frames):
        joints = _frame_positions(root, motion_frame)
        frames.append(
            {
                "t": round(index / resolved_fps, 6),
                "frame_num": index,
                "keypoints": _to_canonical_keypoints(joints),
            }
        )

    if len(frames) != frame_count:
        raise ValueError(f"BVH frame count mismatch: expected {frame_count}, got {len(frames)}.")

    return {
        "name": resolved_name,
        "schema": "generic",
        "source_dataset": "MV-SyDog",
        "source_format": "bvh",
        "fps": resolved_fps,
        "frames": frames,
    }
