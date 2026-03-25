from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .schemas import canonical_keypoint_name, names_for_schema

Point = tuple[float, float]
Point3 = tuple[float, float, float]


@dataclass(frozen=True)
class Keypoint:
    x: float
    y: float
    z: float | None = None
    score: float = 1.0


@dataclass
class PoseFeatures:
    timestamp: float
    body_center: Point | None
    body_axis: Point
    body_angle: float
    body_length: float
    head_yaw: float
    head_pitch: float
    head_yaw_rate: float
    forward_speed: float
    turn_rate: float
    gait_energy: float
    fore_asymmetry: float
    is_3d: bool = False
    body_center_3d: Point3 | None = None
    body_axis_3d: Point3 | None = None
    side_axis_3d: Point3 | None = None
    up_axis_3d: Point3 | None = None
    head_pitch_angle: float | None = None
    head_roll: float = 0.0


@dataclass(frozen=True)
class MapperConfig:
    max_neck_yaw: float = 0.8
    max_neck_pitch: float = 0.5
    max_eye_yaw: float = 0.7
    max_eye_pitch: float = 0.45
    max_eye_vergence: float = 0.08
    max_wing_angle: float = 0.9
    max_wheel_speed_rad_s: float = 7.5
    neck_yaw_gain: float = 1.1
    neck_pitch_gain: float = 0.8
    eye_follow_gain: float = 1.05
    eye_pitch_follow_gain: float = 0.9
    eye_saccade_gain: float = 0.04
    eye_vergence_gain: float = 0.12
    forward_gain: float = 0.22
    turn_gain: float = 0.22
    head_turn_drive_gain: float = 0.4
    speed_activity_gain: float = 0.45
    gait_activity_gain: float = 2.8
    wing_activity_gain: float = 0.75
    wing_turn_gain: float = 0.2
    wing_asym_gain: float = 0.18
    wing_rest_angle: float = 0.05
    base_wing_hz: float = 0.8
    activity_wing_hz_gain: float = 1.3
    smoothing_alpha: float = 0.35


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def add(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1])


def sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def scale(point: Point, value: float) -> Point:
    return (point[0] * value, point[1] * value)


def midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)


def midpoint3(a: Point3, b: Point3) -> Point3:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5)


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def dot3(a: Point3, b: Point3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(point: Point) -> float:
    return math.hypot(point[0], point[1])


def norm3(point: Point3) -> float:
    return math.sqrt(dot3(point, point))


def unit(point: Point, fallback: Point = (1.0, 0.0)) -> Point:
    length = norm(point)
    if length < 1e-8:
        return fallback
    return (point[0] / length, point[1] / length)


def unit3(point: Point3, fallback: Point3 = (1.0, 0.0, 0.0)) -> Point3:
    length = norm3(point)
    if length < 1e-8:
        return fallback
    return (point[0] / length, point[1] / length, point[2] / length)


def angle(point: Point) -> float:
    return math.atan2(point[1], point[0])


def add3(a: Point3, b: Point3) -> Point3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub3(a: Point3, b: Point3) -> Point3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale3(point: Point3, value: float) -> Point3:
    return (point[0] * value, point[1] * value, point[2] * value)


def cross3(a: Point3, b: Point3) -> Point3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def signed_angle_about(a: Point3, b: Point3, axis: Point3) -> float:
    cross = cross3(a, b)
    return math.atan2(dot3(cross, axis), dot3(a, b))


def round_floats(mapping: dict[str, Any], digits: int = 6) -> dict[str, Any]:
    rounded: dict[str, Any] = {}
    for key, value in mapping.items():
        if isinstance(value, float):
            rounded[key] = round(value, digits)
        elif isinstance(value, dict):
            rounded[key] = round_floats(value, digits)
        else:
            rounded[key] = value
    return rounded


def parse_keypoint(value: Any) -> Keypoint | None:
    if value is None:
        return None
    if isinstance(value, dict):
        x = value.get("x")
        y = value.get("y")
        z = value.get("z")
        score = value.get("score", value.get("confidence", 1.0))
    elif isinstance(value, (list, tuple)) and len(value) >= 4:
        x = value[0]
        y = value[1]
        z = value[2]
        score = value[3]
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        x = value[0]
        y = value[1]
        z = None
        score = value[2] if len(value) >= 3 else 1.0
    else:
        raise ValueError(f"Unsupported keypoint value: {value!r}")

    if x is None or y is None:
        return None

    kp = Keypoint(
        float(x),
        float(y),
        None if z is None else float(z),
        float(score),
    )
    if kp.score <= 0.0:
        return None
    return kp


def average_points(points: list[Point]) -> Point | None:
    if not points:
        return None
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def average_points3(points: list[Point3]) -> Point3 | None:
    if not points:
        return None
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
        sum(point[2] for point in points) / len(points),
    )


def first_available(*points: Point | None) -> Point | None:
    for point in points:
        if point is not None:
            return point
    return None


def first_available3(*points: Point3 | None) -> Point3 | None:
    for point in points:
        if point is not None:
            return point
    return None


def points_from_keypoints(keypoints: dict[str, Keypoint], *names: str) -> list[Point]:
    return [(keypoints[name].x, keypoints[name].y) for name in names if name in keypoints]


def canonicalize_keypoints(
    raw_keypoints: Any,
    *,
    keypoint_names: list[str] | None = None,
    schema: str | None = None,
) -> dict[str, Keypoint]:
    if isinstance(raw_keypoints, dict):
        items = raw_keypoints.items()
    elif isinstance(raw_keypoints, list):
        names = keypoint_names or names_for_schema(schema)
        if not names:
            raise ValueError("List-based keypoints require keypoint_names or a supported schema.")
        if len(raw_keypoints) > len(names):
            raise ValueError("More keypoint entries than names supplied.")
        items = zip(names, raw_keypoints, strict=False)
    else:
        raise ValueError("Each frame must provide keypoints as a dict or list.")

    canonical: dict[str, Keypoint] = {}
    for item in items:
        if len(item) != 2:
            raise ValueError("Malformed keypoint record.")
        name, value = item
        resolved = canonical_keypoint_name(str(name))
        if resolved is None:
            continue
        point = parse_keypoint(value)
        if point is not None:
            canonical[resolved] = point
    return canonical


def infer_fps(sequence: dict[str, Any]) -> float:
    fps = sequence.get("fps")
    if fps is not None:
        return float(fps)
    frames = sequence.get("frames", [])
    if len(frames) >= 2 and "t" in frames[0] and "t" in frames[1]:
        delta = float(frames[1]["t"]) - float(frames[0]["t"])
        if delta > 1e-6:
            return 1.0 / delta
    return 15.0


class SoulinMapper:
    def __init__(self, config: MapperConfig | None = None):
        self.config = config or MapperConfig()

    def map_sequence(
        self,
        sequence: dict[str, Any],
        *,
        include_debug: bool = False,
    ) -> dict[str, Any]:
        frames = sequence.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError("Input sequence must contain a non-empty frames list.")

        fps = infer_fps(sequence)
        keypoint_names = sequence.get("keypoint_names")
        schema = sequence.get("schema")

        prev_pose: PoseFeatures | None = None
        prev_keypoints: dict[str, Keypoint] | None = None
        prev_commands: dict[str, float] | None = None
        wheel_left_angle = 0.0
        wheel_right_angle = 0.0
        wing_phase = 0.0
        results: list[dict[str, Any]] = []

        for index, frame in enumerate(frames):
            if not isinstance(frame, dict):
                raise ValueError("Each frame must be a JSON object.")
            timestamp = float(frame.get("t", index / fps))
            raw_keypoints = frame.get("keypoints", frame)
            keypoints = canonicalize_keypoints(
                raw_keypoints,
                keypoint_names=keypoint_names,
                schema=schema,
            )
            pose = self._extract_pose(
                keypoints,
                timestamp=timestamp,
                prev_pose=prev_pose,
                prev_keypoints=prev_keypoints,
                fps=fps,
            )
            activity = clamp(
                abs(pose.forward_speed) * self.config.speed_activity_gain
                + pose.gait_energy * self.config.gait_activity_gain,
                0.0,
                1.0,
            )
            wing_phase += (
                2.0
                * math.pi
                * (
                    self.config.base_wing_hz
                    + activity * self.config.activity_wing_hz_gain
                )
                / fps
            )
            raw_commands = self._map_pose_to_commands(pose, activity, wing_phase)
            commands = self._smooth_commands(raw_commands, prev_commands)

            wheel_left_angle += commands["left_wheel_cmd"] * self.config.max_wheel_speed_rad_s / fps
            wheel_right_angle += commands["right_wheel_cmd"] * self.config.max_wheel_speed_rad_s / fps

            frame_result: dict[str, Any] = {
                "t": timestamp,
                **commands,
                "left_wheel_angle": wheel_left_angle,
                "right_wheel_angle": wheel_right_angle,
            }
            if include_debug:
                frame_result["debug"] = {
                    "body_length": pose.body_length,
                    "forward_speed": pose.forward_speed,
                    "turn_rate": pose.turn_rate,
                    "head_yaw": pose.head_yaw,
                    "head_pitch": pose.head_pitch,
                    "gait_energy": pose.gait_energy,
                    "fore_asymmetry": pose.fore_asymmetry,
                    "activity": activity,
                }

            results.append(round_floats(frame_result))
            prev_pose = pose
            prev_keypoints = keypoints
            prev_commands = commands

        return {
            "robot": "soulin",
            "fps": round(fps, 6),
            "frame_count": len(results),
            "source_schema": schema or "generic",
            "units": {
                "angles": "radians",
                "wheel_cmd": "normalized[-1,1]",
                "wheel_angle": "radians",
            },
            "config": round_floats(asdict(self.config)),
            "frames": results,
        }

    def map_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        include_debug: bool = False,
    ) -> dict[str, Any]:
        sequence = json.loads(Path(input_path).read_text(encoding="utf-8"))
        mapped = self.map_sequence(sequence, include_debug=include_debug)
        Path(output_path).write_text(
            json.dumps(mapped, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        return mapped

    def _extract_pose(
        self,
        keypoints: dict[str, Keypoint],
        *,
        timestamp: float,
        prev_pose: PoseFeatures | None,
        prev_keypoints: dict[str, Keypoint] | None,
        fps: float,
    ) -> PoseFeatures:
        if any(point.z is not None for point in keypoints.values()):
            return self._extract_pose_3d(
                keypoints,
                timestamp=timestamp,
                prev_pose=prev_pose,
                prev_keypoints=prev_keypoints,
                fps=fps,
            )
        return self._extract_pose_2d(
            keypoints,
            timestamp=timestamp,
            prev_pose=prev_pose,
            prev_keypoints=prev_keypoints,
            fps=fps,
        )

    def _extract_pose_2d(
        self,
        keypoints: dict[str, Keypoint],
        *,
        timestamp: float,
        prev_pose: PoseFeatures | None,
        prev_keypoints: dict[str, Keypoint] | None,
        fps: float,
    ) -> PoseFeatures:
        left_shoulder = self._point(keypoints, "left_shoulder")
        right_shoulder = self._point(keypoints, "right_shoulder")
        left_hip = self._point(keypoints, "left_hip")
        right_hip = self._point(keypoints, "right_hip")

        shoulder_center = first_available(
            midpoint(left_shoulder, right_shoulder) if left_shoulder and right_shoulder else None,
            self._point(keypoints, "withers"),
            self._point(keypoints, "neck"),
            self._point(keypoints, "throat"),
        )
        hip_center = first_available(
            midpoint(left_hip, right_hip) if left_hip and right_hip else None,
            self._point(keypoints, "root_tail"),
        )
        body_center = first_available(
            midpoint(shoulder_center, hip_center) if shoulder_center and hip_center else None,
            shoulder_center,
            hip_center,
        )

        default_axis = prev_pose.body_axis if prev_pose else (1.0, 0.0)
        if shoulder_center and hip_center:
            body_vector = sub(shoulder_center, hip_center)
            body_length = max(norm(body_vector), 1e-3)
            body_axis = unit(body_vector, fallback=default_axis)
        else:
            body_vector = default_axis
            body_length = prev_pose.body_length if prev_pose else 100.0
            body_axis = default_axis

        body_angle = angle(body_axis)

        head_anchor = first_available(
            self._point(keypoints, "neck"),
            self._point(keypoints, "throat"),
            shoulder_center,
            body_center,
        )
        eye_center = first_available(
            midpoint(self._point(keypoints, "left_eye"), self._point(keypoints, "right_eye"))
            if self._point(keypoints, "left_eye") and self._point(keypoints, "right_eye")
            else None,
            average_points(
                points_from_keypoints(keypoints, "left_eye", "right_eye", "nose")
            ),
        )
        nose = self._point(keypoints, "nose")

        if head_anchor and nose:
            head_vector = sub(nose, head_anchor)
            head_axis = unit(head_vector, fallback=body_axis)
        elif head_anchor and eye_center:
            head_vector = sub(eye_center, head_anchor)
            head_axis = unit(head_vector, fallback=body_axis)
        else:
            head_axis = body_axis

        head_yaw = wrap_angle(angle(head_axis) - body_angle)

        if nose and eye_center:
            pitch_source = eye_center[1] - nose[1]
            head_pitch = clamp(pitch_source / max(body_length * 0.25, 1e-3), -1.0, 1.0)
        elif nose and head_anchor:
            pitch_source = head_anchor[1] - nose[1]
            head_pitch = clamp(pitch_source / max(body_length * 0.4, 1e-3), -1.0, 1.0)
        else:
            head_pitch = 0.0

        if prev_pose and prev_pose.body_center and body_center:
            delta = sub(body_center, prev_pose.body_center)
            forward_speed = dot(delta, body_axis) / max(body_length / fps, 1e-6)
            turn_rate = wrap_angle(body_angle - prev_pose.body_angle) * fps
            head_yaw_rate = wrap_angle(head_yaw - prev_pose.head_yaw) * fps
        else:
            forward_speed = 0.0
            turn_rate = 0.0
            head_yaw_rate = 0.0

        gait_energy, fore_asymmetry = self._estimate_gait(keypoints, prev_keypoints, body_length)

        return PoseFeatures(
            timestamp=timestamp,
            body_center=body_center,
            body_axis=body_axis,
            body_angle=body_angle,
            body_length=body_length,
            head_yaw=head_yaw,
            head_pitch=head_pitch,
            head_yaw_rate=head_yaw_rate,
            forward_speed=forward_speed,
            turn_rate=turn_rate,
            gait_energy=gait_energy,
            fore_asymmetry=fore_asymmetry,
            body_center_3d=(body_center[0], body_center[1], 0.0) if body_center else None,
            body_axis_3d=(body_axis[0], body_axis[1], 0.0),
            side_axis_3d=None,
            up_axis_3d=None,
        )

    def _extract_pose_3d(
        self,
        keypoints: dict[str, Keypoint],
        *,
        timestamp: float,
        prev_pose: PoseFeatures | None,
        prev_keypoints: dict[str, Keypoint] | None,
        fps: float,
    ) -> PoseFeatures:
        left_shoulder = self._point3(keypoints, "left_shoulder")
        right_shoulder = self._point3(keypoints, "right_shoulder")
        left_hip = self._point3(keypoints, "left_hip")
        right_hip = self._point3(keypoints, "right_hip")

        shoulder_center = first_available3(
            midpoint3(left_shoulder, right_shoulder) if left_shoulder and right_shoulder else None,
            self._point3(keypoints, "withers"),
            self._point3(keypoints, "neck"),
            self._point3(keypoints, "throat"),
        )
        hip_center = first_available3(
            midpoint3(left_hip, right_hip) if left_hip and right_hip else None,
            self._point3(keypoints, "root_tail"),
        )
        body_center_3d = first_available3(
            midpoint3(shoulder_center, hip_center) if shoulder_center and hip_center else None,
            shoulder_center,
            hip_center,
        )

        default_forward = prev_pose.body_axis_3d if prev_pose and prev_pose.body_axis_3d else (1.0, 0.0, 0.0)
        default_side = prev_pose.side_axis_3d if prev_pose and prev_pose.side_axis_3d else (0.0, 1.0, 0.0)
        default_up = prev_pose.up_axis_3d if prev_pose and prev_pose.up_axis_3d else (0.0, 0.0, 1.0)

        if shoulder_center and hip_center:
            body_vector = sub3(shoulder_center, hip_center)
            body_length = max(norm3(body_vector), 1e-3)
            forward_axis = unit3(body_vector, fallback=default_forward)
        else:
            body_length = prev_pose.body_length if prev_pose else 100.0
            forward_axis = default_forward

        side_candidates: list[Point3] = []
        if left_shoulder and right_shoulder:
            side_candidates.append(sub3(right_shoulder, left_shoulder))
        if left_hip and right_hip:
            side_candidates.append(sub3(right_hip, left_hip))
        side_vector = average_points3(side_candidates)
        if side_vector is not None:
            side_vector = sub3(side_vector, scale3(forward_axis, dot3(side_vector, forward_axis)))
            side_axis = unit3(side_vector, fallback=default_side)
        else:
            side_axis = default_side

        up_axis = unit3(cross3(forward_axis, side_axis), fallback=default_up)
        side_axis = unit3(cross3(up_axis, forward_axis), fallback=side_axis)

        body_axis = unit((forward_axis[0], forward_axis[1]), fallback=prev_pose.body_axis if prev_pose else (1.0, 0.0))
        body_angle = angle(body_axis)
        body_center = (body_center_3d[0], body_center_3d[1]) if body_center_3d else None

        head_anchor = first_available3(
            self._point3(keypoints, "neck"),
            self._point3(keypoints, "throat"),
            shoulder_center,
            body_center_3d,
        )
        eye_center = first_available3(
            midpoint3(self._point3(keypoints, "left_eye"), self._point3(keypoints, "right_eye"))
            if self._point3(keypoints, "left_eye") and self._point3(keypoints, "right_eye")
            else None,
            average_points3(
                points_from_keypoints3(keypoints, "left_eye", "right_eye", "nose")
            ),
        )
        nose = self._point3(keypoints, "nose")

        if head_anchor and nose:
            head_vector = sub3(nose, head_anchor)
        elif head_anchor and eye_center:
            head_vector = sub3(eye_center, head_anchor)
        else:
            head_vector = forward_axis
        head_axis = unit3(head_vector, fallback=forward_axis)

        head_forward = dot3(head_axis, forward_axis)
        head_side = dot3(head_axis, side_axis)
        head_up = dot3(head_axis, up_axis)
        head_yaw = math.atan2(head_side, head_forward)
        head_pitch_angle = math.atan2(head_up, max(math.hypot(head_forward, head_side), 1e-8))
        head_pitch = clamp(head_pitch_angle / (math.pi * 0.25), -1.0, 1.0)

        left_ear = self._point3(keypoints, "left_ear")
        right_ear = self._point3(keypoints, "right_ear")
        if left_ear and right_ear:
            ear_vector = sub3(right_ear, left_ear)
            ear_side = dot3(ear_vector, side_axis)
            ear_up = dot3(ear_vector, up_axis)
            head_roll = math.atan2(ear_up, max(abs(ear_side), 1e-8))
        else:
            head_roll = 0.0

        if prev_pose and prev_pose.body_center_3d and body_center_3d:
            delta = sub3(body_center_3d, prev_pose.body_center_3d)
            forward_speed = dot3(delta, forward_axis) / max(body_length / fps, 1e-6)
            prev_forward = prev_pose.body_axis_3d if prev_pose.body_axis_3d else default_forward
            turn_rate = signed_angle_about(prev_forward, forward_axis, up_axis) * fps
            head_yaw_rate = wrap_angle(head_yaw - prev_pose.head_yaw) * fps
        else:
            forward_speed = 0.0
            turn_rate = 0.0
            head_yaw_rate = 0.0

        gait_energy, fore_asymmetry = self._estimate_gait(keypoints, prev_keypoints, body_length)

        return PoseFeatures(
            timestamp=timestamp,
            body_center=body_center,
            body_axis=body_axis,
            body_angle=body_angle,
            body_length=body_length,
            head_yaw=head_yaw,
            head_pitch=head_pitch,
            head_yaw_rate=head_yaw_rate,
            forward_speed=forward_speed,
            turn_rate=turn_rate,
            gait_energy=gait_energy,
            fore_asymmetry=fore_asymmetry,
            is_3d=True,
            body_center_3d=body_center_3d,
            body_axis_3d=forward_axis,
            side_axis_3d=side_axis,
            up_axis_3d=up_axis,
            head_pitch_angle=head_pitch_angle,
            head_roll=head_roll,
        )

    def _estimate_gait(
        self,
        keypoints: dict[str, Keypoint],
        prev_keypoints: dict[str, Keypoint] | None,
        body_length: float,
    ) -> tuple[float, float]:
        if not prev_keypoints:
            return 0.0, 0.0

        limb_pairs = [
            ("left_front_paw", "left_shoulder"),
            ("right_front_paw", "right_shoulder"),
            ("left_back_paw", "left_hip"),
            ("right_back_paw", "right_hip"),
        ]

        motions: dict[str, float] = {}
        for paw_name, anchor_name in limb_pairs:
            current_paw = self._point3(keypoints, paw_name)
            current_anchor = self._point3(keypoints, anchor_name)
            prev_paw = self._point3(prev_keypoints, paw_name)
            prev_anchor = self._point3(prev_keypoints, anchor_name)
            if not (current_paw and current_anchor and prev_paw and prev_anchor):
                continue
            current_offset = sub3(current_paw, current_anchor)
            prev_offset = sub3(prev_paw, prev_anchor)
            motions[paw_name] = norm3(sub3(current_offset, prev_offset)) / max(body_length, 1e-6)

        if not motions:
            return 0.0, 0.0

        gait_energy = sum(motions.values()) / len(motions)
        fore_left = motions.get("left_front_paw")
        fore_right = motions.get("right_front_paw")
        if fore_left is not None and fore_right is not None:
            fore_asymmetry = clamp(
                (fore_left - fore_right) / max(gait_energy, 1e-6),
                -1.0,
                1.0,
            )
        else:
            fore_asymmetry = 0.0
        return gait_energy, fore_asymmetry

    def _map_pose_to_commands(
        self,
        pose: PoseFeatures,
        activity: float,
        wing_phase: float,
    ) -> dict[str, float]:
        neck_yaw = clamp(
            pose.head_yaw * self.config.neck_yaw_gain,
            -self.config.max_neck_yaw,
            self.config.max_neck_yaw,
        )
        neck_pitch = clamp(
            pose.head_pitch * self.config.max_neck_pitch * self.config.neck_pitch_gain,
            -self.config.max_neck_pitch,
            self.config.max_neck_pitch,
        )

        eye_yaw_base = (
            neck_yaw * self.config.eye_follow_gain
            + pose.head_yaw_rate * self.config.eye_saccade_gain
        )
        eye_pitch = clamp(
            neck_pitch * self.config.eye_pitch_follow_gain,
            -self.config.max_eye_pitch,
            self.config.max_eye_pitch,
        )
        vergence = clamp(
            abs(pose.head_yaw) * self.config.eye_vergence_gain,
            0.0,
            self.config.max_eye_vergence,
        )
        left_eye_yaw = clamp(
            eye_yaw_base - vergence,
            -self.config.max_eye_yaw,
            self.config.max_eye_yaw,
        )
        right_eye_yaw = clamp(
            eye_yaw_base + vergence,
            -self.config.max_eye_yaw,
            self.config.max_eye_yaw,
        )

        forward_cmd = clamp(
            pose.forward_speed * self.config.forward_gain,
            -1.0,
            1.0,
        )
        turn_cmd = clamp(
            pose.turn_rate * self.config.turn_gain
            + pose.head_yaw * self.config.head_turn_drive_gain,
            -1.0,
            1.0,
        )
        left_wheel_cmd = clamp(forward_cmd - turn_cmd, -1.0, 1.0)
        right_wheel_cmd = clamp(forward_cmd + turn_cmd, -1.0, 1.0)

        wing_flap = (
            math.sin(wing_phase)
            * activity
            * self.config.max_wing_angle
            * self.config.wing_activity_gain
        )
        wing_diff = clamp(
            turn_cmd * self.config.wing_turn_gain
            + pose.fore_asymmetry * self.config.wing_asym_gain,
            -self.config.max_wing_angle * 0.35,
            self.config.max_wing_angle * 0.35,
        )
        left_wing = clamp(
            self.config.wing_rest_angle + wing_flap + wing_diff,
            -self.config.max_wing_angle,
            self.config.max_wing_angle,
        )
        right_wing = clamp(
            self.config.wing_rest_angle + wing_flap - wing_diff,
            -self.config.max_wing_angle,
            self.config.max_wing_angle,
        )

        return {
            "neck_yaw": neck_yaw,
            "neck_pitch": neck_pitch,
            "left_eye_yaw": left_eye_yaw,
            "left_eye_pitch": eye_pitch,
            "right_eye_yaw": right_eye_yaw,
            "right_eye_pitch": eye_pitch,
            "left_wheel_cmd": left_wheel_cmd,
            "right_wheel_cmd": right_wheel_cmd,
            "left_wing": left_wing,
            "right_wing": right_wing,
        }

    def _smooth_commands(
        self,
        commands: dict[str, float],
        prev_commands: dict[str, float] | None,
    ) -> dict[str, float]:
        if prev_commands is None:
            return commands
        alpha = self.config.smoothing_alpha
        return {
            name: prev_commands[name] + alpha * (value - prev_commands[name])
            for name, value in commands.items()
        }

    @staticmethod
    def _point(keypoints: dict[str, Keypoint], name: str) -> Point | None:
        point = keypoints.get(name)
        if point is None:
            return None
        return (point.x, point.y)

    @staticmethod
    def _point3(keypoints: dict[str, Keypoint] | None, name: str) -> Point3 | None:
        if keypoints is None:
            return None
        point = keypoints.get(name)
        if point is None:
            return None
        return (point.x, point.y, 0.0 if point.z is None else point.z)


def points_from_keypoints3(keypoints: dict[str, Keypoint], *names: str) -> list[Point3]:
    return [
        (
            keypoints[name].x,
            keypoints[name].y,
            0.0 if keypoints[name].z is None else keypoints[name].z,
        )
        for name in names
        if name in keypoints
    ]
