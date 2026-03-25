from __future__ import annotations

import math
from typing import Any

from .schemas import AP10K_KEYPOINT_NAMES, DIGIDOGS_32_KEYPOINT_NAMES

Point = tuple[float, float]
Point3 = tuple[float, float, float]


def rotate(vector: Point, angle: float) -> Point:
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    return (
        vector[0] * cos_angle - vector[1] * sin_angle,
        vector[0] * sin_angle + vector[1] * cos_angle,
    )


def add(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1])


def scale(point: Point, value: float) -> Point:
    return (point[0] * value, point[1] * value)


def add3(a: Point3, b: Point3) -> Point3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale3(point: Point3, value: float) -> Point3:
    return (point[0] * value, point[1] * value, point[2] * value)


def rotate_yaw(vector: Point3, angle: float) -> Point3:
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    return (
        vector[0] * cos_angle - vector[1] * sin_angle,
        vector[0] * sin_angle + vector[1] * cos_angle,
        vector[2],
    )


def generate_dog_trot_turn_demo(
    *,
    fps: float = 15.0,
    frame_count: int = 90,
) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    down = (0.0, 1.0)
    body_length = 95.0
    body_width = 28.0
    limb_length = 54.0
    gait_hz = 2.1

    for index in range(frame_count):
        t = index / fps
        heading = 0.18 * math.sin(0.55 * t)
        body_axis = rotate((1.0, 0.0), heading)
        lateral = (-body_axis[1], body_axis[0])

        center = (
            140.0 + 42.0 * t,
            170.0 + 9.0 * math.sin(0.35 * t),
        )
        bounce = 3.0 * math.sin(2.0 * math.pi * gait_hz * t)

        shoulder_center = add(center, scale(body_axis, body_length * 0.5))
        hip_center = add(center, scale(body_axis, -body_length * 0.5))
        neck = add(shoulder_center, add(scale(body_axis, 10.0), scale(down, -10.0 + 0.3 * bounce)))
        root_tail = add(hip_center, add(scale(body_axis, -8.0), scale(down, 4.0)))

        head_yaw = 0.32 * math.sin(0.85 * t) + 0.1 * math.sin(1.6 * t)
        head_pitch = 0.2 * math.sin(0.65 * t + 0.4)
        head_axis = rotate(body_axis, head_yaw)
        nose = add(neck, add(scale(head_axis, 34.0), (0.0, -11.0 * head_pitch)))
        eye_center = add(neck, add(scale(head_axis, 16.0), (0.0, -7.0 * head_pitch)))

        left_eye = add(eye_center, scale(lateral, 4.0))
        right_eye = add(eye_center, scale(lateral, -4.0))
        left_ear = add(neck, add(scale(lateral, 7.0), scale(body_axis, -4.0)))
        right_ear = add(neck, add(scale(lateral, -7.0), scale(body_axis, -4.0)))

        left_shoulder = add(shoulder_center, scale(lateral, body_width * 0.5))
        right_shoulder = add(shoulder_center, scale(lateral, -body_width * 0.5))
        left_hip = add(hip_center, scale(lateral, body_width * 0.43))
        right_hip = add(hip_center, scale(lateral, -body_width * 0.43))

        def limb(anchor: Point, phase: float, lateral_bias: float, joint_drop: float) -> tuple[Point, Point]:
            stride = 14.0 * math.sin(2.0 * math.pi * gait_hz * t + phase)
            lift = 10.0 * max(0.0, math.sin(2.0 * math.pi * gait_hz * t + phase))
            joint = add(
                anchor,
                add(
                    scale(body_axis, -5.0 - 0.35 * stride),
                    add(scale(down, joint_drop - 0.6 * lift), scale(lateral, lateral_bias * 0.6)),
                ),
            )
            paw = add(
                anchor,
                add(
                    scale(body_axis, -9.0 - stride),
                    add(scale(down, limb_length - lift), scale(lateral, lateral_bias)),
                ),
            )
            return joint, paw

        left_elbow, left_front_paw = limb(left_shoulder, 0.0, 5.0, 26.0)
        right_elbow, right_front_paw = limb(right_shoulder, math.pi, -5.0, 26.0)
        left_knee, left_back_paw = limb(left_hip, math.pi, 4.5, 24.0)
        right_knee, right_back_paw = limb(right_hip, 0.0, -4.5, 24.0)

        frame_keypoints = {
            "left_eye": [left_eye[0], left_eye[1], 1.0],
            "right_eye": [right_eye[0], right_eye[1], 1.0],
            "nose": [nose[0], nose[1], 1.0],
            "neck": [neck[0], neck[1], 1.0],
            "root_tail": [root_tail[0], root_tail[1], 1.0],
            "left_shoulder": [left_shoulder[0], left_shoulder[1], 1.0],
            "left_elbow": [left_elbow[0], left_elbow[1], 1.0],
            "left_front_paw": [left_front_paw[0], left_front_paw[1], 1.0],
            "right_shoulder": [right_shoulder[0], right_shoulder[1], 1.0],
            "right_elbow": [right_elbow[0], right_elbow[1], 1.0],
            "right_front_paw": [right_front_paw[0], right_front_paw[1], 1.0],
            "left_hip": [left_hip[0], left_hip[1], 1.0],
            "left_knee": [left_knee[0], left_knee[1], 1.0],
            "left_back_paw": [left_back_paw[0], left_back_paw[1], 1.0],
            "right_hip": [right_hip[0], right_hip[1], 1.0],
            "right_knee": [right_knee[0], right_knee[1], 1.0],
            "right_back_paw": [right_back_paw[0], right_back_paw[1], 1.0],
            "left_ear": [left_ear[0], left_ear[1], 1.0],
            "right_ear": [right_ear[0], right_ear[1], 1.0],
        }

        frames.append({"t": round(t, 6), "keypoints": frame_keypoints})

    return {
        "name": "dog_trot_turn_demo",
        "schema": "ap10k",
        "fps": fps,
        "keypoint_names": AP10K_KEYPOINT_NAMES,
        "frames": frames,
    }


def generate_digidogs_3d_demo(
    *,
    fps: float = 15.0,
    frame_count: int = 90,
) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    body_length = 0.82
    body_width = 0.22
    fore_length = 0.48
    hind_length = 0.44
    gait_hz = 2.0

    for index in range(frame_count):
        t = index / fps
        heading = 0.28 * math.sin(0.45 * t)
        forward = rotate_yaw((1.0, 0.0, 0.0), heading)
        side = rotate_yaw((0.0, 1.0, 0.0), heading)
        up = (0.0, 0.0, 1.0)
        bounce = 0.03 * math.sin(2.0 * math.pi * gait_hz * t)

        root = (0.35 * t, 0.05 * math.sin(0.35 * t), 0.55 + bounce)
        spine01 = add3(root, scale3(forward, 0.14))
        spine02 = add3(root, scale3(forward, 0.29))
        neck = add3(spine02, add3(scale3(forward, 0.13), scale3(up, 0.03)))
        head = add3(neck, scale3(forward, 0.14))

        head_yaw = 0.35 * math.sin(0.9 * t)
        head_pitch = 0.22 * math.sin(0.7 * t + 0.5)
        head_roll = 0.18 * math.sin(0.5 * t + 0.2)
        head_forward = rotate_yaw(forward, head_yaw)
        ear_up = (
            up[0] * math.cos(head_roll) - side[0] * math.sin(head_roll),
            up[1] * math.cos(head_roll) - side[1] * math.sin(head_roll),
            up[2] * math.cos(head_roll) - side[2] * math.sin(head_roll),
        )
        ear_side = (
            side[0] * math.cos(head_roll) + up[0] * math.sin(head_roll),
            side[1] * math.cos(head_roll) + up[1] * math.sin(head_roll),
            side[2] * math.cos(head_roll) + up[2] * math.sin(head_roll),
        )

        nose = add3(head, add3(scale3(head_forward, 0.11), scale3(up, 0.05 * head_pitch)))
        chin = add3(head, add3(scale3(head_forward, 0.06), scale3(up, -0.05)))
        left_ear_inner = add3(head, add3(scale3(ear_side, 0.035), scale3(ear_up, 0.04)))
        left_ear_outer = add3(head, add3(scale3(ear_side, 0.06), scale3(ear_up, 0.055)))
        right_ear_inner = add3(head, add3(scale3(ear_side, -0.035), scale3(ear_up, 0.04)))
        right_ear_outer = add3(head, add3(scale3(ear_side, -0.06), scale3(ear_up, 0.055)))

        left_shoulder = add3(spine02, scale3(side, body_width * 0.5))
        right_shoulder = add3(spine02, scale3(side, -body_width * 0.5))
        left_hip = add3(root, scale3(side, body_width * 0.42))
        right_hip = add3(root, scale3(side, -body_width * 0.42))

        def fore_limb(anchor: Point3, phase: float, side_bias: float) -> tuple[Point3, Point3, Point3, Point3]:
            stride = 0.12 * math.sin(2.0 * math.pi * gait_hz * t + phase)
            lift = 0.07 * max(0.0, math.sin(2.0 * math.pi * gait_hz * t + phase))
            arm = add3(anchor, add3(scale3(forward, -0.04 + stride * 0.25), add3(scale3(side, side_bias * 0.3), scale3(up, -0.10 + 0.25 * lift))))
            forearm = add3(anchor, add3(scale3(forward, -0.09 + stride * 0.45), add3(scale3(side, side_bias * 0.45), scale3(up, -0.22 + 0.45 * lift))))
            wrist = add3(anchor, add3(scale3(forward, -0.14 + stride * 0.8), add3(scale3(side, side_bias * 0.6), scale3(up, -fore_length + lift))))
            hand = add3(wrist, add3(scale3(forward, -0.04), scale3(up, -0.02)))
            return arm, forearm, wrist, hand

        def hind_limb(anchor: Point3, phase: float, side_bias: float) -> tuple[Point3, Point3, Point3, Point3]:
            stride = 0.1 * math.sin(2.0 * math.pi * gait_hz * t + phase)
            lift = 0.05 * max(0.0, math.sin(2.0 * math.pi * gait_hz * t + phase))
            knee = add3(anchor, add3(scale3(forward, -0.05 - stride * 0.2), add3(scale3(side, side_bias * 0.25), scale3(up, -0.15 + 0.2 * lift))))
            ankle = add3(anchor, add3(scale3(forward, -0.08 - stride * 0.45), add3(scale3(side, side_bias * 0.35), scale3(up, -0.27 + 0.35 * lift))))
            foot = add3(anchor, add3(scale3(forward, -0.12 - stride * 0.7), add3(scale3(side, side_bias * 0.45), scale3(up, -hind_length + lift))))
            toe = add3(foot, add3(scale3(forward, 0.03), scale3(up, -0.015)))
            return knee, ankle, foot, toe

        left_arm, left_forearm, left_wrist, left_hand = fore_limb(left_shoulder, 0.0, 0.04)
        right_arm, right_forearm, right_wrist, right_hand = fore_limb(right_shoulder, math.pi, -0.04)
        left_knee, left_ankle, left_foot, _left_toe = hind_limb(left_hip, math.pi, 0.03)
        right_knee, right_ankle, right_foot, _right_toe = hind_limb(right_hip, 0.0, -0.03)

        tail_base = add3(root, scale3(forward, -0.06))
        tail_mid = add3(tail_base, add3(scale3(forward, -0.12), scale3(up, 0.02 * math.sin(0.8 * t))))
        tail_end = add3(tail_mid, add3(scale3(forward, -0.14), scale3(up, 0.03 * math.sin(0.8 * t + 0.3))))

        ordered_points = [
            root,
            spine01,
            spine02,
            neck,
            head,
            left_shoulder,
            left_arm,
            left_forearm,
            left_wrist,
            left_hand,
            right_shoulder,
            right_arm,
            right_forearm,
            right_wrist,
            right_hand,
            left_hip,
            left_knee,
            left_ankle,
            left_foot,
            right_hip,
            right_knee,
            right_ankle,
            right_foot,
            tail_base,
            tail_mid,
            tail_end,
            nose,
            chin,
            left_ear_inner,
            right_ear_inner,
            left_ear_outer,
            right_ear_outer,
        ]

        frames.append(
            {
                "t": round(t, 6),
                "keypoints": [[point[0], point[1], point[2], 1.0] for point in ordered_points],
            }
        )

    return {
        "name": "digidogs_3d_demo",
        "schema": "digidogs32",
        "fps": fps,
        "keypoint_names": DIGIDOGS_32_KEYPOINT_NAMES,
        "frames": frames,
    }
