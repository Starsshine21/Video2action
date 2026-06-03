#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soulin_mapper import ActionCommandMapper, ActionCommandMapperConfig
from soulin_mapper.action_commands import CommandFrame, HumanPoseFeatures
from soulin_mapper.human import (
    DEFAULT_POSE_LANDMARKER_TASK,
    HumanPoseRuntimeConfig,
    HumanPoseRuntimeError,
    _build_human_keypoints_from_world_landmarks,
    _can_use_tasks_backend,
    _load_rgb_frame,
    _require_mediapipe,
    _should_retry_full_resolution,
)
from soulin_mapper.mapper import canonicalize_keypoints


CORE_KEYPOINT_ORDER = [
    "nose",
    "neck",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_front_paw",
    "right_front_paw",
    "left_hip",
    "right_hip",
]

CORE_BONES = [
    ("nose", "neck"),
    ("neck", "left_shoulder"),
    ("neck", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_front_paw"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_front_paw"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
]

LEFT_COLOR = (47, 111, 191)
RIGHT_COLOR = (210, 91, 54)
TORSO_COLOR = (34, 39, 46)
HEAD_COLOR = (210, 155, 36)
TEXT_COLOR = (20, 24, 28)
MUTED_COLOR = (96, 103, 112)
PANEL_BG = (248, 244, 237)
PANEL_BORDER = (221, 213, 200)
IMAGE_LABEL_BG = (255, 255, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug a single human image through the current MediaPipe -> ActionCommandMapper pipeline."
    )
    parser.add_argument("--image", type=Path, required=True, help="Input image path.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Directory for debug outputs. Defaults to outputs/debug_image/<image_stem>.",
    )
    parser.add_argument(
        "--mapping-strategy",
        choices=["direct", "stable", "expressive"],
        default="stable",
        help="Same mapping strategy used by the current pipeline.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=6.0,
        help="Command fps used when building the single-step robot payload.",
    )
    parser.add_argument(
        "--human-min-visibility",
        type=float,
        default=0.2,
        help="Minimum landmark visibility kept in canonical keypoints.",
    )
    parser.add_argument(
        "--human-model",
        type=Path,
        default=DEFAULT_POSE_LANDMARKER_TASK,
        help="MediaPipe PoseLandmarker .task model path.",
    )
    parser.add_argument(
        "--human-max-long-side",
        type=int,
        default=512,
        help="Resize image before MediaPipe inference. Use 0 to disable resizing.",
    )
    parser.add_argument(
        "--max-display-long-side",
        type=int,
        default=960,
        help="Maximum long side for the annotated debug image.",
    )
    return parser.parse_args()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ["DejaVuSans.ttf", "Arial.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_source_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _landmark_triplet_image(landmarks: list[Any], *indices: int) -> tuple[float, float, float, float] | None:
    points = []
    scores = []
    for index in indices:
        landmark = landmarks[index]
        visibility = float(getattr(landmark, "visibility", 1.0))
        points.append((float(landmark.x), float(landmark.y), float(landmark.z)))
        scores.append(visibility)
    if not points:
        return None
    count = float(len(points))
    return (
        sum(point[0] for point in points) / count,
        sum(point[1] for point in points) / count,
        sum(point[2] for point in points) / count,
        sum(scores) / count,
    )


def _image_point(
    landmarks: list[Any],
    index: int,
    *,
    min_visibility: float,
) -> tuple[float, float, float, float] | None:
    landmark = landmarks[index]
    visibility = float(getattr(landmark, "visibility", 1.0))
    if visibility < min_visibility:
        return None
    return (float(landmark.x), float(landmark.y), float(landmark.z), visibility)


def _midpoint(
    first: tuple[float, float, float, float] | None,
    second: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    if first is None or second is None:
        return None
    return (
        (first[0] + second[0]) * 0.5,
        (first[1] + second[1]) * 0.5,
        (first[2] + second[2]) * 0.5,
        min(first[3], second[3]),
    )


def _build_human_image_keypoints(
    image_landmarks: list[Any],
    *,
    min_visibility: float,
) -> dict[str, list[float]]:
    left_eye = _landmark_triplet_image(image_landmarks, 1, 2, 3)
    right_eye = _landmark_triplet_image(image_landmarks, 4, 5, 6)
    left_shoulder = _image_point(image_landmarks, 11, min_visibility=min_visibility)
    right_shoulder = _image_point(image_landmarks, 12, min_visibility=min_visibility)
    keypoints = {
        "nose": _image_point(image_landmarks, 0, min_visibility=min_visibility),
        "left_eye": left_eye,
        "right_eye": right_eye,
        "left_ear": _image_point(image_landmarks, 7, min_visibility=min_visibility),
        "right_ear": _image_point(image_landmarks, 8, min_visibility=min_visibility),
        "left_shoulder": left_shoulder,
        "right_shoulder": right_shoulder,
        "left_elbow": _image_point(image_landmarks, 13, min_visibility=min_visibility),
        "right_elbow": _image_point(image_landmarks, 14, min_visibility=min_visibility),
        "left_front_paw": _image_point(image_landmarks, 15, min_visibility=min_visibility),
        "right_front_paw": _image_point(image_landmarks, 16, min_visibility=min_visibility),
        "left_hip": _image_point(image_landmarks, 23, min_visibility=min_visibility),
        "right_hip": _image_point(image_landmarks, 24, min_visibility=min_visibility),
        "left_knee": _image_point(image_landmarks, 25, min_visibility=min_visibility),
        "right_knee": _image_point(image_landmarks, 26, min_visibility=min_visibility),
        "left_back_paw": _image_point(image_landmarks, 27, min_visibility=min_visibility),
        "right_back_paw": _image_point(image_landmarks, 28, min_visibility=min_visibility),
        "neck": _midpoint(left_shoulder, right_shoulder),
    }
    return {name: [point[0], point[1], point[2], point[3]] for name, point in keypoints.items() if point is not None}


def _serialize_keypoint_payload(
    keypoints: dict[str, list[float]],
    *,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, dict[str, float]]:
    serialized: dict[str, dict[str, float]] = {}
    for name, value in keypoints.items():
        item = {
            "x": round(float(value[0]), 6),
            "y": round(float(value[1]), 6),
            "z": round(float(value[2]), 6),
            "score": round(float(value[3]), 6),
        }
        if width is not None and height is not None:
            item["x_px"] = round(float(value[0]) * width, 2)
            item["y_px"] = round(float(value[1]) * height, 2)
        serialized[name] = item
    return serialized


def infer_single_image(
    image_path: Path,
    runtime: HumanPoseRuntimeConfig,
) -> dict[str, Any]:
    mp = _require_mediapipe()
    source_image = _load_source_image(image_path)
    source_width, source_height = source_image.size
    rgb = _load_rgb_frame(image_path, resize_long_side=runtime.resize_long_side)
    inference_height, inference_width = rgb.shape[0], rgb.shape[1]

    image_landmarks: list[Any] | None = None
    world_landmarks: list[Any] | None = None
    backend = "tasks" if _can_use_tasks_backend(runtime) else "legacy"

    if backend == "tasks":
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(Path(runtime.task_model_path or DEFAULT_POSE_LANDMARKER_TASK))),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
            if result.pose_landmarks:
                image_landmarks = list(result.pose_landmarks[0])
            if result.pose_world_landmarks:
                world_landmarks = list(result.pose_world_landmarks[0])
            if _should_retry_full_resolution(
                resize_long_side=runtime.resize_long_side,
                image_landmarks=image_landmarks,
                world_landmarks=world_landmarks,
            ):
                retry_rgb = _load_rgb_frame(image_path, resize_long_side=None)
                retry_result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=retry_rgb))
                if retry_result.pose_landmarks:
                    image_landmarks = list(retry_result.pose_landmarks[0])
                if retry_result.pose_world_landmarks:
                    world_landmarks = list(retry_result.pose_world_landmarks[0])
        finally:
            landmarker.close()
    else:
        pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=runtime.model_complexity,
            smooth_landmarks=False,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        try:
            result = pose.process(rgb)
            if result.pose_landmarks is not None:
                image_landmarks = list(result.pose_landmarks.landmark)
            if result.pose_world_landmarks is not None:
                world_landmarks = list(result.pose_world_landmarks.landmark)
            if _should_retry_full_resolution(
                resize_long_side=runtime.resize_long_side,
                image_landmarks=image_landmarks,
                world_landmarks=world_landmarks,
            ):
                retry_rgb = _load_rgb_frame(image_path, resize_long_side=None)
                retry_result = pose.process(retry_rgb)
                if retry_result.pose_landmarks is not None:
                    image_landmarks = list(retry_result.pose_landmarks.landmark)
                if retry_result.pose_world_landmarks is not None:
                    world_landmarks = list(retry_result.pose_world_landmarks.landmark)
        finally:
            pose.close()

    image_keypoints = (
        _build_human_image_keypoints(image_landmarks, min_visibility=runtime.min_visibility)
        if image_landmarks is not None
        else {}
    )
    world_keypoints = (
        _build_human_keypoints_from_world_landmarks(world_landmarks, min_visibility=runtime.min_visibility)
        if world_landmarks is not None
        else {}
    )

    return {
        "backend": backend,
        "source_image": source_image,
        "source_width": source_width,
        "source_height": source_height,
        "inference_width": inference_width,
        "inference_height": inference_height,
        "image_keypoints": image_keypoints,
        "world_keypoints": world_keypoints,
        "detected": bool(world_keypoints),
    }


def build_command_breakdown(
    pose: HumanPoseFeatures,
    command: CommandFrame,
    *,
    config: ActionCommandMapperConfig,
    mapping_strategy: str,
) -> dict[str, Any]:
    expressive = mapping_strategy == "expressive"
    look_h_gain = config.human_expressive_look_h_gain if expressive else 1.0
    hand_h_gain = config.human_expressive_hand_h_gain if expressive else config.hand_horizontal_gain
    upperarm_lift_gain = config.human_expressive_hand_v_gain if expressive else config.human_hand_v_gain
    forearm_lift_gain = config.human_expressive_forearm_lift_gain if expressive else config.human_forearm_lift_gain
    look_tilt_gain = config.human_expressive_look_tilt_gain if expressive else 1.0

    head_yaw_deg = math.degrees(pose.head_yaw)
    head_roll_deg = math.degrees(pose.head_roll)
    right_forward_effective = _suppress_down_arm_forward(
        pose.right_forward,
        upper_lift=pose.right_lift,
        forearm_lift=pose.right_forearm_lift,
        threshold=config.human_down_arm_forward_suppression_lift,
    )
    left_forward_effective = _suppress_down_arm_forward(
        pose.left_forward,
        upper_lift=pose.left_lift,
        forearm_lift=pose.left_forearm_lift,
        threshold=config.human_down_arm_forward_suppression_lift,
    )
    right_lift_effective = _suppress_forward_projected_lift(
        pose.right_lift,
        right_forward_effective,
        start=config.human_forward_lift_suppression_start,
        gain=config.human_forward_upperarm_lift_suppression_gain,
    )
    left_lift_effective = _suppress_forward_projected_lift(
        pose.left_lift,
        left_forward_effective,
        start=config.human_forward_lift_suppression_start,
        gain=config.human_forward_upperarm_lift_suppression_gain,
    )
    right_forearm_lift_effective = _suppress_forward_projected_lift(
        pose.right_forearm_lift,
        right_forward_effective,
        start=config.human_forward_lift_suppression_start,
        gain=config.human_forward_forearm_lift_suppression_gain,
    )
    left_forearm_lift_effective = _suppress_forward_projected_lift(
        pose.left_forearm_lift,
        left_forward_effective,
        start=config.human_forward_lift_suppression_start,
        gain=config.human_forward_forearm_lift_suppression_gain,
    )

    return {
        "mapping_strategy": mapping_strategy,
        "single_frame_note": (
            "stable uses the direct formula here; temporal smoothing is inactive on a single image."
            if mapping_strategy == "stable"
            else None
        ),
        "mirroring_note": "robot left wing follows human right arm; robot right wing follows human left arm.",
        "mapping_note": "2D shoulder/elbow/wrist drives mid/tip; 3D forward drives root and suppresses positive 2D lift when forward reach dominates.",
        "look_h": {
            "formula": "clamp(deg(face_yaw_2d) * look_h_gain, -look_h_limit, look_h_limit)",
            "source": "2D nose offset relative to eye midpoint",
            "head_yaw_deg": round(head_yaw_deg, 4),
            "look_h_gain": look_h_gain,
            "value": round(command.look_h, 4),
        },
        "look_v": {
            "formula": "0.0",
            "source": "disabled in the simplified mapping",
            "value": round(command.look_v, 4),
        },
        "look_tilt": {
            "formula": "0.0",
            "source": "disabled in the simplified mapping",
            "head_roll_deg": round(head_roll_deg, 4),
            "value": round(command.look_tilt, 4),
        },
        "left_h": {
            "formula": "clamp(hand_h_gain * suppress_down_arm_forward(right_forward), -hand_h_limit, hand_h_limit)",
            "source": "human right arm forward from 3D depth, elbow-led with wrist assist; disabled when the full arm is clearly down",
            "right_forward": round(pose.right_forward, 6),
            "right_forward_effective": round(right_forward_effective, 6),
            "hand_h_gain": hand_h_gain,
            "value": round(command.left_h, 4),
        },
        "left_v": {
            "formula": "clamp(upperarm_lift_gain * suppress_forward_lift(right_lift, right_forward), hand_v_min, hand_v_max)",
            "source": "human right upper arm lift from 2D shoulder->elbow, with forward-reach projection suppression",
            "right_lift": round(pose.right_lift, 6),
            "right_lift_effective": round(right_lift_effective, 6),
            "upperarm_lift_gain": upperarm_lift_gain,
            "value": round(command.left_v, 4),
        },
        "left_wingtip": {
            "formula": "clamp(forearm_lift_gain * suppress_forward_lift(right_forearm_lift, right_forward), -wingtip_limit, wingtip_limit)",
            "source": "human right forearm lift from 2D elbow->wrist, with forward-reach projection suppression",
            "right_forearm_lift": round(pose.right_forearm_lift, 6),
            "right_forearm_lift_effective": round(right_forearm_lift_effective, 6),
            "forearm_lift_gain": forearm_lift_gain,
            "value": round(command.left_wingtip, 4),
        },
        "right_h": {
            "formula": "clamp(hand_h_gain * suppress_down_arm_forward(left_forward), -hand_h_limit, hand_h_limit)",
            "source": "human left arm forward from 3D depth, elbow-led with wrist assist; disabled when the full arm is clearly down",
            "left_forward": round(pose.left_forward, 6),
            "left_forward_effective": round(left_forward_effective, 6),
            "hand_h_gain": hand_h_gain,
            "value": round(command.right_h, 4),
        },
        "right_v": {
            "formula": "clamp(upperarm_lift_gain * suppress_forward_lift(left_lift, left_forward), hand_v_min, hand_v_max)",
            "source": "human left upper arm lift from 2D shoulder->elbow, with forward-reach projection suppression",
            "left_lift": round(pose.left_lift, 6),
            "left_lift_effective": round(left_lift_effective, 6),
            "upperarm_lift_gain": upperarm_lift_gain,
            "value": round(command.right_v, 4),
        },
        "right_wingtip": {
            "formula": "clamp(forearm_lift_gain * suppress_forward_lift(left_forearm_lift, left_forward), -wingtip_limit, wingtip_limit)",
            "source": "human left forearm lift from 2D elbow->wrist, with forward-reach projection suppression",
            "left_forearm_lift": round(pose.left_forearm_lift, 6),
            "left_forearm_lift_effective": round(left_forearm_lift_effective, 6),
            "forearm_lift_gain": forearm_lift_gain,
            "value": round(command.right_wingtip, 4),
        },
    }


def _suppress_forward_projected_lift(lift: float, forward: float, *, start: float, gain: float) -> float:
    if lift <= 0.0:
        return lift
    over_forward = max(0.0, forward - start)
    if over_forward <= 0.0:
        return lift
    return max(0.0, lift - over_forward * gain)


def _suppress_down_arm_forward(forward: float, *, upper_lift: float, forearm_lift: float, threshold: float) -> float:
    if forward <= 0.0:
        return forward
    if upper_lift <= threshold and forearm_lift <= threshold:
        return 0.0
    return forward


def build_robot_breakdown(
    mapper: ActionCommandMapper,
    command: CommandFrame,
    neck_command: dict[str, Any],
    wing_pose: dict[str, float],
) -> dict[str, Any]:
    config = mapper.config
    return {
        "neck.angular_y": {
            "formula": "clamp(look_v * robot_neck_y_gain, robot_neck_y_min, robot_neck_y_max)",
            "look_v": round(command.look_v, 4),
            "robot_neck_y_gain": config.robot_neck_y_gain,
            "value": round(float(neck_command["cmd_hed"]["angular_y"]), 3),
        },
        "neck.angular_z": {
            "formula": "clamp(robot_neck_z_zero + look_h * robot_neck_z_gain, robot_neck_z_min, robot_neck_z_max)",
            "look_h": round(command.look_h, 4),
            "robot_neck_z_zero": config.robot_neck_z_zero,
            "robot_neck_z_gain": config.robot_neck_z_gain,
            "value": round(float(neck_command["cmd_hed"]["angular_z"]), 3),
        },
        "l_root": {
            "formula": "clamp(scale_signed(left_h, hand_h_limit -> robot_wing_root) * 2, robot_wing_root_min, robot_wing_root_max)",
            "left_h": round(command.left_h, 4),
            "value": round(float(wing_pose["l_root"]), 3),
        },
        "r_root": {
            "formula": "clamp(scale_signed(right_h, hand_h_limit -> robot_wing_root) * 2, robot_wing_root_min, robot_wing_root_max)",
            "right_h": round(command.right_h, 4),
            "value": round(float(wing_pose["r_root"]), 3),
        },
        "l_mid": {
            "formula": "scale_signed(left_v, hand_v range -> robot_wing_mid)",
            "left_v": round(command.left_v, 4),
            "value": round(float(wing_pose["l_mid"]), 3),
        },
        "r_mid": {
            "formula": "scale_signed(right_v, hand_v range -> robot_wing_mid)",
            "right_v": round(command.right_v, 4),
            "value": round(float(wing_pose["r_mid"]), 3),
        },
        "l_tip": {
            "formula": "scale_signed(left_wingtip, wingtip_limit -> robot_wing_tip)",
            "left_wingtip": round(command.left_wingtip, 4),
            "value": round(float(wing_pose["l_tip"]), 3),
        },
        "r_tip": {
            "formula": "scale_signed(right_wingtip, wingtip_limit -> robot_wing_tip)",
            "right_wingtip": round(command.right_wingtip, 4),
            "value": round(float(wing_pose["r_tip"]), 3),
        },
    }


def _color_for_keypoint(name: str) -> tuple[int, int, int]:
    if name.startswith("left_"):
        return LEFT_COLOR
    if name.startswith("right_"):
        return RIGHT_COLOR
    if name in {"nose"}:
        return HEAD_COLOR
    return TORSO_COLOR


def _resize_for_display(image: Image.Image, max_long_side: int) -> tuple[Image.Image, float]:
    width, height = image.size
    if max_long_side <= 0:
        return image.copy(), 1.0
    longest = max(width, height)
    if longest <= max_long_side:
        return image.copy(), 1.0
    scale = float(max_long_side) / float(longest)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return image.resize((resized_width, resized_height), resampling), scale


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> tuple[int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    if not text:
        return [""]
    words = text.split(" ")
    if len(words) == 1:
        return [text]

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        width, _height = _text_size(draw, candidate, font)
        if width <= max_width:
            current = candidate
            continue
        lines.append(current)
        current = word
    lines.append(current)
    return lines


def _draw_label(
    draw: ImageDraw.ImageDraw,
    position: tuple[float, float],
    text: str,
    *,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
    canvas_size: tuple[int, int],
) -> None:
    text_width, text_height = _text_size(draw, text, font)
    x = int(round(position[0] + 10))
    y = int(round(position[1] - text_height - 10))
    max_x = max(8, canvas_size[0] - text_width - 16)
    max_y = max(8, canvas_size[1] - text_height - 12)
    x = max(8, min(x, max_x))
    y = max(8, min(y, max_y))
    draw.rounded_rectangle(
        (x - 5, y - 3, x + text_width + 5, y + text_height + 3),
        radius=6,
        fill=IMAGE_LABEL_BG,
        outline=color,
        width=2,
    )
    draw.text((x, y), text, font=font, fill=TEXT_COLOR)


def _panel_lines(
    *,
    detected: bool,
    backend: str,
    runtime: HumanPoseRuntimeConfig,
    fps: float,
    source_width: int,
    source_height: int,
    inference_width: int,
    inference_height: int,
    mapping_strategy: str,
    pose: HumanPoseFeatures,
    command: CommandFrame,
    neck_command: dict[str, Any],
    wing_pose: dict[str, float],
) -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = [
        ("title", "Single Image Pipeline Debug"),
        ("meta", f"backend={backend}  detected={str(detected).lower()}"),
        ("meta", f"image={source_width}x{source_height}  infer={inference_width}x{inference_height}"),
        ("meta", f"strategy={mapping_strategy}  fps={fps:.2f}"),
        ("meta", f"min_visibility={runtime.min_visibility:.2f}  resize_long_side={runtime.resize_long_side or 0}"),
        ("spacer", ""),
        ("section", "Simple Human Features"),
        ("line", "upper arm lift = (shoulder_y - elbow_y) / shoulder_span in 2D"),
        ("line", "forearm lift = (elbow_y - wrist_y) / shoulder_span in 2D"),
        ("line", "arm forward = 3D elbow-led depth; down arms are gated, forward reach suppresses projected lift"),
        ("line", f"head_yaw={math.degrees(pose.head_yaw):.2f}deg  head_roll={math.degrees(pose.head_roll):.2f}deg"),
        ("line", f"left arm: forward={pose.left_forward:.3f}  upper={pose.left_lift:.3f}  forearm={pose.left_forearm_lift:.3f}"),
        ("line", f"right arm: forward={pose.right_forward:.3f}  upper={pose.right_lift:.3f}  forearm={pose.right_forearm_lift:.3f}"),
        ("spacer", ""),
        ("section", "Features -> Command Frame"),
    ]

    if mapping_strategy == "stable":
        lines.append(("line", "single image: stable uses direct formula; smoothing is inactive"))
    elif mapping_strategy == "expressive":
        lines.append(("line", "expressive uses stronger gains before the same robot scaling"))
    if not detected:
        lines.append(("line", "no pose detected: the current mapper falls back to a near-neutral command"))

    lines.extend(
        [
            ("line", f"look_h <- 2D face yaw => {command.look_h:.2f}"),
            ("line", f"look_v <- fixed zero => {command.look_v:.2f}"),
            ("line", f"look_tilt <- fixed zero => {command.look_tilt:.2f}"),
            ("line", f"robot left <- human right: root={command.left_h:.2f}  mid={command.left_v:.2f}  tip={command.left_wingtip:.2f}"),
            ("line", f"robot right <- human left: root={command.right_h:.2f}  mid={command.right_v:.2f}  tip={command.right_wingtip:.2f}"),
            ("spacer", ""),
            ("section", "Command Frame -> Robot Step"),
            ("line", f"neck: angular_y={neck_command['cmd_hed']['angular_y']:.3f}  angular_z={neck_command['cmd_hed']['angular_z']:.3f}"),
            ("line", f"left pose: root={wing_pose['l_root']:.3f}  mid={wing_pose['l_mid']:.3f}  tip={wing_pose['l_tip']:.3f}"),
            ("line", f"right pose: root={wing_pose['r_root']:.3f}  mid={wing_pose['r_mid']:.3f}  tip={wing_pose['r_tip']:.3f}"),
        ]
    )
    return lines


def render_debug_image(
    *,
    source_image: Image.Image,
    image_keypoints: dict[str, list[float]],
    detected: bool,
    backend: str,
    runtime: HumanPoseRuntimeConfig,
    fps: float,
    mapping_strategy: str,
    pose: HumanPoseFeatures,
    command: CommandFrame,
    neck_command: dict[str, Any],
    wing_pose: dict[str, float],
    source_width: int,
    source_height: int,
    inference_width: int,
    inference_height: int,
    max_display_long_side: int,
) -> Image.Image:
    display_image, display_scale = _resize_for_display(source_image, max_display_long_side)
    draw_image = ImageDraw.Draw(display_image)

    point_positions: dict[str, tuple[float, float]] = {}
    for name, value in image_keypoints.items():
        point_positions[name] = (
            float(value[0]) * source_width * display_scale,
            float(value[1]) * source_height * display_scale,
        )

    for a, b in CORE_BONES:
        if a in point_positions and b in point_positions:
            color = _color_for_keypoint(a if a != "neck" else b)
            draw_image.line((point_positions[a], point_positions[b]), fill=color, width=4)

    label_font = _load_font(14)
    for name in CORE_KEYPOINT_ORDER:
        if name not in point_positions:
            continue
        x, y = point_positions[name]
        color = _color_for_keypoint(name)
        radius = 7 if name in {"nose", "neck"} else 6
        draw_image.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(255, 255, 255), width=2)
        score = float(image_keypoints[name][3])
        _draw_label(
            draw_image,
            (x, y),
            f"{name} {score:.2f}",
            font=label_font,
            color=color,
            canvas_size=display_image.size,
        )

    panel_lines = _panel_lines(
        detected=detected,
        backend=backend,
        runtime=runtime,
        fps=fps,
        source_width=source_width,
        source_height=source_height,
        inference_width=inference_width,
        inference_height=inference_height,
        mapping_strategy=mapping_strategy,
        pose=pose,
        command=command,
        neck_command=neck_command,
        wing_pose=wing_pose,
    )

    panel_width = 760
    title_font = _load_font(26)
    section_font = _load_font(18)
    body_font = _load_font(15)
    dummy_panel = Image.new("RGB", (panel_width, 32), PANEL_BG)
    panel_draw = ImageDraw.Draw(dummy_panel)
    line_height = _text_size(panel_draw, "Ag", body_font)[1] + 6
    section_height = _text_size(panel_draw, "Ag", section_font)[1] + 8
    title_height = _text_size(panel_draw, "Ag", title_font)[1] + 10

    text_height = 32
    for kind, text in panel_lines:
        if kind == "spacer":
            text_height += 10
            continue
        font = title_font if kind == "title" else (section_font if kind == "section" else body_font)
        max_width = panel_width - 56
        wrapped = _wrap_text(panel_draw, text, font=font, max_width=max_width)
        if kind == "title":
            text_height += title_height * max(len(wrapped), 1)
        elif kind == "section":
            text_height += section_height * max(len(wrapped), 1)
        else:
            text_height += line_height * max(len(wrapped), 1)
    text_height += 24

    canvas_height = max(display_image.height, text_height)
    canvas_width = display_image.width + panel_width
    canvas = Image.new("RGB", (canvas_width, canvas_height), PANEL_BG)
    canvas.paste(display_image, (0, 0))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle((display_image.width, 0, canvas_width - 1, canvas_height - 1), fill=PANEL_BG, outline=PANEL_BORDER, width=2)
    draw.line((display_image.width, 0, display_image.width, canvas_height), fill=PANEL_BORDER, width=2)

    y = 28
    x = display_image.width + 28
    for kind, text in panel_lines:
        if kind == "spacer":
            y += 10
            continue
        font = title_font if kind == "title" else (section_font if kind == "section" else body_font)
        fill = TEXT_COLOR if kind in {"title", "section"} else MUTED_COLOR
        max_width = panel_width - 56
        for chunk in _wrap_text(draw, text, font=font, max_width=max_width):
            draw.text((x, y), chunk, font=font, fill=fill)
            if kind == "title":
                y += title_height
            elif kind == "section":
                y += section_height
            else:
                y += line_height

    footer_font = _load_font(14)
    footer = "Image labels show the canonical points actually consumed by the current mapper."
    footer_width, footer_height = _text_size(draw, footer, footer_font)
    footer_x = display_image.width + 28
    footer_y = canvas_height - footer_height - 18
    draw.text((footer_x, footer_y), footer, font=footer_font, fill=MUTED_COLOR)
    _ = footer_width
    return canvas


def main() -> int:
    args = parse_args()
    if args.fps <= 0.0:
        raise SystemExit("--fps must be > 0.")
    if args.human_min_visibility < 0.0:
        raise SystemExit("--human-min-visibility must be >= 0.")
    if args.human_max_long_side < 0:
        raise SystemExit("--human-max-long-side must be >= 0.")

    image_path = args.image.resolve()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    out_dir = (args.out_dir or (ROOT / "outputs" / "debug_image" / image_path.stem)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime = HumanPoseRuntimeConfig(
        min_visibility=float(args.human_min_visibility),
        task_model_path=args.human_model,
        resize_long_side=(None if args.human_max_long_side == 0 else int(args.human_max_long_side)),
    )

    try:
        inference = infer_single_image(image_path, runtime)
    except HumanPoseRuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    frame = {
        "t": 0.0,
        "keypoints": inference["image_keypoints"],
        "world_keypoints": inference["world_keypoints"],
        "source_frame_path": str(image_path),
        "detected": bool(inference["detected"]),
    }
    sequence = {
        "name": image_path.stem,
        "schema": "human_mediapipe",
        "fps": float(args.fps),
        "frames": [frame],
    }

    mapper = ActionCommandMapper(
        ActionCommandMapperConfig(
            mapping_strategy=args.mapping_strategy,
            emit_navigation=False,
            preserve_frame_steps=True,
        )
    )
    exported = mapper.export_sequence(sequence)
    mapper.write_export(exported, out_dir, prefix=image_path.stem)

    canonical_keypoints = canonicalize_keypoints(frame["keypoints"], schema="human_mediapipe")
    canonical_world_keypoints = canonicalize_keypoints(frame["world_keypoints"], schema="human_mediapipe")
    pose = mapper._extract_human_pose(
        canonical_keypoints,
        timestamp=0.0,
        prev_pose=None,
        world_keypoints=canonical_world_keypoints,
    )
    command = mapper._human_pose_to_command(pose, None)
    unified_segment = mapper._command_frame_to_unified_segment(command, fps=float(args.fps))
    neck_command = mapper._segment_to_neck_command(unified_segment)
    wing_pose = mapper._segment_to_wing_pose(unified_segment)

    robot_motion = exported.get("robot_motion", {})
    first_step = None
    if isinstance(robot_motion, dict):
        steps = robot_motion.get("steps")
        if isinstance(steps, list) and steps:
            first_step = steps[0]

    debug_json_path = out_dir / f"{image_path.stem}_debug.json"
    debug_image_path = out_dir / f"{image_path.stem}_debug_overlay.png"

    debug_payload = {
        "image_path": str(image_path),
        "mapping_strategy": args.mapping_strategy,
        "fps": float(args.fps),
        "runtime_config": {
            "min_visibility": runtime.min_visibility,
            "task_model_path": str(Path(runtime.task_model_path or DEFAULT_POSE_LANDMARKER_TASK)),
            "resize_long_side": runtime.resize_long_side,
        },
        "mediapipe": {
            "backend": inference["backend"],
            "detected": bool(inference["detected"]),
            "source_image_size": {
                "width": int(inference["source_width"]),
                "height": int(inference["source_height"]),
            },
            "inference_image_size": {
                "width": int(inference["inference_width"]),
                "height": int(inference["inference_height"]),
            },
            "core_image_keypoints": _serialize_keypoint_payload(
                inference["image_keypoints"],
                width=int(inference["source_width"]),
                height=int(inference["source_height"]),
            ),
            "world_keypoints": _serialize_keypoint_payload(inference["world_keypoints"]),
            "notes": [
                "neck is the midpoint of left_shoulder and right_shoulder.",
                "left_eye and right_eye are averaged from MediaPipe eye landmarks.",
                "robot left wing follows human right arm; robot right wing follows human left arm.",
            ],
        },
        "human_pose_features": asdict(pose),
        "command_frame": asdict(command),
        "command_breakdown": build_command_breakdown(
            pose,
            command,
            config=mapper.config,
            mapping_strategy=args.mapping_strategy,
        ),
        "unified_segment": unified_segment,
        "robot_step": {
            "neck": neck_command,
            "pose": wing_pose,
            "first_exported_step": first_step,
        },
        "robot_breakdown": build_robot_breakdown(
            mapper,
            command,
            neck_command,
            wing_pose,
        ),
        "export_files": {
            "action_commands_json": str(out_dir / f"{image_path.stem}_action_commands.json"),
            "action_channels_txt": str(out_dir / f"{image_path.stem}_action_channels.txt"),
            "robot_commands_json": str(out_dir / f"{image_path.stem}_robot_commands.json"),
            "debug_json": str(debug_json_path),
            "debug_overlay_png": str(debug_image_path),
        },
    }
    debug_json_path.write_text(json.dumps(debug_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    debug_image = render_debug_image(
        source_image=inference["source_image"],
        image_keypoints=inference["image_keypoints"],
        detected=bool(inference["detected"]),
        backend=str(inference["backend"]),
        runtime=runtime,
        fps=float(args.fps),
        mapping_strategy=args.mapping_strategy,
        pose=pose,
        command=command,
        neck_command=neck_command,
        wing_pose=wing_pose,
        source_width=int(inference["source_width"]),
        source_height=int(inference["source_height"]),
        inference_width=int(inference["inference_width"]),
        inference_height=int(inference["inference_height"]),
        max_display_long_side=int(args.max_display_long_side),
    )
    debug_image.save(debug_image_path)

    print(json.dumps(debug_payload["export_files"], indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
