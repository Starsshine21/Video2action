from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class HumanPoseRuntimeError(RuntimeError):
    pass


DEFAULT_POSE_LANDMARKER_TASK = (
    Path(__file__).resolve().parents[1] / "models" / "mediapipe" / "pose_landmarker_lite.task"
)


@dataclass(frozen=True)
class HumanPoseRuntimeConfig:
    min_visibility: float = 0.35
    carry_forward_missing: bool = True
    model_complexity: int = 1
    task_model_path: str | Path | None = None


def _require_mediapipe():
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
        Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
        Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
        import mediapipe as mp  # type: ignore
    except Exception as exc:  # pragma: no cover - exercised only when dependency is missing at runtime
        raise HumanPoseRuntimeError(
            "MediaPipe is not installed. Run `pip3 install mediapipe` before using --pose-backend human-mediapipe."
        ) from exc
    return mp


def ensure_human_mediapipe_ready() -> None:
    _require_mediapipe()


def _can_use_tasks_backend(runtime: HumanPoseRuntimeConfig) -> bool:
    model_path = Path(runtime.task_model_path or DEFAULT_POSE_LANDMARKER_TASK)
    if not model_path.exists():
        return False
    try:
        from mediapipe.tasks.python import vision  # noqa: F401
        from mediapipe.tasks.python.core.base_options import BaseOptions  # noqa: F401
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode  # noqa: F401
    except Exception:
        return False
    return True


def _landmark_triplet(landmarks: list[Any], *indices: int) -> tuple[float, float, float, float] | None:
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


def _world_point(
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


def _build_human_keypoints_from_world_landmarks(
    world_landmarks: list[Any],
    *,
    min_visibility: float,
) -> dict[str, list[float]]:
    left_eye = _landmark_triplet(world_landmarks, 1, 2, 3)
    right_eye = _landmark_triplet(world_landmarks, 4, 5, 6)
    left_shoulder = _world_point(world_landmarks, 11, min_visibility=min_visibility)
    right_shoulder = _world_point(world_landmarks, 12, min_visibility=min_visibility)
    keypoints = {
        "nose": _world_point(world_landmarks, 0, min_visibility=min_visibility),
        "left_eye": left_eye,
        "right_eye": right_eye,
        "left_ear": _world_point(world_landmarks, 7, min_visibility=min_visibility),
        "right_ear": _world_point(world_landmarks, 8, min_visibility=min_visibility),
        "left_shoulder": left_shoulder,
        "right_shoulder": right_shoulder,
        "left_elbow": _world_point(world_landmarks, 13, min_visibility=min_visibility),
        "right_elbow": _world_point(world_landmarks, 14, min_visibility=min_visibility),
        "left_front_paw": _world_point(world_landmarks, 15, min_visibility=min_visibility),
        "right_front_paw": _world_point(world_landmarks, 16, min_visibility=min_visibility),
        "left_hip": _world_point(world_landmarks, 23, min_visibility=min_visibility),
        "right_hip": _world_point(world_landmarks, 24, min_visibility=min_visibility),
        "left_knee": _world_point(world_landmarks, 25, min_visibility=min_visibility),
        "right_knee": _world_point(world_landmarks, 26, min_visibility=min_visibility),
        "left_back_paw": _world_point(world_landmarks, 27, min_visibility=min_visibility),
        "right_back_paw": _world_point(world_landmarks, 28, min_visibility=min_visibility),
        "neck": _midpoint(left_shoulder, right_shoulder),
    }
    return {name: [point[0], point[1], point[2], point[3]] for name, point in keypoints.items() if point is not None}


def _load_human_sequence_with_legacy_solutions(
    mp: Any,
    frame_paths: list[Path],
    *,
    fps: float,
    name: str,
    runtime: HumanPoseRuntimeConfig,
) -> dict[str, Any]:
    pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=runtime.model_complexity,
        smooth_landmarks=False,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frames: list[dict[str, Any]] = []
    previous_keypoints: dict[str, list[float]] | None = None
    try:
        for index, frame_path in enumerate(frame_paths):
            with Image.open(frame_path) as image:
                rgb = np.asarray(image.convert("RGB"))
            result = pose.process(rgb)
            if result.pose_world_landmarks is not None:
                keypoints = _build_human_keypoints_from_world_landmarks(
                    result.pose_world_landmarks.landmark,
                    min_visibility=runtime.min_visibility,
                )
            elif runtime.carry_forward_missing and previous_keypoints is not None:
                keypoints = dict(previous_keypoints)
            else:
                keypoints = {}
            if keypoints:
                previous_keypoints = dict(keypoints)
            frames.append(
                {
                    "t": round(index / fps, 6),
                    "keypoints": keypoints,
                    "source_frame_path": str(frame_path),
                    "detected": bool(keypoints),
                }
            )
    finally:
        pose.close()

    return {
        "name": name,
        "schema": "human_mediapipe",
        "fps": float(fps),
        "frames": frames,
    }


def _load_human_sequence_with_tasks(
    mp: Any,
    frame_paths: list[Path],
    *,
    fps: float,
    name: str,
    runtime: HumanPoseRuntimeConfig,
) -> dict[str, Any]:
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

    model_path = Path(runtime.task_model_path or DEFAULT_POSE_LANDMARKER_TASK)
    if not model_path.exists():
        raise HumanPoseRuntimeError(
            f"PoseLandmarker model not found at {model_path}. "
            "Download `pose_landmarker_lite.task` or pass `--human-model`."
        )

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    frames: list[dict[str, Any]] = []
    previous_keypoints: dict[str, list[float]] | None = None
    try:
        for index, frame_path in enumerate(frame_paths):
            with Image.open(frame_path) as image:
                rgb = np.asarray(image.convert("RGB"))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(round(index * 1000.0 / fps))
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.pose_world_landmarks:
                keypoints = _build_human_keypoints_from_world_landmarks(
                    result.pose_world_landmarks[0],
                    min_visibility=runtime.min_visibility,
                )
            elif runtime.carry_forward_missing and previous_keypoints is not None:
                keypoints = dict(previous_keypoints)
            else:
                keypoints = {}
            if keypoints:
                previous_keypoints = dict(keypoints)
            frames.append(
                {
                    "t": round(index / fps, 6),
                    "keypoints": keypoints,
                    "source_frame_path": str(frame_path),
                    "detected": bool(keypoints),
                }
            )
    finally:
        landmarker.close()

    return {
        "name": name,
        "schema": "human_mediapipe",
        "fps": float(fps),
        "frames": frames,
    }


def load_human_mediapipe_sequence(
    frames_dir: str | Path,
    *,
    fps: float = 30.0,
    name: str | None = None,
    config: HumanPoseRuntimeConfig | None = None,
) -> dict[str, Any]:
    runtime = config or HumanPoseRuntimeConfig()
    mp = _require_mediapipe()
    frames_path = Path(frames_dir)
    frame_paths = sorted(
        path for path in frames_path.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not frame_paths:
        raise HumanPoseRuntimeError(f"No frames found in {frames_path}")
    sequence_name = name or frames_path.name
    return load_human_mediapipe_sequence_from_paths(
        frame_paths,
        fps=fps,
        name=sequence_name,
        config=runtime,
    )


def load_human_mediapipe_sequence_from_paths(
    frame_paths: list[Path],
    *,
    fps: float = 30.0,
    name: str | None = None,
    config: HumanPoseRuntimeConfig | None = None,
) -> dict[str, Any]:
    runtime = config or HumanPoseRuntimeConfig()
    mp = _require_mediapipe()
    if not frame_paths:
        raise HumanPoseRuntimeError("No frames provided.")
    sequence_name = name or frame_paths[0].parent.name

    if _can_use_tasks_backend(runtime):
        return _load_human_sequence_with_tasks(
            mp,
            frame_paths,
            fps=fps,
            name=sequence_name,
            runtime=runtime,
        )
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        return _load_human_sequence_with_legacy_solutions(
            mp,
            frame_paths,
            fps=fps,
            name=sequence_name,
            runtime=runtime,
        )
    return _load_human_sequence_with_tasks(
        mp,
        frame_paths,
        fps=fps,
        name=sequence_name,
        runtime=runtime,
    )
