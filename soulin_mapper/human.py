from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Callable
import uuid

import numpy as np
from PIL import Image


class HumanPoseRuntimeError(RuntimeError):
    pass


DEFAULT_POSE_LANDMARKER_TASK = (
    Path(__file__).resolve().parents[1] / "models" / "mediapipe" / "pose_landmarker_lite.task"
)
HUMAN_INFERENCE_DAEMON_ROOT = Path(__file__).resolve().parents[1] / ".human_inference_daemon"
HUMAN_INFERENCE_DAEMON_REQUESTS_DIR = HUMAN_INFERENCE_DAEMON_ROOT / "requests"
HUMAN_INFERENCE_DAEMON_RESPONSES_DIR = HUMAN_INFERENCE_DAEMON_ROOT / "responses"
HUMAN_INFERENCE_DAEMON_READY_FILE = HUMAN_INFERENCE_DAEMON_ROOT / "ready.json"
HUMAN_INFERENCE_DAEMON_STATE_FILE = HUMAN_INFERENCE_DAEMON_ROOT / "state.json"
HUMAN_INFERENCE_DAEMON_PID_FILE = HUMAN_INFERENCE_DAEMON_ROOT / "daemon.pid"
HUMAN_INFERENCE_DAEMON_LEGACY_PID_FILE = Path(__file__).resolve().parents[1] / "human_inference_daemon.pid"


@dataclass(frozen=True)
class HumanPoseRuntimeConfig:
    min_visibility: float = 0.35
    carry_forward_missing: bool = True
    model_complexity: int = 1
    task_model_path: str | Path | None = None
    resize_long_side: int | None = 512


class PersistentHumanPoseRunner:
    def __init__(self, runtime: HumanPoseRuntimeConfig):
        self.runtime = runtime
        self.mp = _require_mediapipe()
        self.backend = "tasks" if _can_use_tasks_backend(runtime) else "legacy"
        self.landmarker = None
        self.pose = None
        if self.backend == "tasks":
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

            model_path = Path(runtime.task_model_path or DEFAULT_POSE_LANDMARKER_TASK)
            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=VisionTaskRunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_segmentation_masks=False,
            )
            self.landmarker = vision.PoseLandmarker.create_from_options(options)
        else:
            self.pose = self.mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=runtime.model_complexity,
                smooth_landmarks=False,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def process_chunk(
        self,
        frame_paths: list[Path],
        *,
        fps: float,
        start_index: int,
        progress_callback: Callable[[int, int, Path], None] | None = None,
    ) -> list[dict]:
        frames: list[dict] = []
        previous_payload: dict[str, dict[str, list[float]]] | None = None
        total = len(frame_paths)
        for index, frame_path in enumerate(frame_paths):
            rgb = _load_rgb_frame(frame_path, resize_long_side=self.runtime.resize_long_side)
            image_landmarks: list[Any] | None = None
            world_landmarks: list[Any] | None = None
            if self.backend == "tasks":
                mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
                result = self.landmarker.detect(mp_image)
                if result.pose_landmarks:
                    image_landmarks = list(result.pose_landmarks[0])
                if result.pose_world_landmarks:
                    world_landmarks = list(result.pose_world_landmarks[0])
                if _should_retry_full_resolution(
                    resize_long_side=self.runtime.resize_long_side,
                    image_landmarks=image_landmarks,
                    world_landmarks=world_landmarks,
                ):
                    retry_rgb = _load_rgb_frame(frame_path, resize_long_side=None)
                    retry_result = self.landmarker.detect(
                        self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=retry_rgb)
                    )
                    if retry_result.pose_landmarks:
                        image_landmarks = list(retry_result.pose_landmarks[0])
                    if retry_result.pose_world_landmarks:
                        world_landmarks = list(retry_result.pose_world_landmarks[0])
            else:
                result = self.pose.process(rgb)
                if result.pose_landmarks is not None:
                    image_landmarks = list(result.pose_landmarks.landmark)
                if result.pose_world_landmarks is not None:
                    world_landmarks = list(result.pose_world_landmarks.landmark)
                if _should_retry_full_resolution(
                    resize_long_side=self.runtime.resize_long_side,
                    image_landmarks=image_landmarks,
                    world_landmarks=world_landmarks,
                ):
                    retry_rgb = _load_rgb_frame(frame_path, resize_long_side=None)
                    retry_result = self.pose.process(retry_rgb)
                    if retry_result.pose_landmarks is not None:
                        image_landmarks = list(retry_result.pose_landmarks.landmark)
                    if retry_result.pose_world_landmarks is not None:
                        world_landmarks = list(retry_result.pose_world_landmarks.landmark)
            keypoints, world_keypoints, detected = _build_human_frame_payload(
                image_landmarks=image_landmarks,
                world_landmarks=world_landmarks,
                min_visibility=self.runtime.min_visibility,
                carry_forward_missing=self.runtime.carry_forward_missing,
                previous_payload=previous_payload,
            )
            if keypoints:
                previous_payload = {
                    "keypoints": dict(keypoints),
                    "world_keypoints": dict(world_keypoints),
                }
            frames.append(
                {
                    "t": round((start_index + index) / fps, 6),
                    "keypoints": keypoints,
                    "world_keypoints": world_keypoints,
                    "source_frame_path": str(frame_path),
                    "detected": detected,
                }
            )
            if progress_callback is not None:
                progress_callback(index + 1, total, frame_path)
        return frames

    def close(self) -> None:
        if self.landmarker is not None:
            self.landmarker.close()
        if self.pose is not None:
            self.pose.close()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_pid_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _pid_is_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def human_inference_daemon_available() -> bool:
    if os.environ.get("VIDEO2ACT_HUMAN_DAEMON_PROCESS") == "1":
        return False
    if os.environ.get("VIDEO2ACT_USE_HUMAN_DAEMON", "1").strip().lower() in {"0", "false", "no"}:
        return False
    pid = _read_pid_file(HUMAN_INFERENCE_DAEMON_PID_FILE)
    if not _pid_is_alive(pid):
        pid = _read_pid_file(HUMAN_INFERENCE_DAEMON_LEGACY_PID_FILE)
    if not _pid_is_alive(pid):
        return False
    ready = _load_json(HUMAN_INFERENCE_DAEMON_READY_FILE)
    if not isinstance(ready, dict):
        return False
    state = _load_json(HUMAN_INFERENCE_DAEMON_STATE_FILE)
    if isinstance(state, dict) and str(state.get("status", "")).strip().lower() == "failed":
        return False
    return True


def human_inference_daemon_capacity() -> int:
    if not human_inference_daemon_available():
        return 0
    state = _load_json(HUMAN_INFERENCE_DAEMON_STATE_FILE)
    if isinstance(state, dict):
        runner_count = state.get("runner_count")
        if isinstance(runner_count, int) and runner_count > 0:
            return runner_count
    ready = _load_json(HUMAN_INFERENCE_DAEMON_READY_FILE)
    if isinstance(ready, dict):
        runner_count = ready.get("runner_count")
        if isinstance(runner_count, int) and runner_count > 0:
            return runner_count
    return 1


def _runtime_config_to_payload(runtime: HumanPoseRuntimeConfig) -> dict[str, Any]:
    return {
        "min_visibility": float(runtime.min_visibility),
        "carry_forward_missing": bool(runtime.carry_forward_missing),
        "model_complexity": int(runtime.model_complexity),
        "task_model_path": (None if runtime.task_model_path is None else str(Path(runtime.task_model_path))),
        "resize_long_side": (None if runtime.resize_long_side is None else int(runtime.resize_long_side)),
    }


def _wait_for_daemon_response(response_path: Path, *, timeout: float = 300.0) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        payload = _load_json(response_path)
        if isinstance(payload, dict):
            return payload
        if time.monotonic() >= deadline:
            raise HumanPoseRuntimeError(f"Timed out waiting for human inference daemon response: {response_path.name}")
        time.sleep(0.02)


def _iter_human_mediapipe_frame_batches_via_daemon(
    indexed_chunks: list[tuple[int, int, list[Path]]],
    *,
    fps: float,
    name: str,
    runtime: HumanPoseRuntimeConfig,
    max_inflight: int = 1,
):
    HUMAN_INFERENCE_DAEMON_REQUESTS_DIR.mkdir(parents=True, exist_ok=True)
    HUMAN_INFERENCE_DAEMON_RESPONSES_DIR.mkdir(parents=True, exist_ok=True)
    previous_keypoints: dict[str, dict[str, list[float]]] | None = None
    pending: dict[int, Path] = {}
    next_submit = 0
    next_yield = 0
    inflight_limit = max(1, int(max_inflight))
    while next_yield < len(indexed_chunks):
        while next_submit < len(indexed_chunks) and len(pending) < inflight_limit:
            chunk_index, start_index, chunk_paths = indexed_chunks[next_submit]
            request_id = f"{int(time.time() * 1000)}_{chunk_index}_{uuid.uuid4().hex}"
            response_path = HUMAN_INFERENCE_DAEMON_RESPONSES_DIR / f"{request_id}.json"
            request_path = HUMAN_INFERENCE_DAEMON_REQUESTS_DIR / f"{request_id}.json"
            request_payload = {
                "request_id": request_id,
                "chunk_index": int(chunk_index),
                "start_index": int(start_index),
                "fps": float(fps),
                "name": name,
                "frame_paths": [str(path) for path in chunk_paths],
                "runtime_config": _runtime_config_to_payload(runtime),
            }
            _write_json_atomic(request_path, request_payload)
            pending[chunk_index] = response_path
            next_submit += 1

        chunk_index, _start_index, _chunk_paths = indexed_chunks[next_yield]
        response_path = pending[chunk_index]
        response = _wait_for_daemon_response(response_path)
        try:
            status = str(response.get("status", "")).strip().lower()
            if status != "ok":
                raise HumanPoseRuntimeError(str(response.get("error") or "human inference daemon failed"))
            frames = response.get("frames")
            if not isinstance(frames, list):
                raise HumanPoseRuntimeError("human inference daemon returned invalid frames payload")
            previous_keypoints = _fill_missing_frames_across_chunks(
                frames,
                previous_keypoints=previous_keypoints,
                carry_forward_missing=runtime.carry_forward_missing,
            )
            yield frames
        finally:
            response_path.unlink(missing_ok=True)
            pending.pop(chunk_index, None)
            next_yield += 1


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


def _load_rgb_frame(frame_path: Path, *, resize_long_side: int | None) -> np.ndarray:
    last_error: Exception | None = None
    for attempt in range(8):
        try:
            with Image.open(frame_path) as image:
                rgb_image = image.convert("RGB")
                if resize_long_side is not None and resize_long_side > 0:
                    width, height = rgb_image.size
                    longest_side = max(width, height)
                    if longest_side > resize_long_side:
                        scale = float(resize_long_side) / float(longest_side)
                        resized_width = max(1, int(round(width * scale)))
                        resized_height = max(1, int(round(height * scale)))
                        resampling = getattr(Image, "Resampling", Image).LANCZOS
                        rgb_image = rgb_image.resize((resized_width, resized_height), resampling)
                return np.asarray(rgb_image)
        except (OSError, ValueError) as exc:
            last_error = exc
            if attempt < 7:
                time.sleep(0.05)
                continue
            break
    raise HumanPoseRuntimeError(f"failed to load image frame {frame_path}: {last_error}") from last_error


def _should_retry_full_resolution(
    *,
    resize_long_side: int | None,
    image_landmarks: list[Any] | None,
    world_landmarks: list[Any] | None,
) -> bool:
    return resize_long_side is not None and resize_long_side > 0 and image_landmarks is None and world_landmarks is None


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


def _build_human_keypoints_from_image_landmarks(
    image_landmarks: list[Any],
    *,
    min_visibility: float,
) -> dict[str, list[float]]:
    left_eye = _landmark_triplet(image_landmarks, 1, 2, 3)
    right_eye = _landmark_triplet(image_landmarks, 4, 5, 6)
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


def _build_human_frame_payload(
    *,
    image_landmarks: list[Any] | None,
    world_landmarks: list[Any] | None,
    min_visibility: float,
    carry_forward_missing: bool,
    previous_payload: dict[str, dict[str, list[float]]] | None,
) -> tuple[dict[str, list[float]], dict[str, list[float]], bool]:
    keypoints = (
        _build_human_keypoints_from_image_landmarks(image_landmarks, min_visibility=min_visibility)
        if image_landmarks is not None
        else {}
    )
    world_keypoints = (
        _build_human_keypoints_from_world_landmarks(world_landmarks, min_visibility=min_visibility)
        if world_landmarks is not None
        else {}
    )
    if carry_forward_missing and previous_payload is not None:
        previous_image = previous_payload.get("keypoints", {})
        previous_world = previous_payload.get("world_keypoints", {})
        if isinstance(previous_image, dict):
            for name, point in previous_image.items():
                keypoints.setdefault(name, point)
        if isinstance(previous_world, dict):
            for name, point in previous_world.items():
                world_keypoints.setdefault(name, point)
    if keypoints:
        return keypoints, world_keypoints, True
    return {}, {}, False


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
    start_index: int = 0,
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
    previous_payload: dict[str, dict[str, list[float]]] | None = None
    try:
        for index, frame_path in enumerate(frame_paths):
            rgb = _load_rgb_frame(frame_path, resize_long_side=runtime.resize_long_side)
            result = pose.process(rgb)
            image_landmarks = list(result.pose_landmarks.landmark) if result.pose_landmarks is not None else None
            world_landmarks = list(result.pose_world_landmarks.landmark) if result.pose_world_landmarks is not None else None
            if _should_retry_full_resolution(
                resize_long_side=runtime.resize_long_side,
                image_landmarks=image_landmarks,
                world_landmarks=world_landmarks,
            ):
                retry_rgb = _load_rgb_frame(frame_path, resize_long_side=None)
                retry_result = pose.process(retry_rgb)
                image_landmarks = list(retry_result.pose_landmarks.landmark) if retry_result.pose_landmarks is not None else None
                world_landmarks = list(retry_result.pose_world_landmarks.landmark) if retry_result.pose_world_landmarks is not None else None
            keypoints, world_keypoints, detected = _build_human_frame_payload(
                image_landmarks=image_landmarks,
                world_landmarks=world_landmarks,
                min_visibility=runtime.min_visibility,
                carry_forward_missing=runtime.carry_forward_missing,
                previous_payload=previous_payload,
            )
            if keypoints:
                previous_payload = {
                    "keypoints": dict(keypoints),
                    "world_keypoints": dict(world_keypoints),
                }
            frames.append(
                {
                    "t": round((start_index + index) / fps, 6),
                    "keypoints": keypoints,
                    "world_keypoints": world_keypoints,
                    "source_frame_path": str(frame_path),
                    "detected": detected,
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
    start_index: int = 0,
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
    previous_payload: dict[str, dict[str, list[float]]] | None = None
    try:
        for index, frame_path in enumerate(frame_paths):
            rgb = _load_rgb_frame(frame_path, resize_long_side=runtime.resize_long_side)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(round(index * 1000.0 / fps))
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            image_landmarks = list(result.pose_landmarks[0]) if result.pose_landmarks else None
            world_landmarks = list(result.pose_world_landmarks[0]) if result.pose_world_landmarks else None
            if _should_retry_full_resolution(
                resize_long_side=runtime.resize_long_side,
                image_landmarks=image_landmarks,
                world_landmarks=world_landmarks,
            ):
                retry_rgb = _load_rgb_frame(frame_path, resize_long_side=None)
                retry_result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=retry_rgb),
                    timestamp_ms,
                )
                image_landmarks = list(retry_result.pose_landmarks[0]) if retry_result.pose_landmarks else None
                world_landmarks = list(retry_result.pose_world_landmarks[0]) if retry_result.pose_world_landmarks else None
            keypoints, world_keypoints, detected = _build_human_frame_payload(
                image_landmarks=image_landmarks,
                world_landmarks=world_landmarks,
                min_visibility=runtime.min_visibility,
                carry_forward_missing=runtime.carry_forward_missing,
                previous_payload=previous_payload,
            )
            if keypoints:
                previous_payload = {
                    "keypoints": dict(keypoints),
                    "world_keypoints": dict(world_keypoints),
                }
            frames.append(
                {
                    "t": round((start_index + index) / fps, 6),
                    "keypoints": keypoints,
                    "world_keypoints": world_keypoints,
                    "source_frame_path": str(frame_path),
                    "detected": detected,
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


def _load_human_sequence_chunk(
    frame_path_strings: list[str],
    *,
    fps: float,
    name: str,
    runtime: HumanPoseRuntimeConfig,
    start_index: int,
) -> list[dict[str, Any]]:
    frame_paths = [Path(path) for path in frame_path_strings]
    mp = _require_mediapipe()
    if _can_use_tasks_backend(runtime):
        sequence = _load_human_sequence_with_tasks(
            mp,
            frame_paths,
            fps=fps,
            name=name,
            runtime=runtime,
            start_index=start_index,
        )
    elif hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        sequence = _load_human_sequence_with_legacy_solutions(
            mp,
            frame_paths,
            fps=fps,
            name=name,
            runtime=runtime,
            start_index=start_index,
        )
    else:
        sequence = _load_human_sequence_with_tasks(
            mp,
            frame_paths,
            fps=fps,
            name=name,
            runtime=runtime,
            start_index=start_index,
        )
    return sequence["frames"]


def _fill_missing_frames_across_chunks(
    frames: list[dict[str, Any]],
    *,
    previous_keypoints: dict[str, dict[str, list[float]]] | None,
    carry_forward_missing: bool,
) -> dict[str, dict[str, list[float]]] | None:
    last_keypoints = previous_keypoints
    for frame in frames:
        keypoints = frame.get("keypoints")
        if isinstance(keypoints, dict) and keypoints:
            world_keypoints = frame.get("world_keypoints")
            if carry_forward_missing and last_keypoints is not None:
                previous_image = last_keypoints.get("keypoints", {})
                previous_world = last_keypoints.get("world_keypoints", {})
                if isinstance(previous_image, dict):
                    for name, point in previous_image.items():
                        keypoints.setdefault(name, point)
                if not isinstance(world_keypoints, dict):
                    world_keypoints = {}
                    frame["world_keypoints"] = world_keypoints
                if isinstance(previous_world, dict):
                    for name, point in previous_world.items():
                        world_keypoints.setdefault(name, point)
            last_keypoints = {
                "keypoints": dict(keypoints),
                "world_keypoints": (dict(world_keypoints) if isinstance(world_keypoints, dict) else {}),
            }
            continue
        if carry_forward_missing and last_keypoints is not None:
            frame["keypoints"] = dict(last_keypoints.get("keypoints", {}))
            frame["world_keypoints"] = dict(last_keypoints.get("world_keypoints", {}))
            frame["detected"] = True
    return last_keypoints


def iter_human_mediapipe_frame_batches_from_paths(
    frame_paths: list[Path],
    *,
    fps: float = 30.0,
    name: str | None = None,
    config: HumanPoseRuntimeConfig | None = None,
    workers: int = 1,
    chunk_size: int = 12,
):
    runtime = config or HumanPoseRuntimeConfig()
    if not frame_paths:
        raise HumanPoseRuntimeError("No frames provided.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0.")

    sequence_name = name or frame_paths[0].parent.name
    indexed_chunks: list[tuple[int, int, list[Path]]] = []
    for chunk_index, start_index in enumerate(range(0, len(frame_paths), chunk_size)):
        indexed_chunks.append((chunk_index, start_index, frame_paths[start_index : start_index + chunk_size]))

    previous_keypoints: dict[str, dict[str, list[float]]] | None = None
    effective_workers = max(1, int(workers))
    daemon_capacity = human_inference_daemon_capacity()
    if daemon_capacity > 0 and effective_workers <= daemon_capacity:
        yield from _iter_human_mediapipe_frame_batches_via_daemon(
            indexed_chunks,
            fps=fps,
            name=sequence_name,
            runtime=runtime,
            max_inflight=min(effective_workers, daemon_capacity),
        )
        return
    if effective_workers == 1 or len(indexed_chunks) == 1:
        mp = _require_mediapipe()
        use_tasks_backend = _can_use_tasks_backend(runtime)
        use_legacy_backend = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
        for _chunk_index, start_index, chunk_paths in indexed_chunks:
            if use_tasks_backend:
                batch_sequence = _load_human_sequence_with_tasks(
                    mp,
                    chunk_paths,
                    fps=fps,
                    name=sequence_name,
                    runtime=runtime,
                    start_index=start_index,
                )
            elif use_legacy_backend:
                batch_sequence = _load_human_sequence_with_legacy_solutions(
                    mp,
                    chunk_paths,
                    fps=fps,
                    name=sequence_name,
                    runtime=runtime,
                    start_index=start_index,
                )
            else:
                batch_sequence = _load_human_sequence_with_tasks(
                    mp,
                    chunk_paths,
                    fps=fps,
                    name=sequence_name,
                    runtime=runtime,
                    start_index=start_index,
                )
            frames = batch_sequence["frames"]
            previous_keypoints = _fill_missing_frames_across_chunks(
                frames,
                previous_keypoints=previous_keypoints,
                carry_forward_missing=runtime.carry_forward_missing,
            )
            yield frames
        return

    max_workers = min(effective_workers, len(indexed_chunks))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _load_human_sequence_chunk,
                [str(path) for path in chunk_paths],
                fps=fps,
                name=sequence_name,
                runtime=runtime,
                start_index=start_index,
            )
            for _chunk_index, start_index, chunk_paths in indexed_chunks
        ]
        for future in futures:
            frames = future.result()
            previous_keypoints = _fill_missing_frames_across_chunks(
                frames,
                previous_keypoints=previous_keypoints,
                carry_forward_missing=runtime.carry_forward_missing,
            )
            yield frames


def load_human_mediapipe_sequence(
    frames_dir: str | Path,
    *,
    fps: float = 30.0,
    name: str | None = None,
    config: HumanPoseRuntimeConfig | None = None,
    workers: int = 1,
    chunk_size: int = 12,
) -> dict[str, Any]:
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
        config=config,
        workers=workers,
        chunk_size=chunk_size,
    )


def load_human_mediapipe_sequence_from_paths(
    frame_paths: list[Path],
    *,
    fps: float = 30.0,
    name: str | None = None,
    config: HumanPoseRuntimeConfig | None = None,
    workers: int = 1,
    chunk_size: int = 12,
) -> dict[str, Any]:
    runtime = config or HumanPoseRuntimeConfig()
    if not frame_paths:
        raise HumanPoseRuntimeError("No frames provided.")
    sequence_name = name or frame_paths[0].parent.name
    frames: list[dict[str, Any]] = []
    for batch in iter_human_mediapipe_frame_batches_from_paths(
        frame_paths,
        fps=fps,
        name=sequence_name,
        config=runtime,
        workers=workers,
        chunk_size=chunk_size,
    ):
        frames.extend(batch)
    return {
        "name": sequence_name,
        "schema": "human_mediapipe",
        "fps": float(fps),
        "frames": frames,
    }
