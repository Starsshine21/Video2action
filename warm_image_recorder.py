#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def normalize_capture_timestamp(stamp: float, *, saved_at: float) -> tuple[float, str]:
    try:
        value = float(stamp)
    except (TypeError, ValueError):
        return saved_at, "save_time"
    if 946684800.0 <= value <= saved_at + 86400.0:
        return value, "ros_header"
    return saved_at, "save_time"


class WarmImageRecorder(Node):
    def __init__(
        self,
        *,
        output_dir: Path,
        fps: float,
        topic_name: str,
        ready_file: Path,
        control_file: Path,
        state_file: Path,
        poll_seconds: float,
    ):
        super().__init__("warm_image_recorder")
        self.default_output_dir = output_dir.resolve()
        self.default_fps = float(fps)
        self.topic_name = topic_name
        self.ready_file = ready_file.resolve()
        self.control_file = control_file.resolve()
        self.state_file = state_file.resolve()
        self.bridge = CvBridge()
        self.subscription = None
        self.subscription_probe_timer = None
        self.control_timer = self.create_timer(max(0.05, float(poll_seconds)), self._poll_control_file)
        self._unsupported_topic_logged = False
        self._topic_ready = False
        self._ready_at: float | None = None
        self._status = "starting"
        self._error_message: str | None = None
        self._request_id: str | None = None
        self._recording_enabled = False
        self._capture_started_logged = False
        self._current_output_dir = self.default_output_dir
        self._current_fps = self.default_fps
        self._session_image_paths: list[str] = []
        self._latest_video_path: str | None = None
        self._recording_name: str | None = None
        self._session_dir: Path | None = None
        self._images_dir: Path | None = None
        self._session_manifest_path: Path | None = None
        self._total_frames = 0
        self._saved_frames = 0
        self._failed_frames = 0
        self._first_frame_time: float | None = None
        self._last_frame_time: float | None = None
        self._record_requested_at: float | None = None
        self._record_started_at: float | None = None
        self._record_finished_at: float | None = None

        self._ensure_subscription()
        if self.subscription is None:
            self.subscription_probe_timer = self.create_timer(0.1, self._ensure_subscription)
        self._persist_state()
        self.get_logger().info(f"待命录制器已启动，等待 {topic_name} 图像...")

    def _lookup_topic_types(self):
        for name, types in self.get_topic_names_and_types():
            if name == self.topic_name:
                return types
        return None

    def _ensure_subscription(self):
        if self.subscription is not None:
            if self.subscription_probe_timer is not None:
                self.subscription_probe_timer.cancel()
                self.subscription_probe_timer = None
            return

        topic_types = self._lookup_topic_types()
        if not topic_types:
            return

        if "sensor_msgs/msg/CompressedImage" in topic_types:
            self.subscription = self.create_subscription(
                CompressedImage,
                self.topic_name,
                self.image_callback_compressed,
                10,
            )
        elif "sensor_msgs/msg/Image" in topic_types:
            self.subscription = self.create_subscription(
                Image,
                self.topic_name,
                self.image_callback,
                10,
            )
        elif not self._unsupported_topic_logged:
            self._unsupported_topic_logged = True
            self.get_logger().error(f"话题 {self.topic_name} 不是支持的图像话题: {topic_types}")
            return

        if self.subscription is not None and self.subscription_probe_timer is not None:
            self.subscription_probe_timer.cancel()
            self.subscription_probe_timer = None

    def _mark_ready(self):
        if self._topic_ready:
            return
        self._topic_ready = True
        self._ready_at = time.time()
        write_json_atomic(
            self.ready_file,
            {
                "topic": self.topic_name,
                "ready_at": self._ready_at,
                "pid": os.getpid(),
            },
        )
        if self._status == "starting":
            self._status = "idle"
        self._persist_state()
        self.get_logger().info(f"待命录制器已收到首帧：{self.topic_name}")

    def _load_control(self) -> dict | None:
        if not self.control_file.exists():
            return None
        try:
            payload = json.loads(self.control_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.get_logger().error(f"控制文件读取失败: {exc}")
            self.control_file.unlink(missing_ok=True)
            return None
        if not isinstance(payload, dict):
            self.get_logger().error("控制文件不是 JSON object，已忽略。")
            self.control_file.unlink(missing_ok=True)
            return None
        self.control_file.unlink(missing_ok=True)
        return payload

    def _poll_control_file(self):
        payload = self._load_control()
        if payload is None:
            return

        action = str(payload.get("action") or "").strip().lower()
        if action == "start":
            self._handle_start(payload)
            return
        if action == "stop":
            self._handle_stop(payload)
            return
        self.get_logger().error(f"未知控制动作: {action!r}")

    def _handle_start(self, payload: dict):
        if self._recording_enabled:
            self.get_logger().warn("收到 start，但当前仍在录制，已忽略。")
            return

        output_dir = Path(str(payload.get("output_dir") or self.default_output_dir)).resolve()
        recording_name = str(payload.get("recording_name") or datetime.now().strftime("recording_%Y%m%d_%H%M%S"))
        request_id = str(payload.get("request_id") or f"{int(time.time() * 1000)}")
        fps_value = payload.get("fps")
        fps = float(fps_value) if isinstance(fps_value, (int, float)) and float(fps_value) > 0.0 else self.default_fps

        session_dir = output_dir / recording_name
        images_dir = session_dir / "frames"
        images_dir.mkdir(parents=True, exist_ok=True)

        self._request_id = request_id
        self._current_output_dir = output_dir
        self._current_fps = fps
        self._recording_name = recording_name
        self._session_dir = session_dir
        self._images_dir = images_dir
        self._session_manifest_path = session_dir / "recording_session.json"
        self._session_image_paths = []
        self._latest_video_path = None
        self._total_frames = 0
        self._saved_frames = 0
        self._failed_frames = 0
        self._first_frame_time = None
        self._last_frame_time = None
        self._record_requested_at = time.time()
        self._record_started_at = self._record_requested_at
        self._record_finished_at = None
        self._capture_started_logged = False
        self._recording_enabled = True
        self._status = "armed"
        self._error_message = None
        self._persist_state()
        self.get_logger().info(f"待命录制器已进入录制待命: {recording_name}")

    def _handle_stop(self, payload: dict):
        request_id = str(payload.get("request_id") or "")
        if self._request_id and request_id and request_id != self._request_id:
            self.get_logger().warn(f"收到 stop，但 request_id 不匹配: {request_id}")
            return
        self._finish_session()

    def _message_stamp_seconds(self, msg):
        header = getattr(msg, "header", None)
        stamp = getattr(header, "stamp", None)
        sec = getattr(stamp, "sec", 0)
        nanosec = getattr(stamp, "nanosec", 0)
        if sec or nanosec:
            return float(sec) + float(nanosec) / 1_000_000_000.0
        return time.time()

    def _estimated_capture_fps(self):
        if self._saved_frames <= 1 or self._first_frame_time is None or self._last_frame_time is None:
            return None
        duration = self._last_frame_time - self._first_frame_time
        if duration <= 0.0:
            return None
        return (self._saved_frames - 1) / duration

    def _state_payload(self) -> dict:
        payload = {
            "status": self._status,
            "topic": self.topic_name,
            "ready": self._topic_ready,
            "ready_at": self._ready_at,
            "pid": os.getpid(),
            "request_id": self._request_id,
            "recording_name": self._recording_name,
            "output_dir": str(self._current_output_dir),
            "requested_record_fps": self._current_fps,
            "frame_count": self._saved_frames,
            "failed_frames": self._failed_frames,
            "capture_fps": self._estimated_capture_fps(),
            "record_requested_at": self._record_requested_at,
            "record_started_at": self._record_started_at,
            "record_finished_at": self._record_finished_at,
            "first_frame_time": self._first_frame_time,
            "last_frame_time": self._last_frame_time,
        }
        if self._session_dir is not None:
            payload["session_dir"] = str(self._session_dir)
        if self._images_dir is not None:
            payload["frames_dir"] = str(self._images_dir)
        if self._session_manifest_path is not None:
            payload["manifest_path"] = str(self._session_manifest_path)
        if self._latest_video_path:
            payload["video_path"] = self._latest_video_path
        if self._error_message:
            payload["error"] = self._error_message
        return payload

    def _persist_state(self) -> None:
        write_json_atomic(self.state_file, self._state_payload())

    def _write_session_manifest(self) -> None:
        if self._session_manifest_path is None:
            return
        payload = {
            "recording_name": self._recording_name,
            "session_dir": str(self._session_dir) if self._session_dir is not None else None,
            "frames_dir": str(self._images_dir) if self._images_dir is not None else None,
            "topic": self.topic_name,
            "requested_record_fps": self._current_fps,
            "frame_count": self._saved_frames,
            "failed_frames": self._failed_frames,
            "capture_fps": self._estimated_capture_fps(),
            "record_started_at": self._record_started_at,
            "record_finished_at": self._record_finished_at,
            "first_frame_time": self._first_frame_time,
            "last_frame_time": self._last_frame_time,
            "request_id": self._request_id,
        }
        write_json_atomic(self._session_manifest_path, payload)

    def _finish_session(self) -> None:
        if self._recording_name is None:
            self._status = "idle" if self._topic_ready else "starting"
            self._persist_state()
            return

        self._recording_enabled = False
        self._record_finished_at = time.time()
        self._write_session_manifest()
        self._status = "finished"
        self._persist_state()
        if self._saved_frames > 0 and self._images_dir is not None:
            self.get_logger().info(f"待命录制器结束录制，已保存 {self._saved_frames} 帧到 {self._images_dir}")
        else:
            self.get_logger().warn(f"待命录制器结束录制，但没有保存到任何帧。")

    def _save_frame(self, cv_image, *, stamp: float):
        if not self._recording_enabled or self._images_dir is None:
            return

        tmp_path = None
        try:
            saved_at = time.time()
            capture_timestamp, capture_source = normalize_capture_timestamp(stamp, saved_at=saved_at)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"frame_{self._total_frames:06d}_{timestamp}.jpg"
            filepath = self._images_dir / filename
            ok, encoded = cv2.imencode(".jpg", cv_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("cv2.imencode failed for recording frame")
            tmp_path = filepath.with_suffix(filepath.suffix + ".tmp")
            tmp_path.write_bytes(encoded.tobytes())
            tmp_path.replace(filepath)
            write_json_atomic(
                filepath.with_suffix(filepath.suffix + ".json"),
                {
                    "frame_index": int(self._total_frames),
                    "image": filepath.name,
                    "capture_timestamp": round(capture_timestamp, 6),
                    "capture_timestamp_source": capture_source,
                    "saved_at": round(saved_at, 6),
                    "raw_ros_stamp": round(float(stamp), 6),
                },
            )
            self._session_image_paths.append(str(filepath))
            if self._first_frame_time is None:
                self._first_frame_time = capture_timestamp
                self._status = "recording"
            self._last_frame_time = capture_timestamp
            self._total_frames += 1
            self._saved_frames += 1
            if not self._capture_started_logged:
                self._capture_started_logged = True
                self.get_logger().info(f"待命录制器开始保存图像，首帧: {filepath}")
            self._persist_state()
        except Exception as exc:
            self._failed_frames += 1
            self._error_message = str(exc)
            self._status = "failed"
            self._persist_state()
            self.get_logger().error(f"保存图像失败: {exc}")
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self._mark_ready()
            self._save_frame(cv_image, stamp=self._message_stamp_seconds(msg))
        except Exception as exc:
            self._failed_frames += 1
            self.get_logger().error(f"Failed to process Image message: {exc}")

    def image_callback_compressed(self, msg):
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if cv_image is None:
                self._failed_frames += 1
                self.get_logger().error("Failed to decode compressed image.")
                return
            self._mark_ready()
            self._save_frame(cv_image, stamp=self._message_stamp_seconds(msg))
        except Exception as exc:
            self._failed_frames += 1
            self.get_logger().error(f"Failed to process CompressedImage message: {exc}")

    def shutdown(self):
        if self._recording_enabled:
            self._finish_session()
        self.destroy_node()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keep a ROS image subscription warm and record on demand.")
    parser.add_argument("--output-dir", type=Path, default=Path("./recording"), help="Default output directory.")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested record fps written into manifests.")
    parser.add_argument("--topic", type=str, default="/image_web", help="Subscribed image topic.")
    parser.add_argument("--ready-file", type=Path, required=True, help="File written after the first frame arrives.")
    parser.add_argument("--control-file", type=Path, required=True, help="Control JSON file watched for start/stop requests.")
    parser.add_argument("--state-file", type=Path, required=True, help="Recorder state JSON path.")
    parser.add_argument("--poll-seconds", type=float, default=0.1, help="How often to poll the control file.")
    return parser.parse_args()


def main(args=None):
    parsed = parse_args()
    if parsed.fps <= 0.0:
        raise SystemExit("--fps must be > 0.")
    if parsed.poll_seconds <= 0.0:
        raise SystemExit("--poll-seconds must be > 0.")

    rclpy.init(args=args if args is not None else sys.argv)
    recorder = WarmImageRecorder(
        output_dir=parsed.output_dir,
        fps=parsed.fps,
        topic_name=parsed.topic,
        ready_file=parsed.ready_file,
        control_file=parsed.control_file,
        state_file=parsed.state_file,
        poll_seconds=parsed.poll_seconds,
    )
    try:
        rclpy.spin(recorder)
    except KeyboardInterrupt:
        recorder.get_logger().info("Keyboard interrupt received.")
    finally:
        recorder.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
