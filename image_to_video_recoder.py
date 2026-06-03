#!/usr/bin/env python3

import glob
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


class ImageToVideoRecorder(Node):
    def __init__(
        self,
        output_dir="./recording",
        fps=20.0,
        topic_name="/image_web",
        cleanup_delay=3.0,
        keep_images=False,
        merge_video=False,
        recording_name=None,
    ):
        super().__init__("image_to_video_recorder")

        self.output_dir = str(Path(output_dir).resolve())
        self.fps = float(fps)
        self.topic_name = topic_name
        self.cleanup_delay = max(0.0, float(cleanup_delay))
        self.keep_images = bool(keep_images)
        self.merge_video = bool(merge_video)
        self.latest_video_path = None
        self.session_image_paths = []
        self.capture_started_logged = False
        self.subscription = None
        self.subscription_probe_timer = None
        self._unsupported_topic_logged = False
        self.recording_name = str(recording_name or datetime.now().strftime("recording_%Y%m%d_%H%M%S"))
        self.session_dir = os.path.join(self.output_dir, self.recording_name)
        self.images_dir = os.path.join(self.session_dir, "frames")
        self.session_manifest_path = os.path.join(self.session_dir, "recording_session.json")
        os.makedirs(self.images_dir, exist_ok=True)

        self.bridge = CvBridge()

        self.total_frames = 0
        self.saved_frames = 0
        self.failed_frames = 0
        self.first_frame_time: float | None = None
        self.last_frame_time: float | None = None
        self.record_started_at = time.time()

        self._ensure_subscription()
        if self.subscription is None:
            self.subscription_probe_timer = self.create_timer(0.1, self._ensure_subscription)
        self.get_logger().info(f"录制器已启动，等待 {topic_name} 图像...")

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

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.save_frame(cv_image, stamp=self._message_stamp_seconds(msg))
        except Exception as exc:
            self.get_logger().error(f"Failed to process Image message: {exc}")
            self.failed_frames += 1

    def image_callback_compressed(self, msg):
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if cv_image is None:
                self.get_logger().error("Failed to decode compressed image.")
                self.failed_frames += 1
                return

            self.save_frame(cv_image, stamp=self._message_stamp_seconds(msg))
        except Exception as exc:
            self.get_logger().error(f"Failed to process CompressedImage message: {exc}")
            self.failed_frames += 1

    def _message_stamp_seconds(self, msg):
        header = getattr(msg, "header", None)
        stamp = getattr(header, "stamp", None)
        sec = getattr(stamp, "sec", 0)
        nanosec = getattr(stamp, "nanosec", 0)
        if sec or nanosec:
            return float(sec) + float(nanosec) / 1_000_000_000.0
        return time.time()

    def estimated_capture_fps(self):
        if self.saved_frames <= 1 or self.first_frame_time is None or self.last_frame_time is None:
            return None
        duration = self.last_frame_time - self.first_frame_time
        if duration <= 0.0:
            return None
        return (self.saved_frames - 1) / duration

    def write_session_manifest(self):
        capture_fps = self.estimated_capture_fps()
        payload = {
            "recording_name": self.recording_name,
            "session_dir": self.session_dir,
            "frames_dir": self.images_dir,
            "topic": self.topic_name,
            "requested_record_fps": self.fps,
            "frame_count": self.saved_frames,
            "failed_frames": self.failed_frames,
            "capture_fps": capture_fps,
            "record_started_at": self.record_started_at,
            "record_finished_at": time.time(),
            "first_frame_time": self.first_frame_time,
            "last_frame_time": self.last_frame_time,
        }
        Path(self.session_manifest_path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    def save_frame(self, cv_image, *, stamp):
        try:
            saved_at = time.time()
            capture_timestamp, capture_source = normalize_capture_timestamp(stamp, saved_at=saved_at)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"frame_{self.total_frames:06d}_{timestamp}.jpg"
            filepath = os.path.join(self.images_dir, filename)

            cv2.imwrite(filepath, cv_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_path = Path(filepath)
            write_json_atomic(
                frame_path.with_suffix(frame_path.suffix + ".json"),
                {
                    "frame_index": int(self.total_frames),
                    "image": frame_path.name,
                    "capture_timestamp": round(capture_timestamp, 6),
                    "capture_timestamp_source": capture_source,
                    "saved_at": round(saved_at, 6),
                    "raw_ros_stamp": round(float(stamp), 6),
                },
            )
            self.session_image_paths.append(filepath)
            if self.first_frame_time is None:
                self.first_frame_time = capture_timestamp
            self.last_frame_time = capture_timestamp

            self.total_frames += 1
            self.saved_frames += 1

            if not self.capture_started_logged:
                self.capture_started_logged = True
                self.get_logger().info(f"开始捕获图像，首帧已保存到 {filepath}")
        except Exception as exc:
            self.get_logger().error(f"Failed to save frame: {exc}")
            self.failed_frames += 1

    def merge_to_video(self):
        self.get_logger().info("=" * 60)
        self.get_logger().info("Merging frames into video.")

        image_files = list(self.session_image_paths)
        if not image_files:
            self.get_logger().error("No image files found.")
            return False

        total_count = len(image_files)
        self.get_logger().info(f"Found {total_count} frames.")

        batch_size = 300
        video_writer = None
        written_count = 0
        video_filepath = None

        try:
            for batch_start in range(0, total_count, batch_size):
                batch_end = min(batch_start + batch_size, total_count)
                batch_files = image_files[batch_start:batch_end]
                self.get_logger().info(f"Processing frames {batch_start + 1}-{batch_end}/{total_count}")

                for image_file in batch_files:
                    frame = cv2.imread(image_file)
                    if frame is None:
                        self.get_logger().warn(f"Could not read frame file: {image_file}")
                        continue

                    if video_writer is None:
                        height, width = frame.shape[:2]
                        self.get_logger().info(f"Video size: {width}x{height}")

                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        video_filename = f"video_{timestamp}.mp4"
                        video_filepath = os.path.join(self.output_dir, video_filename)
                        self.latest_video_path = video_filepath

                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        video_writer = cv2.VideoWriter(
                            video_filepath,
                            fourcc,
                            self.fps,
                            (width, height),
                            True,
                        )

                        if not video_writer.isOpened():
                            self.get_logger().error("Could not create video writer.")
                            self.get_logger().error("Check whether ffmpeg and codecs are installed.")
                            self.get_logger().error("Suggested package install: sudo apt-get install ffmpeg libavcodec-dev")
                            return False

                        self.get_logger().info(f"Video writer opened: {video_filepath}")

                    video_writer.write(frame)
                    written_count += 1
                    del frame

                import gc

                gc.collect()
                self.get_logger().info(f"Overall progress: {batch_end}/{total_count} ({batch_end / total_count * 100:.1f}%)")

            if video_writer:
                video_writer.release()
                self.get_logger().info(f"Video write complete: {written_count}/{total_count} frames")
                self.get_logger().info(f"Video file: {video_filepath}")

            return True
        except Exception as exc:
            self.get_logger().error(f"Video merge failed: {exc}")
            import traceback

            self.get_logger().error(traceback.format_exc())
            if video_writer:
                video_writer.release()
            return False
        finally:
            if video_writer:
                video_writer.release()
            import gc

            gc.collect()

    def cleanup_images(self):
        self.get_logger().info("Cleaning temporary frame files.")

        cleanup_files = glob.glob(os.path.join(self.images_dir, "*.jpg"))
        cleanup_files.extend(glob.glob(os.path.join(self.images_dir, "*.jpg.json")))
        if not cleanup_files:
            self.get_logger().info("No temporary frame files to clean.")
            return

        deleted_count = 0
        for image_file in cleanup_files:
            try:
                os.remove(image_file)
                deleted_count += 1
            except Exception as exc:
                self.get_logger().error(f"Failed to delete frame file {image_file}: {exc}")

        try:
            os.rmdir(self.images_dir)
            self.get_logger().info(f"Deleted {deleted_count} frame files and removed temp directory.")
        except Exception as exc:
            self.get_logger().error(f"Failed to remove temp directory: {exc}")

    def shutdown(self):
        if self.saved_frames > 0:
            self.write_session_manifest()
            if self.merge_video:
                success = self.merge_to_video()
                if success:
                    if self.keep_images:
                        self.get_logger().info("Keeping temporary frame files.")
                    elif self.cleanup_delay <= 0.0:
                        self.cleanup_images()
                    else:
                        self.get_logger().info(
                            f"Press Ctrl+C to keep temporary images, or wait {self.cleanup_delay:g} seconds to delete them."
                        )
                        try:
                            time.sleep(self.cleanup_delay)
                            self.cleanup_images()
                        except KeyboardInterrupt:
                            self.get_logger().info("Interrupted by user. Keeping temporary frame files.")
                else:
                    self.get_logger().error("Video merge failed. Temporary frame files were kept.")
            else:
                self.get_logger().info(
                    f"录制结束，已保存 {self.saved_frames} 帧到 {self.images_dir}。"
                )
        else:
            self.get_logger().warn(f"录制结束，但没有从 {self.topic_name} 捕获到任何图像帧。")
        if self.latest_video_path:
            self.get_logger().info(f"Final video path: {self.latest_video_path}")

        self.destroy_node()


def main(args=None):
    import argparse

    parser = argparse.ArgumentParser(description="ROS 2 image to video recorder")
    parser.add_argument("--output-dir", type=str, default="./recording", help="Output directory")
    parser.add_argument("--fps", type=float, default=30.0, help="Output video fps")
    parser.add_argument("--topic", type=str, default="/image_web", help="Subscribed image topic")
    parser.add_argument(
        "--cleanup-delay",
        type=float,
        default=3.0,
        help="Seconds to wait before deleting temporary images after video creation. Use 0 for immediate cleanup.",
    )
    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Keep temporary image files instead of deleting them.",
    )
    parser.add_argument(
        "--merge-video",
        action="store_true",
        help="Also merge recorded frames into an mp4 after stopping. Disabled by default for lower latency.",
    )
    parser.add_argument(
        "--recording-name",
        type=str,
        help="Override the generated recording session name so external orchestrators can know the frames directory in advance.",
    )

    known_args, _unknown = parser.parse_known_args()

    rclpy.init(args=args if args is not None else sys.argv)

    recorder = ImageToVideoRecorder(
        output_dir=known_args.output_dir,
        fps=known_args.fps,
        topic_name=known_args.topic,
        cleanup_delay=known_args.cleanup_delay,
        keep_images=known_args.keep_images,
        merge_video=known_args.merge_video,
        recording_name=known_args.recording_name,
    )

    try:
        rclpy.spin(recorder)
    except KeyboardInterrupt:
        recorder.get_logger().info("\nKeyboard interrupt received.")
    finally:
        recorder.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
