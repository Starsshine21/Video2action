from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

CANONICAL_BONES = [
    ("nose", "neck"),
    ("left_ear", "nose"),
    ("right_ear", "nose"),
    ("neck", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_front_paw"),
    ("neck", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_front_paw"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_back_paw"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_back_paw"),
    ("left_hip", "root_tail"),
    ("right_hip", "root_tail"),
]

BACKGROUND = (249, 244, 235)
BODY = (61, 89, 112)
ACCENT = (198, 72, 57)
DETAIL = (25, 31, 36)
MUTED = (123, 138, 150)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ["DejaVuSans.ttf", "Arial.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_gif_frames(path: str | Path) -> tuple[list[Image.Image], float]:
    source = Path(path)
    image = Image.open(source)
    frames: list[Image.Image] = []
    durations: list[int] = []
    while True:
        frames.append(image.convert("RGB").copy())
        durations.append(int(image.info.get("duration", 40)))
        try:
            image.seek(image.tell() + 1)
        except EOFError:
            break

    mean_ms = sum(durations) / max(len(durations), 1)
    fps = 1000.0 / max(mean_ms, 1.0)
    return frames, fps


def write_mp4(frames: Iterable[Image.Image], output_path: str | Path, fps: float) -> None:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="soulin_frames_") as temp_dir:
        temp = Path(temp_dir)
        for index, frame in enumerate(frames):
            frame.save(temp / f"{index:05d}.png")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                f"{fps:.6f}",
                "-i",
                str(temp / "%05d.png"),
                "-pix_fmt",
                "yuv420p",
                str(destination),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def resample_items[T](items: list[T], target_len: int) -> list[T]:
    if not items:
        raise ValueError("Cannot resample an empty list.")
    if target_len <= 0:
        raise ValueError("target_len must be positive.")
    if len(items) == target_len:
        return items
    if len(items) == 1:
        return items * target_len

    result: list[T] = []
    for index in range(target_len):
        position = index * (len(items) - 1) / max(target_len - 1, 1)
        result.append(items[int(round(position))])
    return result


def render_pet_skeleton_frames(
    sequence: dict,
    *,
    size: tuple[int, int] = (720, 720),
    title: str = "BADJA Pet Skeleton",
    show_caption: bool = True,
) -> list[Image.Image]:
    frames = sequence["frames"]
    width, height = size
    all_points = [
        tuple(frame["keypoints"][name][:2])
        for frame in frames
        for name in frame["keypoints"]
        if name not in {"tail_mid", "tail_tip"}
    ]
    min_x = min(point[0] for point in all_points)
    max_x = max(point[0] for point in all_points)
    min_y = min(point[1] for point in all_points)
    max_y = max(point[1] for point in all_points)

    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    scale = min((width - 140) / span_x, (height - 180) / span_y)
    offset_x = (width - span_x * scale) * 0.5 - min_x * scale
    offset_y = (height - span_y * scale) * 0.52 - min_y * scale

    title_font = _load_font(28)
    caption_font = _load_font(18)
    rendered: list[Image.Image] = []
    for index, frame in enumerate(frames):
        image = Image.new("RGB", size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((24, 24, width - 24, height - 24), radius=28, outline=(225, 215, 205), width=2)
        if title:
            draw.text((48, 42), title, font=title_font, fill=DETAIL)
        if show_caption:
            caption_y = 82 if title else 42
            draw.text(
                (48, caption_y),
                f"frame {index + 1}/{len(frames)}  t={frame['t']:.2f}s",
                font=caption_font,
                fill=MUTED,
            )

        points: dict[str, tuple[float, float]] = {}
        for name, value in frame["keypoints"].items():
            x = value[0] * scale + offset_x
            y = value[1] * scale + offset_y
            points[name] = (x, y)

        for a, b in CANONICAL_BONES:
            if a in points and b in points:
                draw.line((points[a], points[b]), fill=BODY, width=8)

        if "root_tail" in points and "tail_mid" in points:
            draw.line((points["root_tail"], points["tail_mid"]), fill=ACCENT, width=6)
        if "tail_mid" in points and "tail_tip" in points:
            draw.line((points["tail_mid"], points["tail_tip"]), fill=ACCENT, width=5)

        for name, point in points.items():
            radius = 7 if name in {"nose", "neck", "root_tail"} else 6
            color = ACCENT if name in {"nose", "chin"} else BODY
            draw.ellipse(
                (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
                fill=color,
                outline=(255, 255, 255),
                width=2,
            )

        rendered.append(image)
    return rendered


def render_soulin_frames(
    robot_sequence: dict,
    *,
    size: tuple[int, int] = (720, 720),
    title: str = "Soulin Mapping Demo",
    show_caption: bool = True,
) -> list[Image.Image]:
    width, height = size
    title_font = _load_font(28)
    caption_font = _load_font(18)
    rendered: list[Image.Image] = []
    for index, frame in enumerate(robot_sequence["frames"]):
        image = Image.new("RGB", size, (252, 247, 239))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((24, 24, width - 24, height - 24), radius=28, outline=(226, 214, 198), width=2)
        if title:
            draw.text((48, 42), title, font=title_font, fill=DETAIL)
        if show_caption:
            caption_y = 82 if title else 42
            draw.text(
                (48, caption_y),
                f"frame {index + 1}/{len(robot_sequence['frames'])}  t={frame['t']:.2f}s",
                font=caption_font,
                fill=MUTED,
            )

        cx = width * 0.5
        cy = height * 0.56 + 12.0 * math.sin(index * 0.12)
        body_w = 230
        body_h = 150

        left_wheel = (cx - 95, cy + 85)
        right_wheel = (cx + 95, cy + 85)
        wheel_radius = 42
        for name, center in [("left", left_wheel), ("right", right_wheel)]:
            angle = frame[f"{name}_wheel_angle"]
            draw.ellipse(
                (center[0] - wheel_radius, center[1] - wheel_radius, center[0] + wheel_radius, center[1] + wheel_radius),
                outline=DETAIL,
                width=7,
                fill=(239, 234, 227),
            )
            for spoke in [0.0, math.pi / 2]:
                theta = angle + spoke
                dx = math.cos(theta) * wheel_radius * 0.8
                dy = math.sin(theta) * wheel_radius * 0.8
                draw.line((center[0] - dx, center[1] - dy, center[0] + dx, center[1] + dy), fill=DETAIL, width=4)

        draw.rounded_rectangle(
            (cx - body_w / 2, cy - body_h / 2, cx + body_w / 2, cy + body_h / 2),
            radius=40,
            fill=(74, 104, 126),
            outline=(28, 38, 48),
            width=4,
        )

        def wing_tip(sign: float, angle: float) -> tuple[float, float]:
            base_x = cx + sign * (body_w / 2 - 10)
            base_y = cy - 10
            return (
                base_x + sign * math.cos(angle) * 96,
                base_y - math.sin(angle) * 72,
            )

        left_angle = 0.65 + frame["left_wing"]
        right_angle = math.pi - 0.65 - frame["right_wing"]
        left_base = (cx - body_w / 2 + 8, cy - 6)
        right_base = (cx + body_w / 2 - 8, cy - 6)
        left_tip = wing_tip(-1.0, left_angle)
        right_tip = wing_tip(1.0, right_angle)
        draw.line((left_base, left_tip), fill=ACCENT, width=10)
        draw.line((right_base, right_tip), fill=ACCENT, width=10)

        neck_base = (cx, cy - body_h / 2 + 8)
        head_x = cx + frame["neck_yaw"] * 110
        head_y = cy - body_h / 2 - 70 - frame["neck_pitch"] * 55
        head_center = (head_x, head_y)
        draw.line((neck_base, head_center), fill=DETAIL, width=8)
        head_radius_x = 62
        head_radius_y = 54
        draw.ellipse(
            (
                head_center[0] - head_radius_x,
                head_center[1] - head_radius_y,
                head_center[0] + head_radius_x,
                head_center[1] + head_radius_y,
            ),
            fill=(232, 225, 213),
            outline=DETAIL,
            width=4,
        )

        eye_centers = {
            "left": (head_center[0] - 22, head_center[1] - 8),
            "right": (head_center[0] + 22, head_center[1] - 8),
        }
        for side, center in eye_centers.items():
            draw.ellipse((center[0] - 16, center[1] - 12, center[0] + 16, center[1] + 12), fill=(255, 255, 255), outline=DETAIL, width=2)
            yaw = frame[f"{side}_eye_yaw"]
            pitch = frame[f"{side}_eye_pitch"]
            pupil = (center[0] + yaw * 16, center[1] + pitch * 12)
            draw.ellipse((pupil[0] - 6, pupil[1] - 6, pupil[0] + 6, pupil[1] + 6), fill=DETAIL)

        draw.arc(
            (head_center[0] - 24, head_center[1] + 8, head_center[0] + 24, head_center[1] + 28),
            start=10,
            end=170,
            fill=ACCENT,
            width=3,
        )

        rendered.append(image)
    return rendered


def combine_side_by_side(
    left_frames: list[Image.Image],
    right_frames: list[Image.Image],
    *,
    left_title: str,
    right_title: str,
    size: tuple[int, int] = (1440, 720),
) -> list[Image.Image]:
    target_len = max(len(left_frames), len(right_frames))
    left_frames = resample_items(left_frames, target_len)
    right_frames = resample_items(right_frames, target_len)
    width, height = size
    panel_width = width // 2
    panel_height = height
    title_font = _load_font(26)

    combined: list[Image.Image] = []
    for left, right in zip(left_frames, right_frames, strict=True):
        left_panel = left.resize((panel_width, panel_height))
        right_panel = right.resize((panel_width, panel_height))
        canvas = Image.new("RGB", size, (245, 240, 232))
        canvas.paste(left_panel, (0, 0))
        canvas.paste(right_panel, (panel_width, 0))
        draw = ImageDraw.Draw(canvas)
        draw.line((panel_width, 20, panel_width, height - 20), fill=(214, 204, 191), width=3)
        draw.text((30, 26), left_title, font=title_font, fill=DETAIL)
        draw.text((panel_width + 30, 26), right_title, font=title_font, fill=DETAIL)
        combined.append(canvas)
    return combined
