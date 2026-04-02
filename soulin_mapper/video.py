from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image


FRAME_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


def _is_gif(path: Path) -> bool:
    return path.suffix.lower() == ".gif"


def _extract_gif_with_pil(source: Path, frames_dir: Path) -> dict[str, Any]:
    image = Image.open(source)
    frame_paths: list[str] = []
    durations_ms: list[int] = []
    index = 0
    while True:
        try:
            image.seek(index)
        except EOFError:
            break
        frame = image.convert("RGB")
        frame_path = frames_dir / f"frame_{index:05d}.png"
        frame.save(frame_path)
        frame_paths.append(str(frame_path))
        durations_ms.append(int(image.info.get("duration", 0)))
        index += 1
    return {
        "extractor": "pil",
        "frame_count": len(frame_paths),
        "frame_paths": frame_paths,
        "gif_frame_durations_ms": durations_ms,
    }


def _extract_with_ffmpeg(source: Path, frames_dir: Path, *, sample_fps: float | None = None) -> dict[str, Any]:
    output_pattern = frames_dir / "frame_%05d.png"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
    ]
    if sample_fps is not None:
        command.extend(["-vf", f"fps={float(sample_fps):.6f}"])
    else:
        command.extend(["-vsync", "0"])
    command.append(str(output_pattern))
    subprocess.run(command, check=True)
    frame_paths = [str(path) for path in sorted(frames_dir.glob("frame_*.png"))]
    return {
        "extractor": "ffmpeg",
        "frame_count": len(frame_paths),
        "frame_paths": frame_paths,
        "extracted_fps": None if sample_fps is None else float(sample_fps),
    }


def _probe_video_metadata(source: Path) -> dict[str, Any]:
    if shutil.which("ffprobe") is None:
        return {}
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,r_frame_rate,nb_frames:format=duration",
        "-of",
        "json",
        str(source),
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        payload = json.loads(completed.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        details = ""
        if isinstance(exc, subprocess.CalledProcessError):
            details = (exc.stderr or "").strip()
        elif hasattr(exc, "msg"):
            details = str(exc)
        message = f"Warning: ffprobe metadata probe failed for {source}"
        if details:
            message = f"{message}: {details}"
        print(message, file=sys.stderr)
        return {}
    stream = (payload.get("streams") or [{}])[0]

    def parse_rate(value: str | None) -> float | None:
        if not value or value == "0/0":
            return None
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            try:
                denominator_value = float(denominator)
                if math.isclose(denominator_value, 0.0):
                    return None
                return float(numerator) / denominator_value
            except ValueError:
                return None
        try:
            return float(value)
        except ValueError:
            return None

    source_fps = parse_rate(stream.get("avg_frame_rate")) or parse_rate(stream.get("r_frame_rate"))
    metadata: dict[str, Any] = {}
    if source_fps is not None:
        metadata["source_fps"] = round(source_fps, 6)
    duration = payload.get("format", {}).get("duration")
    if duration is not None:
        metadata["source_duration_s"] = float(duration)
    nb_frames = stream.get("nb_frames")
    if nb_frames and str(nb_frames).isdigit():
        metadata["source_frame_count"] = int(nb_frames)
    return metadata


def extract_frames(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    clean: bool = True,
    sample_fps: float | None = None,
) -> dict[str, Any]:
    source = Path(source_path)
    frames_dir = Path(output_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        for existing in frames_dir.glob("frame_*.png"):
            existing.unlink()

    probed = _probe_video_metadata(source)
    effective_sample_fps = sample_fps
    source_fps = probed.get("source_fps")
    if effective_sample_fps is not None and source_fps is not None:
        effective_sample_fps = min(float(effective_sample_fps), float(source_fps))

    if shutil.which("ffmpeg") is not None and not _is_gif(source):
        metadata = _extract_with_ffmpeg(source, frames_dir, sample_fps=effective_sample_fps)
    elif _is_gif(source):
        metadata = _extract_gif_with_pil(source, frames_dir)
    elif shutil.which("ffmpeg") is not None:
        metadata = _extract_with_ffmpeg(source, frames_dir, sample_fps=effective_sample_fps)
    else:
        raise RuntimeError("ffmpeg is not available and the input is not a GIF.")

    metadata.update(
        {
            "source_path": str(source),
            "frames_dir": str(frames_dir),
        }
    )
    metadata.update(probed)
    if effective_sample_fps is not None:
        metadata["requested_sample_fps"] = float(sample_fps)
        metadata["effective_sample_fps"] = float(effective_sample_fps)
    return metadata


def write_extraction_report(report: dict[str, Any], output_path: str | Path) -> None:
    target = Path(output_path)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def collect_frame_paths(frames_dir: str | Path, *, pattern: str | None = None) -> list[Path]:
    root = Path(frames_dir)
    if pattern:
        frame_paths = sorted(path for path in root.glob(pattern) if path.is_file())
    else:
        frame_paths = sorted(
            path for path in root.iterdir()
            if path.is_file() and path.suffix.lower() in FRAME_IMAGE_SUFFIXES
        )
    if not frame_paths:
        raise ValueError(f"No frame images found under {root}")
    return frame_paths


def frames_to_video(
    frames_dir: str | Path,
    output_path: str | Path,
    *,
    fps: float = 30.0,
    slow_factor: float = 1.0,
    pattern: str | None = None,
) -> dict[str, Any]:
    frame_paths = collect_frame_paths(frames_dir, pattern=pattern)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="frames_to_video_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for index, source in enumerate(frame_paths):
            converted = tmp_root / f"frame_{index:05d}.png"
            Image.open(source).convert("RGB").save(converted)

        command = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(float(fps)),
            "-i",
            str(tmp_root / "frame_%05d.png"),
        ]
        if not math.isclose(float(slow_factor), 1.0):
            command.extend(["-filter:v", f"setpts={float(slow_factor):.6f}*PTS,format=yuv420p"])
        else:
            command.extend(["-vf", "format=yuv420p"])
        command.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(target),
            ]
        )
        subprocess.run(command, check=True)

    return {
        "frames_dir": str(Path(frames_dir)),
        "output_path": str(target),
        "input_frame_count": len(frame_paths),
        "fps": float(fps),
        "slow_factor": float(slow_factor),
        "pattern": pattern or "",
    }
