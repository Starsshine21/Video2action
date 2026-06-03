#!/usr/bin/env python3

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import threading
import time

from soulin_mapper.human import (
    DEFAULT_POSE_LANDMARKER_TASK,
    HUMAN_INFERENCE_DAEMON_PID_FILE,
    HUMAN_INFERENCE_DAEMON_READY_FILE,
    HUMAN_INFERENCE_DAEMON_REQUESTS_DIR,
    HUMAN_INFERENCE_DAEMON_RESPONSES_DIR,
    HUMAN_INFERENCE_DAEMON_STATE_FILE,
    HumanPoseRuntimeConfig,
    PersistentHumanPoseRunner,
    _write_json_atomic,
)


THREAD_LOCAL = threading.local()


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def runtime_from_payload(payload: dict) -> HumanPoseRuntimeConfig:
    return HumanPoseRuntimeConfig(
        min_visibility=float(payload.get("min_visibility", 0.35)),
        carry_forward_missing=bool(payload.get("carry_forward_missing", True)),
        model_complexity=int(payload.get("model_complexity", 1)),
        task_model_path=(payload.get("task_model_path") or None),
        resize_long_side=(None if payload.get("resize_long_side") is None else int(payload["resize_long_side"])),
    )


def runtime_key(payload: dict) -> str:
    normalized = {
        "min_visibility": float(payload.get("min_visibility", 0.35)),
        "carry_forward_missing": bool(payload.get("carry_forward_missing", True)),
        "model_complexity": int(payload.get("model_complexity", 1)),
        "task_model_path": str(payload.get("task_model_path") or ""),
        "resize_long_side": payload.get("resize_long_side"),
    }
    return json.dumps(normalized, sort_keys=True, ensure_ascii=True)


def get_thread_runners() -> dict[str, PersistentHumanPoseRunner]:
    runners = getattr(THREAD_LOCAL, "runners", None)
    if runners is None:
        runners = {}
        THREAD_LOCAL.runners = runners
    return runners


def preload_default_runner(runtime_payload: dict) -> None:
    runners = get_thread_runners()
    key = runtime_key(runtime_payload)
    if key not in runners:
        runners[key] = PersistentHumanPoseRunner(runtime_from_payload(runtime_payload))


def process_request_payload(request: dict) -> dict:
    runtime_payload = request.get("runtime_config")
    if not isinstance(runtime_payload, dict):
        raise ValueError("missing runtime_config")
    key = runtime_key(runtime_payload)
    runners = get_thread_runners()
    runner = runners.get(key)
    if runner is None:
        runner = PersistentHumanPoseRunner(runtime_from_payload(runtime_payload))
        runners[key] = runner

    frame_paths = [Path(path) for path in request.get("frame_paths", [])]
    fps = float(request.get("fps") or 30.0)
    start_index = int(request.get("start_index") or 0)
    frames = runner.process_chunk(frame_paths, fps=fps, start_index=start_index)
    return {
        "backend": runner.backend,
        "frames": frames,
        "thread_ident": threading.get_ident(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent MediaPipe human pose inference daemon.")
    parser.add_argument("--requests-dir", type=Path, default=HUMAN_INFERENCE_DAEMON_REQUESTS_DIR)
    parser.add_argument("--responses-dir", type=Path, default=HUMAN_INFERENCE_DAEMON_RESPONSES_DIR)
    parser.add_argument("--ready-file", type=Path, default=HUMAN_INFERENCE_DAEMON_READY_FILE)
    parser.add_argument("--state-file", type=Path, default=HUMAN_INFERENCE_DAEMON_STATE_FILE)
    parser.add_argument("--pid-file", type=Path, default=HUMAN_INFERENCE_DAEMON_PID_FILE)
    parser.add_argument("--poll-seconds", type=float, default=0.05)
    parser.add_argument("--default-model", type=Path, default=DEFAULT_POSE_LANDMARKER_TASK)
    parser.add_argument("--default-max-long-side", type=int, default=512)
    parser.add_argument("--runner-count", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.poll_seconds <= 0.0:
        raise SystemExit("--poll-seconds must be > 0.")
    if args.runner_count <= 0:
        raise SystemExit("--runner-count must be > 0.")

    os.environ["VIDEO2ACT_HUMAN_DAEMON_PROCESS"] = "1"
    args.requests_dir.mkdir(parents=True, exist_ok=True)
    args.responses_dir.mkdir(parents=True, exist_ok=True)
    args.pid_file.parent.mkdir(parents=True, exist_ok=True)
    args.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    default_runtime_payload = {
        "min_visibility": 0.35,
        "carry_forward_missing": True,
        "model_complexity": 1,
        "task_model_path": str(args.default_model),
        "resize_long_side": (None if args.default_max_long_side <= 0 else int(args.default_max_long_side)),
    }

    def persist_state(*, status: str, extra: dict | None = None) -> None:
        payload = {
            "status": status,
            "pid": os.getpid(),
            "runner_count": int(args.runner_count),
            "updated_at": time.time(),
        }
        if extra:
            payload.update(extra)
        _write_json_atomic(args.state_file, payload)

    try:
        with ThreadPoolExecutor(
            max_workers=int(args.runner_count),
            initializer=preload_default_runner,
            initargs=(default_runtime_payload,),
        ) as executor:
            warmup_futures = [executor.submit(threading.get_ident) for _ in range(int(args.runner_count))]
            wait(warmup_futures)
            worker_thread_idents = sorted({int(future.result()) for future in warmup_futures})

            _write_json_atomic(
                args.ready_file,
                {
                    "pid": os.getpid(),
                    "ready_at": time.time(),
                    "default_model": str(args.default_model),
                    "default_max_long_side": default_runtime_payload["resize_long_side"],
                    "runner_count": int(args.runner_count),
                    "worker_thread_count": len(worker_thread_idents),
                },
            )
            persist_state(
                status="idle",
                extra={
                    "preloaded_default_runner": True,
                    "worker_thread_count": len(worker_thread_idents),
                },
            )

            in_flight: dict[Future, dict[str, object]] = {}
            active_request_ids: list[str] = []
            while True:
                done_futures = [future for future in list(in_flight.keys()) if future.done()]
                for future in done_futures:
                    meta = in_flight.pop(future)
                    request_id = str(meta["request_id"])
                    response_path = Path(str(meta["response_path"]))
                    processing_path = Path(str(meta["processing_path"]))
                    chunk_frame_count = int(meta["chunk_frame_count"])
                    if request_id in active_request_ids:
                        active_request_ids.remove(request_id)
                    try:
                        result = future.result()
                        _write_json_atomic(
                            response_path,
                            {
                                "status": "ok",
                                "request_id": request_id,
                                "backend": result["backend"],
                                "frames": result["frames"],
                                "thread_ident": result["thread_ident"],
                            },
                        )
                        persist_state(
                            status=("busy" if in_flight else "idle"),
                            extra={
                                "active_request_ids": list(active_request_ids),
                                "active_request_count": len(active_request_ids),
                                "last_request_id": request_id,
                                "last_chunk_frame_count": chunk_frame_count,
                                "last_backend": result["backend"],
                            },
                        )
                    except Exception as exc:
                        _write_json_atomic(
                            response_path,
                            {
                                "status": "error",
                                "request_id": request_id,
                                "error": str(exc),
                            },
                        )
                        persist_state(
                            status=("busy" if in_flight else "idle"),
                            extra={
                                "active_request_ids": list(active_request_ids),
                                "active_request_count": len(active_request_ids),
                                "last_request_id": request_id,
                                "last_error": str(exc),
                            },
                        )
                    finally:
                        processing_path.unlink(missing_ok=True)

                while len(in_flight) < int(args.runner_count):
                    request_paths = sorted(args.requests_dir.glob("*.json"))
                    if not request_paths:
                        break

                    request_path = request_paths[0]
                    processing_path = request_path.with_suffix(".processing")
                    try:
                        request_path.replace(processing_path)
                    except OSError:
                        break

                    request = load_json(processing_path)
                    request_id = str((request or {}).get("request_id") or processing_path.stem)
                    response_path = args.responses_dir / f"{request_id}.json"
                    if not isinstance(request, dict):
                        _write_json_atomic(response_path, {"status": "error", "error": "invalid request payload"})
                        processing_path.unlink(missing_ok=True)
                        continue

                    frame_paths = request.get("frame_paths", [])
                    chunk_frame_count = len(frame_paths) if isinstance(frame_paths, list) else 0
                    active_request_ids.append(request_id)
                    persist_state(
                        status="busy",
                        extra={
                            "active_request_ids": list(active_request_ids),
                            "active_request_count": len(active_request_ids),
                            "chunk_frame_count": chunk_frame_count,
                        },
                    )
                    future = executor.submit(process_request_payload, request)
                    in_flight[future] = {
                        "request_id": request_id,
                        "response_path": str(response_path),
                        "processing_path": str(processing_path),
                        "chunk_frame_count": chunk_frame_count,
                    }

                if not in_flight:
                    time.sleep(args.poll_seconds)
                else:
                    wait(list(in_flight.keys()), timeout=args.poll_seconds, return_when=FIRST_COMPLETED)
    except KeyboardInterrupt:
        persist_state(status="stopped")
        return 0
    except Exception as exc:
        persist_state(status="failed", extra={"error": str(exc)})
        raise

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
