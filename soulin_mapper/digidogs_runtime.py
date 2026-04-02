from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


class DigiDogsRuntimeError(RuntimeError):
    pass


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _is_lfs_pointer(path: Path) -> bool:
    if not path.exists() or path.stat().st_size > 4096:
        return False
    header = path.read_text(encoding="utf-8", errors="ignore")
    return header.startswith("version https://git-lfs.github.com/spec/v1")


def preflight_digidogs_release(release_dir: str | Path) -> dict[str, Any]:
    root = Path(release_dir)
    checkpoint = root / "checkpoints" / "gta_poseF16" / "epoch=15_val_loss=0.4664.ckpt"
    status = {
        "release_dir": str(root),
        "torch_available": _module_available("torch"),
        "torchvision_available": _module_available("torchvision"),
        "checkpoint_path": str(checkpoint),
        "checkpoint_exists": checkpoint.exists(),
        "checkpoint_is_lfs_pointer": _is_lfs_pointer(checkpoint),
    }
    status["ready"] = (
        status["torch_available"]
        and status["torchvision_available"]
        and status["checkpoint_exists"]
        and not status["checkpoint_is_lfs_pointer"]
    )
    return status


def ensure_digidogs_ready(release_dir: str | Path) -> dict[str, Any]:
    status = preflight_digidogs_release(release_dir)
    if status["ready"]:
        return status

    issues: list[str] = []
    if not status["torch_available"]:
        issues.append("缺少 Python 包 torch")
    if not status["torchvision_available"]:
        issues.append("缺少 Python 包 torchvision")
    if not status["checkpoint_exists"]:
        issues.append("缺少 DigiDogs checkpoint 文件")
    elif status["checkpoint_is_lfs_pointer"]:
        issues.append("checkpoint 还是 Git LFS 指针，尚未下载真实权重")

    raise DigiDogsRuntimeError(
        "DigiDogs 官方推理环境未就绪: " + "；".join(issues)
    )
