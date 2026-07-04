"""模型检查点的保存与加载。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """保存模型权重与可选的配置 / 元信息。"""

    payload: dict[str, Any] = {"model": model.state_dict()}
    if config is not None:
        payload["config"] = config
    if extra is not None:
        payload["extra"] = extra
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """读取检查点为字典。"""

    return torch.load(str(path), map_location=map_location, weights_only=False)


def load_model_state(
    model: nn.Module, checkpoint: dict[str, Any], strict: bool = True
) -> nn.Module:
    """把检查点中的权重加载进模型。"""

    model.load_state_dict(checkpoint["model"], strict=strict)
    return model
