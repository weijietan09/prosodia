"""随机种子设置，保证可复现。"""

from __future__ import annotations

import os
import random


def seed_everything(seed: int = 1234) -> int:
    """设置 ``random`` / ``numpy`` / ``torch`` 的随机种子。

    返回传入的 ``seed``，方便记录到日志。torch / numpy 未安装时静默跳过，
    使该工具在最小依赖环境下也能调用。
    """

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ModuleNotFoundError:  # pragma: no cover - numpy 是核心依赖，通常存在
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():  # pragma: no cover - CI 无 GPU
            torch.cuda.manual_seed_all(seed)
    except ModuleNotFoundError:  # pragma: no cover
        pass

    return seed
