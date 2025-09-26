"""条件化模块：把情感 / 风格信息注入声学特征。

这里提供 FastSpeech 系表现力增强常用的 **条件层归一化（FiLM）**：先做无仿射
的 LayerNorm，再用条件向量预测逐通道的缩放与偏移。相比简单相加，它让条件能
更强地调制隐层分布。
"""

from __future__ import annotations

import torch
from torch import nn


class ConditionalLayerNorm(nn.Module):
    """条件层归一化：``y = norm(x) * (1 + scale(c)) + shift(c)``。"""

    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.scale = nn.Linear(cond_dim, dim)
        self.shift = nn.Linear(cond_dim, dim)
        # 初始化为恒等变换，训练早期更稳定。
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        scale = self.scale(cond).unsqueeze(1)
        shift = self.shift(cond).unsqueeze(1)
        return normed * (1.0 + scale) + shift
