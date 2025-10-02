"""方差预测器（时长 / 基频 / 能量）。

结构沿用 FastSpeech2 的两层一维卷积 + 层归一化 + Dropout，最后线性投影到标量。
时长、基频、能量共用同一结构、各自实例化。
"""

from __future__ import annotations

import torch
from torch import nn


class VariancePredictor(nn.Module):
    def __init__(
        self,
        dim: int,
        filter_size: int = 192,
        kernel_size: int = 3,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.layers = nn.ModuleList(
            [
                nn.Conv1d(dim, filter_size, kernel_size, padding=pad),
                nn.Conv1d(filter_size, filter_size, kernel_size, padding=pad),
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(filter_size), nn.LayerNorm(filter_size)]
        )
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(filter_size, 1)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """返回 ``(B, T)`` 的逐帧标量预测。"""

        y = x
        for conv, norm in zip(self.layers, self.norms, strict=True):
            y = conv(y.transpose(1, 2)).transpose(1, 2)
            y = self.dropout(torch.relu(norm(y)))
        out = self.proj(y).squeeze(-1)
        if mask is not None:
            out = out.masked_fill(mask, 0.0)
        return out
