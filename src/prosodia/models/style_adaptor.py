"""从风格 / 提示 embedding 预测全局韵律偏置。

标签式解析给出的是离散、乘性的韵律标量；这里用一个小 MLP 从连续的风格
embedding 回归出对数时长、基频、能量的整体偏移，作为可学习的补充。二者相加，
既保留可解释的手动控制，又允许模型学到提示里更细腻的语气。
"""

from __future__ import annotations

import torch
from torch import nn


class StyleProsodyPredictor(nn.Module):
    def __init__(self, style_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(style_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3),
            nn.Tanh(),
        )

    def forward(self, style_embed: torch.Tensor) -> dict[str, torch.Tensor]:
        """返回 ``duration`` / ``pitch`` / ``energy`` 三个全局偏置，取值 ``[-1, 1]``。"""

        biases = self.net(style_embed)
        return {
            "duration": biases[..., 0],
            "pitch": biases[..., 1],
            "energy": biases[..., 2],
        }
