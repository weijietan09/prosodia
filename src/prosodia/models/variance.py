"""方差预测器（时长 / 基频 / 能量）。

结构沿用 FastSpeech2 的两层一维卷积 + 层归一化 + Dropout，最后线性投影到标量。
时长、基频、能量共用同一结构、各自实例化。
"""

from __future__ import annotations

import math

import torch
from torch import nn

from prosodia.models.length_regulator import LengthRegulator

# 时长预测取指数前对 log 值封顶，避免未训练 / 异常输入时 exp 溢出成巨大帧数。
_LOG_DURATION_MAX = math.log(1000.0)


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
        self.norms = nn.ModuleList([nn.LayerNorm(filter_size), nn.LayerNorm(filter_size)])
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(filter_size, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """返回 ``(B, T)`` 的逐帧标量预测。"""

        y = x
        for conv, norm in zip(self.layers, self.norms, strict=True):
            y = conv(y.transpose(1, 2)).transpose(1, 2)
            y = self.dropout(torch.relu(norm(y)))
        out = self.proj(y).squeeze(-1)
        if mask is not None:
            out = out.masked_fill(mask, 0.0)
        return out


class VarianceAdaptor(nn.Module):
    """时长 / 基频 / 能量适配器。

    在音素级预测三种方差，把量化后的基频、能量 embedding 加回隐藏表示，再按
    时长做长度调节，扩展到帧级。基频、能量的连续值量化到 ``n_bins`` 个桶后查表，
    以获得更平滑、可解释的条件。
    """

    pitch_bins: torch.Tensor
    energy_bins: torch.Tensor

    def __init__(
        self,
        dim: int,
        filter_size: int = 192,
        kernel_size: int = 3,
        dropout: float = 0.5,
        n_bins: int = 256,
        pitch_min: float = 0.0,
        pitch_max: float = 11.0,
        energy_min: float = 0.0,
        energy_max: float = 4.0,
        min_duration: int = 1,
    ) -> None:
        super().__init__()
        self.duration_predictor = VariancePredictor(dim, filter_size, kernel_size, dropout)
        self.pitch_predictor = VariancePredictor(dim, filter_size, kernel_size, dropout)
        self.energy_predictor = VariancePredictor(dim, filter_size, kernel_size, dropout)
        self.length_regulator = LengthRegulator()

        self.n_bins = n_bins
        self.min_duration = min_duration
        self.register_buffer("pitch_bins", torch.linspace(pitch_min, pitch_max, n_bins - 1))
        self.register_buffer("energy_bins", torch.linspace(energy_min, energy_max, n_bins - 1))
        self.pitch_embed = nn.Embedding(n_bins, dim)
        self.energy_embed = nn.Embedding(n_bins, dim)

    def _embed(self, values: torch.Tensor, bins: torch.Tensor, table: nn.Embedding) -> torch.Tensor:
        buckets = torch.bucketize(values, bins)
        return table(buckets)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        d_control: float = 1.0,
        p_control: float = 1.0,
        e_control: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        log_duration = self.duration_predictor(x, padding_mask)
        pitch = self.pitch_predictor(x, padding_mask) * p_control
        energy = self.energy_predictor(x, padding_mask) * e_control

        x = x + self._embed(pitch, self.pitch_bins, self.pitch_embed)
        x = x + self._embed(energy, self.energy_bins, self.energy_embed)

        durations = torch.round(
            (torch.exp(log_duration.clamp(max=_LOG_DURATION_MAX)) - 1.0) * d_control
        ).clamp(min=self.min_duration)
        if padding_mask is not None:
            durations = durations.masked_fill(padding_mask, 0)

        expanded, lengths = self.length_regulator(x, durations)
        predictions = {
            "log_duration": log_duration,
            "duration": durations,
            "pitch": pitch,
            "energy": energy,
        }
        return expanded, lengths, predictions
