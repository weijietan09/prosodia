"""长度调节器（Length Regulator）。

按预测时长把音素级序列扩展到帧级：对第 ``i`` 个音素重复 ``d_i`` 次。这是
非自回归 TTS 对齐音素与声学帧的标准做法。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class LengthRegulator(nn.Module):
    def forward(
        self, x: torch.Tensor, durations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """扩展序列。

        参数
        ----
        x:
            ``(B, T, C)`` 音素级隐藏表示。
        durations:
            ``(B, T)`` 每个音素对应的帧数（非负整数）。

        返回
        ----
        ``(expanded, lengths)``，其中 ``expanded`` 为 ``(B, T_mel, C)``，
        ``lengths`` 为每条样本的有效帧数。
        """

        durations = durations.long().clamp(min=0)
        expanded = []
        lengths = []
        for feat, dur in zip(x, durations, strict=True):
            repeated = torch.repeat_interleave(feat, dur, dim=0)
            expanded.append(repeated)
            lengths.append(repeated.size(0))

        padded = pad_sequence(expanded, batch_first=True)
        length_tensor = torch.tensor(lengths, device=x.device, dtype=torch.long)
        if padded.size(1) == 0:
            # 全零时长的兜底：至少给一帧，避免下游空张量。
            padded = x.new_zeros(x.size(0), 1, x.size(2))
            length_tensor = torch.ones_like(length_tensor)
        return padded, length_tensor
