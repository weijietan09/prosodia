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


class EmotionStyleConditioner(nn.Module):
    """融合情感 id、强度、VAD 坐标与（可选）风格 embedding 成条件向量。

    离散情感 id 提供类别先验，连续的强度与 VAD 提供细粒度、可插值的方向，
    这种“离散 + 连续”的组合参考了 EmoSphere 的做法。除产出供 FiLM 使用的条件
    向量外，还能把条件以相加方式直接注入音素序列。
    """

    def __init__(
        self,
        dim: int,
        n_emotions: int,
        cond_dim: int | None = None,
        style_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.cond_dim = cond_dim or dim
        e_dim = dim // 2
        v_dim = dim // 4
        i_dim = dim - e_dim - v_dim  # 保证三者之和恰为 dim

        self.emotion_emb = nn.Embedding(n_emotions, e_dim)
        self.vad_proj = nn.Linear(3, v_dim)
        self.intensity_proj = nn.Linear(1, i_dim)

        fuse_in = dim + (style_dim or 0)
        self.style_dim = style_dim
        self.fuse = nn.Linear(fuse_in, self.cond_dim)
        self.norm = nn.LayerNorm(self.cond_dim)
        self.to_bias = nn.Linear(self.cond_dim, dim)

    def forward(
        self,
        emotion_id: torch.Tensor,
        intensity: torch.Tensor,
        vad: torch.Tensor,
        style_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        emo = self.emotion_emb(emotion_id)
        inten = self.intensity_proj(intensity.unsqueeze(-1))
        pos = self.vad_proj(vad)
        parts = [emo, pos, inten]
        if style_embed is not None:
            parts.append(style_embed)
        fused = torch.cat(parts, dim=-1)
        cond = torch.nn.functional.softplus(self.fuse(fused))
        return self.norm(cond)

    def inject(self, seq: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """把条件以相加方式广播注入到序列每一帧。"""

        return seq + self.to_bias(cond).unsqueeze(1)
