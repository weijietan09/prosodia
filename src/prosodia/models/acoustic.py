"""可控声学模型：音素 + 情感 / 风格条件 -> 梅尔谱。

数据流：音素 embedding -> Transformer 编码器 -> 注入情感 / 风格条件（相加 +
条件层归一化）-> 方差适配器（时长 / 基频 / 能量，可控）-> Transformer 解码器
-> 线性投影到梅尔谱 -> PostNet 精修。

模型开箱即用但为随机初始化，属参考实现骨架；训练脚本可在此之上接入真实数据。
"""

from __future__ import annotations

import torch
from torch import nn

from prosodia.models.conditioning import ConditionalLayerNorm, EmotionStyleConditioner
from prosodia.models.transformer import TransformerStack, lengths_to_padding_mask


class AcousticModel(nn.Module):
    def __init__(
        self,
        n_symbols: int,
        n_mels: int = 80,
        hidden_dim: int = 192,
        n_heads: int = 2,
        n_enc_layers: int = 4,
        n_dec_layers: int = 4,
        ffn_dim: int = 768,
        conv_kernel: int = 9,
        dropout: float = 0.1,
        n_emotions: int = 8,
        style_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_mels = n_mels
        self.pad_id = 0

        self.phoneme_emb = nn.Embedding(n_symbols, hidden_dim, padding_idx=self.pad_id)
        self.encoder = TransformerStack(
            hidden_dim, n_enc_layers, n_heads, ffn_dim, conv_kernel, dropout
        )
        self.conditioner = EmotionStyleConditioner(
            hidden_dim, n_emotions, cond_dim=hidden_dim, style_dim=style_dim
        )
        self.cond_ln = ConditionalLayerNorm(hidden_dim, hidden_dim)

    def encode(
        self,
        phoneme_ids: torch.Tensor,
        emotion_id: torch.Tensor,
        intensity: torch.Tensor,
        vad: torch.Tensor,
        style_embed: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """音素 + 条件 -> 条件化后的音素级隐藏表示。"""

        padding_mask = None
        if lengths is not None:
            padding_mask = lengths_to_padding_mask(lengths, phoneme_ids.size(1))

        x = self.phoneme_emb(phoneme_ids)
        x = self.encoder(x, key_padding_mask=padding_mask)

        cond = self.conditioner(emotion_id, intensity, vad, style_embed)
        x = self.conditioner.inject(x, cond)
        x = self.cond_ln(x, cond)
        return x
