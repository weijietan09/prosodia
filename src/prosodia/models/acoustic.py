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
from prosodia.models.variance import VarianceAdaptor


class PostNet(nn.Module):
    """梅尔谱后处理网络：若干一维卷积残差，细化谱包络。"""

    def __init__(self, n_mels: int, hidden: int = 256, n_layers: int = 5, kernel: int = 5) -> None:
        super().__init__()
        pad = kernel // 2
        layers: list[nn.Module] = []
        in_ch = n_mels
        for i in range(n_layers):
            out_ch = n_mels if i == n_layers - 1 else hidden
            layers.append(nn.Conv1d(in_ch, out_ch, kernel, padding=pad))
            if i < n_layers - 1:
                layers.append(nn.BatchNorm1d(out_ch))
                layers.append(nn.Tanh())
            in_ch = out_ch
        self.layers = nn.ModuleList(layers)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        y = mel.transpose(1, 2)
        for layer in self.layers:
            y = layer(y)
        return y.transpose(1, 2)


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
        var_filter_size: int = 192,
        var_kernel: int = 3,
        var_dropout: float = 0.5,
        n_bins: int = 256,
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
        self.variance = VarianceAdaptor(
            hidden_dim,
            filter_size=var_filter_size,
            kernel_size=var_kernel,
            dropout=var_dropout,
            n_bins=n_bins,
        )
        self.decoder = TransformerStack(
            hidden_dim, n_dec_layers, n_heads, ffn_dim, conv_kernel, dropout
        )
        self.mel_linear = nn.Linear(hidden_dim, n_mels)
        self.postnet = PostNet(n_mels)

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

    def decode(
        self,
        features: torch.Tensor,
        d_control: float = 1.0,
        p_control: float = 1.0,
        e_control: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """条件化音素特征 -> 梅尔谱。"""

        expanded, mel_lengths, preds = self.variance(
            features, d_control=d_control, p_control=p_control, e_control=e_control
        )
        mel_mask = lengths_to_padding_mask(mel_lengths, expanded.size(1))
        dec = self.decoder(expanded, key_padding_mask=mel_mask)
        mel = self.mel_linear(dec)
        mel = mel + self.postnet(mel)
        return mel, mel_lengths, preds

    @torch.no_grad()
    def infer(
        self,
        phoneme_ids: torch.Tensor,
        emotion_id: torch.Tensor,
        intensity: torch.Tensor,
        vad: torch.Tensor,
        style_embed: torch.Tensor | None = None,
        d_control: float = 1.0,
        p_control: float = 1.0,
        e_control: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """端到端推理：音素 + 条件 -> 梅尔谱。"""

        self.eval()
        features = self.encode(phoneme_ids, emotion_id, intensity, vad, style_embed)
        return self.decode(features, d_control, p_control, e_control)
