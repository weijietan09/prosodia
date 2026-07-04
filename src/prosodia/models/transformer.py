"""Transformer 构件：正弦位置编码与 FFT 块。

采用 FastSpeech 系列常用的 FFT（Feed-Forward Transformer）块：自注意力 +
一维卷积前馈，卷积能更好地建模局部的时序连续性。
"""

from __future__ import annotations

import math

import torch
from torch import nn

from prosodia.models.attention import MultiHeadAttention


class PositionalEncoding(nn.Module):
    """固定的正弦位置编码。"""

    def __init__(self, dim: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class ConvFeedForward(nn.Module):
    """两层一维卷积前馈网络。"""

    def __init__(self, dim: int, hidden: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(dim, hidden, kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(hidden, dim, kernel_size, padding=pad)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)
        y = torch.relu(self.conv1(y))
        y = self.dropout(y)
        y = self.conv2(y)
        return y.transpose(1, 2)


class FFTBlock(nn.Module):
    """自注意力 + 卷积前馈，post-norm 残差连接。"""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_dim: int,
        kernel_size: int = 9,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(dim, n_heads, dropout)
        self.ffn = ConvFeedForward(dim, ffn_dim, kernel_size, dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        attn = self.attn(x, x, x, key_padding_mask=key_padding_mask, causal=causal)
        x = self.norm1(x + self.dropout(attn))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """由有效长度构造 padding 掩码，``True`` 表示该位为 padding。"""

    max_len = int(lengths.max().item()) if max_len is None else max_len
    idx = torch.arange(max_len, device=lengths.device)[None, :]
    return idx >= lengths[:, None]


class TransformerStack(nn.Module):
    """位置编码 + 若干 FFT 块，编码器与解码器共用同一结构。"""

    def __init__(
        self,
        dim: int,
        n_layers: int,
        n_heads: int,
        ffn_dim: int,
        kernel_size: int = 9,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pos = PositionalEncoding(dim)
        self.layers = nn.ModuleList(
            FFTBlock(dim, n_heads, ffn_dim, kernel_size, dropout)
            for _ in range(n_layers)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        x = self.pos(x)
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask, causal=causal)
        return x
