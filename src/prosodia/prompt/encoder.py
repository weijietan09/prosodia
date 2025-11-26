"""可学习提示编码器。

标签解析器给出可解释的显式控制；这个编码器则把任意风格 / 情感提示编码成一个
连续的风格向量，交给声学模型的条件化模块使用，用来捕捉词典未覆盖的细腻语气。

分词采用“拉丁词 + 单个汉字”的混合单元，并用 CRC32 稳定散列到固定词表，从而
无需维护显式词汇表，也不受 ``PYTHONHASHSEED`` 影响、保持可复现。
"""

from __future__ import annotations

import zlib

import torch
from torch import nn

from prosodia.models.transformer import TransformerStack, lengths_to_padding_mask
from prosodia.prompt.tokenizer import tokenize
from prosodia.text.normalize import is_cjk, normalize_text


class PromptEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int = 192,
        n_layers: int = 2,
        n_heads: int = 2,
        vocab_size: int = 4096,
        max_tokens: int = 64,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.encoder = TransformerStack(
            embed_dim, n_layers, n_heads, ffn_dim=embed_dim * 4, kernel_size=3
        )
        self.proj = nn.Linear(embed_dim, embed_dim)

    @staticmethod
    def units(prompt: str) -> list[str]:
        """把提示切成“拉丁词 + 单个汉字”混合单元。"""

        text = normalize_text(prompt)
        out: list[str] = []
        for script, chunk in _iter_units(text):
            if script == "en":
                out.extend(tokenize(chunk).words)
            else:
                out.extend(ch for ch in chunk if ch.strip())
        return out

    def _to_ids(self, prompt: str) -> list[int]:
        ids = []
        for unit in self.units(prompt)[: self.max_tokens]:
            # 1..vocab-1，0 留给 padding。
            code = zlib.crc32(unit.encode("utf-8")) % (self.vocab_size - 1)
            ids.append(code + 1)
        return ids or [1]

    def forward(self, prompts: list[str]) -> torch.Tensor:
        """把一批提示编码成 ``(B, embed_dim)`` 的风格向量。"""

        device = self.token_emb.weight.device
        batched = [self._to_ids(p) for p in prompts]
        max_len = max(len(ids) for ids in batched)
        padded = torch.zeros(len(batched), max_len, dtype=torch.long, device=device)
        lengths = torch.zeros(len(batched), dtype=torch.long, device=device)
        for i, ids in enumerate(batched):
            padded[i, : len(ids)] = torch.tensor(ids, device=device)
            lengths[i] = len(ids)

        mask = lengths_to_padding_mask(lengths, max_len)
        x = self.token_emb(padded)
        x = self.encoder(x, key_padding_mask=mask)

        # 掩码均值池化，忽略 padding 帧。
        valid = (~mask).float().unsqueeze(-1)
        pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled)


def _iter_units(text: str) -> list[tuple[str, str]]:
    segments: list[tuple[str, str]] = []
    for char in text:
        script = "zh" if is_cjk(char) else ("en" if char.isascii() and char.isalpha() else "other")
        if segments and segments[-1][0] == script:
            segments[-1] = (script, segments[-1][1] + char)
        else:
            segments.append((script, char))
    return segments
