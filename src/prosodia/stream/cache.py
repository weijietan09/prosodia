"""流式合成的会话状态（缓存）。

一次流式请求内的复用信息集中放在这里：
- ``style_embed``：提示的风格向量只在会话开始时算一次，之后每个文本块共享，
  避免重复编码（对应神经声码器里跨块复用的 KV / 说话人缓存的定位）；
- 计数器：记录已产出的块数与样本数，便于统计首包延迟、RTF。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class StreamState:
    """单次流式会话的可变状态。"""

    style_embed: torch.Tensor | None = None
    chunk_index: int = 0
    emitted_samples: int = 0

    def advance(self, n_samples: int) -> None:
        self.chunk_index += 1
        self.emitted_samples += n_samples
