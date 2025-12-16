"""跨块重叠相加（overlap-add）。

各文本块是独立合成的，边界处直接拼接会产生咔哒声。这里在相邻块的重叠区做
等增益的升余弦淡入淡出交叉淡化，把边界抹平。淡入 + 淡出恒为 1，保证平滑过渡。
"""

from __future__ import annotations

import numpy as np


def hann_fades(overlap: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(fade_in, fade_out)``，两者逐点之和恒为 1。"""

    if overlap <= 1:
        return np.ones(max(overlap, 0), dtype=np.float32), np.ones(
            max(overlap, 0), dtype=np.float32
        )
    t = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(np.pi * t))
    fade_out = 1.0 - fade_in
    return fade_in.astype(np.float32), fade_out.astype(np.float32)


class OverlapAdder:
    """把独立音频块交叉淡化成连续流。

    ``process`` 逐块输入、返回可立即产出的样本；块尾 ``overlap`` 个样本被暂存，
    与下一块块首交叉淡化。会话结束时用 ``flush`` 取回最后的尾巴。
    """

    def __init__(self, overlap: int) -> None:
        self.overlap = max(0, overlap)
        self._tail: np.ndarray | None = None
        self._fade_in, self._fade_out = hann_fades(self.overlap)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float32)
        if self.overlap == 0:
            return chunk

        if self._tail is None:
            if len(chunk) <= self.overlap:
                self._tail = chunk
                return np.zeros(0, dtype=np.float32)
            self._tail = chunk[-self.overlap :].copy()
            return chunk[: -self.overlap]

        m = min(len(self._tail), len(chunk), self.overlap)
        blended = self._tail[:m] * self._fade_out[:m] + chunk[:m] * self._fade_in[:m]

        if len(chunk) <= self.overlap:
            # 整块都落在重叠区：产出混合部分，剩余继续作为尾巴。
            self._tail = chunk[m:]
            return blended
        body = chunk[m : -self.overlap]
        self._tail = chunk[-self.overlap :].copy()
        return np.concatenate([blended, body])

    def flush(self) -> np.ndarray:
        tail = self._tail if self._tail is not None else np.zeros(0, dtype=np.float32)
        self._tail = None
        return tail
