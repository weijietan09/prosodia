"""流式分块调度。

把一段完整梅尔谱切成若干 ``chunk_frames`` 大小的块逐块出声，从而显著降低首包
延迟。每块可以额外携带 ``lookahead_frames`` 帧的前瞻上下文交给声码器，以缓解块
边界处的相位不连续；真正产出的仍只是本块区间，重叠部分由上层做交叉淡化。
"""

from __future__ import annotations

from dataclasses import dataclass

from prosodia.exceptions import StreamingError


@dataclass(frozen=True)
class ChunkSpan:
    """一个分块的帧区间。

    ``[start, end)`` 是本块产出的区间；``[start, context_end)`` 是喂给声码器的
    区间（含前瞻）。
    """

    start: int
    end: int
    context_end: int


@dataclass
class ChunkScheduler:
    chunk_frames: int
    lookahead_frames: int = 0

    def __post_init__(self) -> None:
        if self.chunk_frames <= 0:
            raise StreamingError("chunk_frames 必须为正")
        if self.lookahead_frames < 0:
            raise StreamingError("lookahead_frames 不能为负")

    def schedule(self, total_frames: int) -> list[ChunkSpan]:
        """把 ``[0, total_frames)`` 切成一串分块。"""

        spans: list[ChunkSpan] = []
        start = 0
        while start < total_frames:
            end = min(start + self.chunk_frames, total_frames)
            # 前瞻不能越过序列末尾。
            context_end = min(end + self.lookahead_frames, total_frames)
            spans.append(ChunkSpan(start, end, context_end))
            start = end
        return spans
