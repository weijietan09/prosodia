"""流式合成器：随文本增量产出音频块。

对每段文本先合成完整梅尔谱，再按 :class:`ChunkScheduler` 切块，逐块经声码器
出声，并用 :class:`OverlapAdder` 在块边界做交叉淡化。相比一次性合成，首包延迟
大幅降低——拿到第一块梅尔就能开始播放。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

from prosodia.config import ProsodiaConfig
from prosodia.control.controls import SynthesisControls
from prosodia.stream.cache import StreamState
from prosodia.stream.chunker import ChunkScheduler
from prosodia.stream.overlap import OverlapAdder
from prosodia.synth import Synthesizer

_BOUNDARY = "。！？；.!?;\n"


class StreamingSynthesizer:
    def __init__(
        self,
        synthesizer: Synthesizer | None = None,
        config: ProsodiaConfig | None = None,
    ) -> None:
        self.synth = synthesizer or Synthesizer(config=config)
        self.config = self.synth.config
        sc = self.config.streaming
        self.scheduler = ChunkScheduler(sc.chunk_frames, sc.lookahead_frames)
        self.hop_length = self.config.audio.hop_length
        self.overlap_samples = sc.overlap_frames * self.hop_length

    def stream(
        self,
        text: str,
        prompt: str | None = None,
        controls: SynthesisControls | None = None,
        use_cfg: bool = True,
    ) -> Iterator[np.ndarray]:
        """流式合成单段文本，逐块产出 ``[-1, 1]`` 波形。"""

        adder = OverlapAdder(self.overlap_samples)
        state = StreamState()
        yield from self._stream_one(text, prompt, controls, use_cfg, adder, state)
        tail = adder.flush()
        if tail.size:
            yield tail

    def _stream_one(
        self,
        text: str,
        prompt: str | None,
        controls: SynthesisControls | None,
        use_cfg: bool,
        adder: OverlapAdder,
        state: StreamState,
    ) -> Iterator[np.ndarray]:
        mel = self.synth.text_to_mel(text, prompt=prompt, controls=controls, use_cfg=use_cfg)
        mel_bnt = mel.transpose(1, 2)  # (1, n_mels, T)
        total = mel_bnt.size(-1)

        for span in self.scheduler.schedule(total):
            block = mel_bnt[..., span.start : span.context_end]
            wav = self.synth.vocoder(block).squeeze(0).detach().cpu().numpy()
            emit_samples = (span.end - span.start) * self.hop_length
            wav = np.asarray(wav[:emit_samples], dtype=np.float32)
            out = adder.process(wav)
            if out.size:
                state.advance(out.size)
                yield out

    def stream_texts(
        self,
        pieces: Iterable[str],
        prompt: str | None = None,
        controls: SynthesisControls | None = None,
        use_cfg: bool = True,
        max_chars: int = 60,
    ) -> Iterator[np.ndarray]:
        """从文本片段的可迭代对象增量合成（如逐字到达的字幕 / LLM token 流）。

        片段先按句末标点或 ``max_chars`` 切成句子，再逐句合成；整段流式过程共享
        同一个重叠相加器，使跨句音频保持连续。
        """

        adder = OverlapAdder(self.overlap_samples)
        state = StreamState()
        for sentence in self._segment(pieces, max_chars):
            yield from self._stream_one(sentence, prompt, controls, use_cfg, adder, state)
        tail = adder.flush()
        if tail.size:
            yield tail

    @staticmethod
    def _segment(pieces: Iterable[str], max_chars: int) -> Iterator[str]:
        buffer = ""
        for piece in pieces:
            buffer += piece
            while True:
                idx = next((i for i, ch in enumerate(buffer) if ch in _BOUNDARY), None)
                if idx is not None:
                    sentence = buffer[: idx + 1].strip()
                    buffer = buffer[idx + 1 :]
                    if sentence:
                        yield sentence
                elif len(buffer) >= max_chars:
                    yield buffer[:max_chars].strip()
                    buffer = buffer[max_chars:]
                else:
                    break
        if buffer.strip():
            yield buffer.strip()
