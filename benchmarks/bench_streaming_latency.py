"""流式首包延迟与实时率（RTF）基准。

对不同的 ``chunk_frames`` 测量：
- 首包延迟（TTFT）：从开始到产出第一块音频的耗时；
- 实时率（RTF）：合成耗时 / 音频时长，越小越好。

模型为随机初始化的参考实现，数值只反映框架开销与分块权衡，不代表真实系统性能。
"""

from __future__ import annotations

import time

import numpy as np
import torch

from prosodia.config import load_config
from prosodia.stream import StreamingSynthesizer
from prosodia.synth import Synthesizer
from prosodia.utils.seed import seed_everything

TEXT = "很高兴见到你！今天我们来聊聊可控语音合成，希望这个小框架对你有帮助。"


def bench_chunk(chunk_frames: int) -> tuple[float, float, int]:
    config = load_config()
    config.streaming.chunk_frames = chunk_frames
    synth = Synthesizer(config=config)
    streamer = StreamingSynthesizer(synthesizer=synth)

    start = time.perf_counter()
    first_at = None
    chunks = []
    for chunk in streamer.stream(TEXT, prompt="开心、语速偏快"):
        if first_at is None:
            first_at = time.perf_counter() - start
        chunks.append(chunk)
    elapsed = time.perf_counter() - start

    wav = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
    audio_sec = wav.shape[0] / synth.sample_rate
    rtf = elapsed / audio_sec if audio_sec > 0 else float("inf")
    return (first_at or elapsed), rtf, len(chunks)


def main() -> None:
    seed_everything(0)
    torch.set_grad_enabled(False)

    print(f"{'chunk_frames':>13} {'TTFT(ms)':>10} {'RTF':>8} {'chunks':>8}")
    for chunk_frames in (16, 32, 64, 128):
        ttft, rtf, n_chunks = bench_chunk(chunk_frames)
        print(f"{chunk_frames:>13} {ttft * 1000:>10.1f} {rtf:>8.2f} {n_chunks:>8}")


if __name__ == "__main__":
    main()
