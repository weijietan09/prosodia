"""示例 04：流式合成，逐块产出并统计首包延迟。

展示如何从 :class:`StreamingSynthesizer` 逐块取音频；真实部署里可以拿到第一块
就开始播放，无需等整段合成完成。
"""

import time

import numpy as np
import torch

from prosodia.audio.io import save_wav
from prosodia.stream import StreamingSynthesizer
from prosodia.utils.seed import seed_everything


def main() -> None:
    seed_everything(0)
    torch.set_grad_enabled(False)

    streamer = StreamingSynthesizer()
    text = "很高兴见到你！今天我们来聊聊可控语音合成，希望你会喜欢。"

    chunks = []
    start = time.perf_counter()
    first_chunk_at = None
    for i, chunk in enumerate(streamer.stream(text, prompt="开心、语速偏快")):
        if first_chunk_at is None:
            first_chunk_at = time.perf_counter() - start
        chunks.append(chunk)
        print(f"块 {i}: {chunk.shape[0]} 样本")

    wav = np.concatenate(chunks)
    save_wav("demo_stream.wav", wav, streamer.synth.sample_rate)
    total = time.perf_counter() - start
    print(f"首包延迟：{first_chunk_at * 1000:.0f}ms，共 {len(chunks)} 块，总耗时 {total:.2f}s")


if __name__ == "__main__":
    main()
