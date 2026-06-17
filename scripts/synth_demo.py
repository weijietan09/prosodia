#!/usr/bin/env python
"""快速演示：用同一句话、不同提示各合成一段并保存，便于对比语气差异。"""

from __future__ import annotations

import torch

from prosodia import Synthesizer
from prosodia.audio.io import save_wav
from prosodia.utils.seed import seed_everything

TEXT = "今天真是美好的一天。"
PROMPTS = {
    "happy": "非常开心而快速地说",
    "gentle": "温柔缓慢地说",
    "angry": "生气地、大声地说",
}


def main() -> None:
    seed_everything(0)
    torch.set_grad_enabled(False)
    synth = Synthesizer()
    for name, prompt in PROMPTS.items():
        wav = synth.synthesize(TEXT, prompt=prompt)
        out = f"demo_{name}.wav"
        save_wav(out, wav, synth.sample_rate)
        print(f"{name:<8} -> {out}（{wav.shape[0] / synth.sample_rate:.2f}s）")


if __name__ == "__main__":
    main()
