"""示例 03：离线合成一段语音并保存为 wav。

模型为随机初始化的参考实现，主要展示端到端链路是否跑通。
"""

import torch

from prosodia import Synthesizer
from prosodia.audio.io import save_wav
from prosodia.utils.seed import seed_everything


def main() -> None:
    seed_everything(0)
    torch.set_grad_enabled(False)

    synth = Synthesizer()
    n_params = sum(p.numel() for p in synth.model.parameters())
    print(f"声学模型参数量：{n_params / 1e6:.2f}M")

    text = "今天天气真好，我们出去走走吧。"
    wav = synth.synthesize(text, prompt="温柔而缓慢地说")
    save_wav("demo_offline.wav", wav, synth.sample_rate)
    print(f"已写出 demo_offline.wav（{wav.shape[0] / synth.sample_rate:.2f}s）")


if __name__ == "__main__":
    main()
