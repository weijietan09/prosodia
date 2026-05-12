# 使用指南

## 安装

```bash
pip install -e ".[dev]"
# CPU 版 torch（如需）：
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

要求 Python ≥ 3.10。

## 离线合成

```python
from prosodia import Synthesizer

synth = Synthesizer()                      # 随机初始化的参考模型
wav = synth.synthesize(
    "今天天气真好，我们出去走走吧。",
    prompt="温柔而缓慢地说",               # 自然语言提示
)
print(wav.shape, synth.sample_rate)
```

也可以绕过提示，直接给出控制量：

```python
from prosodia import SynthesisControls

wav = synth.synthesize(
    "Hello world.",
    controls=SynthesisControls(emotion="happy", speed=1.3, pitch=1.1, intensity=1.2),
)
```

保存为 wav：

```python
from prosodia.audio.io import save_wav

save_wav("out.wav", wav, synth.sample_rate)
```

## 流式合成

```python
from prosodia import StreamingSynthesizer

streamer = StreamingSynthesizer()
for chunk in streamer.stream("很高兴见到你！我们来聊聊可控语音合成。", prompt="开心、语速偏快"):
    play(chunk)   # 拿到一块就能播一块
```

从文本片段的迭代器（如字幕 / LLM token 流）流式合成：

```python
for chunk in streamer.stream_texts(token_stream, prompt="平静叙述"):
    play(chunk)
```

## 命令行

```bash
prosodia synth "你好世界" -o out.wav --prompt "开心地说"
prosodia stream "你好世界，欢迎使用 prosodia。" -o stream.wav
prosodia prompt "非常生气地大声质问"     # 只看解析结果
prosodia emotions                         # 列出内置情感与 VAD 锚点
```

更细的控制量与提示语法见 [prompts.md](prompts.md)，流式参数见 [streaming.md](streaming.md)。
