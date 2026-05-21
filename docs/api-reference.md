# API 参考

只列出稳定的公开接口。完整签名以源码为准。

## 顶层导出（`prosodia`）

| 名称 | 说明 |
| --- | --- |
| `Synthesizer` | 离线合成器 |
| `StreamingSynthesizer` | 流式合成器 |
| `SynthesisControls` | 合成控制量数据类 |
| `PromptParser` / `parse_prompt` | 提示解析 |
| `TextFrontend` | 文本前端（规整 + g2p） |
| `ProsodiaConfig` / `load_config` | 配置 |
| `emotion_names` | 列出内置情感 |

## `Synthesizer`

```python
Synthesizer(config=None, frontend=None, model=None, prompt_encoder=None, vocoder=None, device="cpu")

synth.synthesize(text, prompt=None, controls=None, use_cfg=True) -> np.ndarray   # 波形 [-1, 1]
synth.text_to_mel(text, prompt=None, controls=None, use_cfg=True) -> Tensor      # (1, T, n_mels)
synth.sample_rate -> int
```

## `StreamingSynthesizer`

```python
StreamingSynthesizer(synthesizer=None, config=None)

streamer.stream(text, prompt=None, controls=None, use_cfg=True) -> Iterator[np.ndarray]
streamer.stream_texts(pieces, prompt=None, controls=None, use_cfg=True, max_chars=60) -> Iterator[np.ndarray]
```

## `SynthesisControls`

```python
SynthesisControls(speed=1.0, pitch=1.0, energy=1.0, emotion=None, intensity=1.0)

c.duration_control -> float     # 1 / speed
c.merged(**changes) -> SynthesisControls
c.describe() -> str
```

所有标量以 `1.0` 为中性，构造时会被裁剪到合理范围。

## 情感与 VAD（`prosodia.control`）

```python
from prosodia.control.emotion import emotion_names, anchor, emotion_index, vad_for, nearest_emotion
from prosodia.control.vad import VADPoint, Spherical

VADPoint(valence, arousal, dominance)
  .scaled(intensity) / .lerp(other, alpha) / .distance(other)
  .to_spherical() -> Spherical / VADPoint.from_spherical(sph)
```

## 声码器协议（`prosodia.models.vocoder`）

```python
class Vocoder(Protocol):
    def __call__(self, log_mel: Tensor) -> Tensor: ...   # (B, n_mels, T) -> (B, samples)
```

内置 `GriffinLimVocoder`；通过 `VOCODERS` 注册表按名选择或注册自定义实现。

## 模型（`prosodia.models`）

`AcousticModel`、`MultiHeadAttention`、`TransformerStack`、`VarianceAdaptor`、
`EmotionStyleConditioner`、`ConditionalLayerNorm`、`LengthRegulator` 等均可单独使用，
签名见源码。
