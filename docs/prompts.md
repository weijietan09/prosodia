# 提示语法与情感目录

提示（prompt）是一段自然语言，描述你希望语音「怎么读」。prosodia 用**标签式
解析**把它翻译成一组可解释的控制量 `SynthesisControls`：

- `emotion`：情感类别（命中情感词时置位）；
- `intensity`：情感强度，被「非常 / 稍微」等副词调节；
- `speed` / `pitch` / `energy`：语速 / 基频 / 能量的乘性标量，以 `1.0` 为中性。

命中多个情感词时，取在提示中**出现位置最靠前**的那个；韵律标量则对所有命中的
触发词做累乘。英文关键词按整词匹配（`low` 不会命中 `slowly`），中文按子串匹配。

## 情感目录

每个情感对应一个 VAD 锚点（愉悦度 valence / 唤醒度 arousal / 支配度 dominance，
范围 `[-1, 1]`）。情感 id 按下表顺序分配，供模型情感 embedding 查表。

| 情感 | valence | arousal | dominance | 触发词（部分） |
| --- | --- | --- | --- | --- |
| neutral | 0.0 | 0.0 | 0.0 | 中性、平静、calm |
| happy | 0.8 | 0.6 | 0.4 | 开心、高兴、happy |
| sad | −0.7 | −0.4 | −0.4 | 伤心、难过、sad |
| angry | −0.6 | 0.8 | 0.6 | 生气、愤怒、angry |
| fear | −0.6 | 0.7 | −0.6 | 害怕、恐惧、fear |
| surprise | 0.3 | 0.8 | 0.0 | 惊讶、吃惊、surprise |
| gentle | 0.5 | −0.3 | −0.1 | 温柔、柔和、gentle |
| excited | 0.7 | 0.9 | 0.5 | 激动、兴奋、excited |

## 韵律触发词

| 维度 | 触发词 → 倍率 |
| --- | --- |
| speed | 快 1.35 / 快速 1.4 / 慢 0.7 / 缓慢 0.65 / fast / slow |
| pitch | 高 1.2 / 尖 1.3 / 低 0.85 / 低沉 0.8 / high / low |
| energy | 响 1.3 / 用力 1.4 / 轻 0.75 / loud / soft |

强度副词：`非常/特别` ×1.5、`极其` ×1.8、`稍微/有点` ×0.5（英文 `very` / `slightly`）。

## 示例

```
"用非常开心而快速的语气说"  -> emotion=happy 强度1.5 speed≈1.9
"温柔缓慢地讲述"            -> emotion=gentle speed≈0.46
"speak slow with a sad tone"-> emotion=sad speed=0.7
```

想要连续、可插值的情感（而非离散类别），可直接构造 VAD 坐标，见
[design-notes](design-notes.md)。词典定义在 `prosodia/prompt/lexicon.py`，可自行扩充。
