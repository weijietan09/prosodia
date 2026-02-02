# 示例

这些脚本从易到难演示 prosodia 的用法。默认模型为随机初始化的参考实现，
音质不代表真实效果，重点在于跑通「提示 -> 控制 -> 情感 / 韵律 -> （流式）波形」
的完整链路。

| 脚本 | 说明 |
| --- | --- |
| `01_prompt_to_controls.py` | 把自然语言提示解析成可控量，无需 torch |
| `02_emotion_vad_space.py`  | 探索 VAD 情感空间与球坐标表示 |
| `03_offline_synthesis.py`  | 一次性合成一段语音并存成 wav |
| `04_streaming_synthesis.py`| 流式合成，逐块产出并统计首包延迟 |

运行：

```bash
python examples/01_prompt_to_controls.py
```
