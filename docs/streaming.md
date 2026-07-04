# 流式推理设计

## 目标

在不等整段合成完成的前提下，尽快产出第一块音频（降低首包延迟 TTFT），并保证
块与块之间听感连续、无咔哒声。

## 分块方式

声学模型是非自回归的，一次即可得到整段梅尔谱。流式的关键在于把梅尔谱按帧切块、
逐块经声码器出声：

- `chunk_frames`：每块产出的帧数，越小首包越快、单位开销越大；
- `lookahead_frames`：额外交给声码器的前瞻上下文帧数，缓解块边界处的相位不连续，
  但不计入产出区间；
- `overlap_frames`：相邻块交叉淡化的重叠帧数，用于消除块边界咔哒声。

`ChunkScheduler` 把 `[0, T)` 切成一串连续的 `ChunkSpan(start, end, context_end)`，
其中 `[start, end)` 是产出区间，`[start, context_end)` 是喂给声码器的区间（含前瞻，
且封顶到 `T`）。

## 重叠相加

`OverlapAdder` 在相邻块的重叠区做等增益的升余弦（Hann）交叉淡化：淡入与淡出逐点
之和恒为 1，因此过渡平滑、无增益跳变。每块产出后，其尾部 `overlap` 个样本被暂存，
与下一块块首混合；会话结束时 `flush` 取回最后的尾巴。

## 文本流

`stream_texts` 接收文本片段的可迭代对象（逐字到达的字幕、LLM token 流等），先按
句末标点或 `max_chars` 切句，再逐句合成。整段流式过程共享同一个重叠相加器与
`StreamState`，使跨句音频保持连续。`StreamState` 还缓存了只需计算一次的提示风格
向量，避免每块重复编码。

## 延迟与取舍

- 首包延迟 ≈ 合成第一句梅尔 + 第一块声码；`chunk_frames` 越小越低。
- 前瞻和重叠会带来少量额外计算与极小的时长损耗，换取无缝听感。
- 默认 Griffin-Lim 声码器为纯迭代实现、无需权重；追求 RTF 与音质时可换成
  神经声码器（实现 `Vocoder` 协议即可），见 [api-reference](api-reference.md)。

基准脚本 `benchmarks/bench_streaming_latency.py` 会测量不同 `chunk_frames` 下的
首包延迟与实时率（RTF）。
