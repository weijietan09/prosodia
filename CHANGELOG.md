# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [0.1.0] - 2026-07-05

首个公开版本。

### 新增
- 文本前端：Unicode 规整、中文拼音 g2p、英文字素回退、音素符号表。
- 提示系统：中英双语控制词典、标签式解析器、可学习提示编码器。
- 可控性：`SynthesisControls` 韵律标量、VAD 连续情感空间与 8 类情感目录。
- 声学模型：Transformer 编码 / 解码、条件层归一化、情感 / 风格条件化、
  时长 / 基频 / 能量方差适配器（可控缩放）、分类器无关引导。
- 声码器：Griffin-Lim 参考实现与可插拔 `Vocoder` 协议。
- 流式推理：分块调度、Hann 重叠相加、`StreamingSynthesizer`（支持文本迭代器）。
- 命令行：`synth` / `stream` / `prompt` / `emotions` 子命令。
- 完整开发基建：CI、ruff、mypy、pytest、pre-commit、示例与文档。

[Unreleased]: https://github.com/weijietan09/prosodia/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/weijietan09/prosodia/releases/tag/v0.1.0
