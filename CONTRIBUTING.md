# 贡献指南

欢迎参与 prosodia！无论是修 bug、加特性、补文档还是提想法，都很感谢。

## 开发环境

```bash
pip install -e ".[dev]"
pre-commit install
```

## 提交前自检

请确保以下检查通过（CI 也会跑同样的检查）：

```bash
ruff check .
ruff format --check .
mypy src/prosodia
pytest
```

新增或修改代码时，请：

- 为公开函数写类型注解与简短 docstring；
- 补充对应测试（`tests/` 下按模块组织）；
- 用中文写面向用户的文档与注释，保持与现有风格一致。

## 分支与提交

- 从 `main` 拉分支开发，通过 PR 合并。
- 提交信息推荐用简洁的约定式风格（`feat:` / `fix:` / `docs:` …），但不强制。
- 一个 PR 聚焦一件事，便于评审。

## 添加新的可控维度或声码器

- 新情感 / 触发词：改 `prosodia/control/emotion.py` 与 `prosodia/prompt/lexicon.py`，
  并在 `docs/prompts.md` 补充说明。
- 新声码器：实现 `prosodia.models.vocoder.Vocoder` 协议，并注册到 `VOCODERS`。

## 行为准则

参与本项目即表示你同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
