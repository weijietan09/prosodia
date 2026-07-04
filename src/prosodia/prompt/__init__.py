"""风格 / 情感提示系统：把自然语言提示解析为 :class:`SynthesisControls`。"""

from prosodia.prompt.parser import PromptParser, parse_prompt

__all__ = ["PromptParser", "parse_prompt"]
