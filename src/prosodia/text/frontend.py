"""文本前端流水线：规整 -> 分块 -> g2p -> 符号编码。"""

from __future__ import annotations

from prosodia.text import english, pinyin
from prosodia.text.normalize import normalize_text, split_scripts
from prosodia.text.symbols import (
    BOS,
    EOS,
    PUNCT,
    SIL,
    WORD_BOUNDARY,
    Symbols,
    default_symbols,
)

_PUNCT_SET = set(PUNCT)


class TextFrontend:
    """把原始文本转成音素符号 id 序列。

    支持中英混排：对每个连续片段按语种分派到对应的 g2p，标点转为停顿符
    ``<sil>``，空格转为词边界 ``<wb>``，最后用 ``<bos>`` / ``<eos>`` 包裹。
    """

    def __init__(self, symbols: Symbols | None = None) -> None:
        self.symbols = symbols or default_symbols()

    def g2p(self, text: str) -> list[str]:
        """返回音素符号（字符串）序列。"""

        norm = normalize_text(text)
        tokens: list[str] = [BOS]
        for script, chunk in split_scripts(norm):
            if script == "zh":
                tokens.extend(pinyin.to_phonemes(chunk))
            elif script == "en":
                tokens.extend(english.to_phonemes(chunk))
                tokens.append(WORD_BOUNDARY)
            else:
                tokens.extend(self._handle_other(chunk))
        tokens.append(EOS)
        return tokens

    @staticmethod
    def _handle_other(chunk: str) -> list[str]:
        out: list[str] = []
        for char in chunk:
            if char in _PUNCT_SET:
                out.append(SIL)
            elif char == " ":
                out.append(WORD_BOUNDARY)
            # 其它符号（emoji 等）直接忽略。
        return out

    def encode(self, text: str) -> list[int]:
        """返回音素 id 序列。"""

        return self.symbols.encode(self.g2p(text))

    def __call__(self, text: str) -> list[int]:
        return self.encode(text)
