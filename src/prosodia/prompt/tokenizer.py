"""提示分词。

中文没有空格，英文以空格 / 标点分隔，因此这里同时保留两种视图：
- ``text``：小写、压缩空白后的整串，用于中文关键词的子串匹配；
- ``words``：拉丁词元集合，用于英文关键词的整词匹配，避免 ``low`` 命中
  ``slowly`` 这类误匹配。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NON_WORD = re.compile(r"[^0-9a-z一-鿿]+")


@dataclass(frozen=True)
class TokenizedPrompt:
    text: str
    words: tuple[str, ...]

    def contains(self, keyword: str) -> bool:
        """英文关键词按整词匹配，含中文的关键词按子串匹配。"""

        if keyword.isascii():
            return keyword in self.words
        return keyword in self.text


def tokenize(prompt: str) -> TokenizedPrompt:
    text = prompt.strip().lower()
    words = tuple(w for w in _NON_WORD.split(text) if w and w.isascii())
    return TokenizedPrompt(text=text, words=words)
