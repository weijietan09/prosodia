"""文本规整。

把原始输入收敛到一个干净、可预测的形式，供后续 g2p 使用：
- Unicode NFKC 归一（全角转半角、兼容字符统一）；
- 去除控制字符；
- 合并连续空白。
"""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# 零宽字符（零宽空格 / 连接符 / BOM 等）在复制粘贴的文本里很常见，需先剔除，
# 否则会被误当作有效字符送入 g2p。
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def normalize_text(text: str) -> str:
    """返回规整后的文本。"""

    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub("", text)
    text = _WS.sub(" ", text)
    return text.strip()


def is_cjk(char: str) -> bool:
    """判断单个字符是否为 CJK 汉字。"""

    return "一" <= char <= "鿿"


def split_scripts(text: str) -> list[tuple[str, str]]:
    """按“汉字 / 拉丁 / 其它”把文本切成连续片段。

    返回 ``(script, chunk)`` 列表，``script`` 取值 ``"zh"`` / ``"en"`` / ``"other"``。
    这样中英混排时可以对每段分别选择合适的 g2p。
    """

    segments: list[tuple[str, str]] = []
    for char in text:
        if is_cjk(char):
            script = "zh"
        elif char.isascii() and char.isalpha():
            script = "en"
        else:
            script = "other"
        if segments and segments[-1][0] == script:
            segments[-1] = (script, segments[-1][1] + char)
        else:
            segments.append((script, char))
    return segments
