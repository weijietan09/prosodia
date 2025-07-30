"""英文字音转换（g2p）。

这是一个轻量的“字素级”回退实现：把英文单词按字母展开，交给下游模型学习
字母到发音的映射。它不追求音位级准确度，主要用于中英混排时不至于丢字。
更完整的 ARPAbet 词典可以在此基础上替换 :func:`to_phonemes`。
"""

from __future__ import annotations

# 常见字素二合，先于单字母匹配，稍微贴近真实发音单元。
_DIGRAPHS = ("sh", "ch", "th", "ph", "zh", "ng")


def to_phonemes(text: str) -> list[str]:
    """把一段英文转换成字素符号序列（全部小写字母）。"""

    tokens: list[str] = []
    lowered = text.lower()
    i = 0
    n = len(lowered)
    while i < n:
        ch = lowered[i]
        pair = lowered[i : i + 2]
        if pair in _DIGRAPHS:
            # 二合按两个字母分别入表，保持符号集精简；此处仅用于对齐边界。
            tokens.append(pair[0])
            tokens.append(pair[1])
            i += 2
            continue
        if "a" <= ch <= "z":
            tokens.append(ch)
        i += 1
    return tokens
