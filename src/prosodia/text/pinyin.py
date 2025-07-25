"""汉语字音转换（g2p）。

基于 ``pypinyin`` 得到带调拼音，再把每个音节拆成“声母 + 韵母 + 声调”三类
符号。拆分不追求语言学上的绝对严谨，而是保证输出稳定、可映射到符号表，
从而让声调能作为独立通道参与韵律控制。
"""

from __future__ import annotations

from prosodia.text.symbols import FINALS, INITIALS

# 复合声母（zh/ch/sh）需优先匹配，避免被单字符声母截断。
_SORTED_INITIALS = sorted(INITIALS, key=len, reverse=True)
_FINALS_SET = set(FINALS)


def _split_syllable(syllable: str) -> tuple[str | None, str, str]:
    """把形如 ``zhang1`` 的音节拆成 ``(声母, 韵母, 声调符号)``。"""

    tone = "tone5"
    if syllable and syllable[-1].isdigit():
        tone = f"tone{syllable[-1]}"
        syllable = syllable[:-1]

    # pypinyin 用 v 表示 ü，这里保持一致。
    syllable = syllable.replace("ü", "v").replace("u:", "v")

    initial: str | None = None
    rest = syllable
    for cand in _SORTED_INITIALS:
        if syllable.startswith(cand):
            initial = cand
            rest = syllable[len(cand) :]
            break

    final = rest if rest else syllable
    return initial, final, tone


def to_phonemes(text: str) -> list[str]:
    """把一段中文转换成音素符号序列。"""

    try:
        from pypinyin import Style, lazy_pinyin
    except ModuleNotFoundError as exc:  # pragma: no cover - pypinyin 为核心依赖
        from prosodia.exceptions import TextFrontendError

        raise TextFrontendError("中文 g2p 需要安装 pypinyin") from exc

    syllables = lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True)
    tokens: list[str] = []
    for syl in syllables:
        if not syl.strip():
            continue
        initial, final, tone = _split_syllable(syl)
        if initial is not None:
            tokens.append(initial)
        # 韵母不在表中时（如英文串误入），退化为逐字符，交由符号表兜底成 <unk>。
        if final in _FINALS_SET:
            tokens.append(final)
        else:
            tokens.extend(list(final))
        tokens.append(tone)
    return tokens
