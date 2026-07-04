"""音素符号表。

符号集合覆盖三部分：
- 特殊标记：``<pad> <bos> <eos> <unk> <sil>``（``<sil>`` 用于标点带来的停顿）；
- 汉语拼音的声母 / 韵母，以及 1-5 声调（轻声记为 5）；
- 英文回退用的 26 个小写字母。

之所以把声调作为独立符号，是为了让韵律控制可以单独作用在声调 embedding 上，
而不必和音色纠缠在一起。
"""

from __future__ import annotations

from dataclasses import dataclass

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SIL = "<sil>"
WORD_BOUNDARY = "<wb>"

SPECIAL = [PAD, BOS, EOS, UNK, SIL, WORD_BOUNDARY]

# 汉语拼音声母
INITIALS = [
    "b",
    "p",
    "m",
    "f",
    "d",
    "t",
    "n",
    "l",
    "g",
    "k",
    "h",
    "j",
    "q",
    "x",
    "zh",
    "ch",
    "sh",
    "r",
    "z",
    "c",
    "s",
    "y",
    "w",
]

# 汉语拼音韵母（含介音组合，覆盖普通话常见音节）
FINALS = [
    "a",
    "o",
    "e",
    "i",
    "u",
    "v",
    "er",
    "ai",
    "ei",
    "ao",
    "ou",
    "an",
    "en",
    "ang",
    "eng",
    "ong",
    "ia",
    "ie",
    "iao",
    "iu",
    "ian",
    "in",
    "iang",
    "ing",
    "iong",
    "ua",
    "uo",
    "uai",
    "ui",
    "uan",
    "un",
    "uang",
    "ueng",
    "ve",
    "van",
    "vn",
]

TONES = ["tone1", "tone2", "tone3", "tone4", "tone5"]

LETTERS = list("abcdefghijklmnopqrstuvwxyz")

PUNCT = list("，。！？、；：,.!?;:")


@dataclass(frozen=True)
class Symbols:
    """不可变的符号表，提供符号与整数 id 的双向映射。"""

    symbols: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("符号表中存在重复项")

    @property
    def pad_id(self) -> int:
        return self.index(PAD)

    @property
    def bos_id(self) -> int:
        return self.index(BOS)

    @property
    def eos_id(self) -> int:
        return self.index(EOS)

    @property
    def unk_id(self) -> int:
        return self.index(UNK)

    def __len__(self) -> int:
        return len(self.symbols)

    def index(self, symbol: str) -> int:
        """符号 -> id，未登录符号回退到 ``<unk>``。"""

        mapping = self._to_id
        return mapping.get(symbol, mapping[UNK])

    def symbol(self, index: int) -> str:
        """id -> 符号。"""

        return self.symbols[index]

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.index(t) for t in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.symbol(i) for i in ids]

    @property
    def _to_id(self) -> dict[str, int]:
        # 惰性构建映射并缓存在实例上（frozen 数据类用 object.__setattr__ 绕过只读）。
        cached = self.__dict__.get("_cache")
        if cached is None:
            cached = {s: i for i, s in enumerate(self.symbols)}
            object.__setattr__(self, "_cache", cached)
        return cached


def default_symbols() -> Symbols:
    """构造框架默认的中英双语符号表。"""

    ordered: list[str] = []
    for group in (SPECIAL, INITIALS, FINALS, TONES, LETTERS, PUNCT):
        for sym in group:
            if sym not in ordered:
                ordered.append(sym)
    return Symbols(tuple(ordered))
