"""情感目录：情感名 <-> VAD 锚点 <-> 情感 id。

目录里的 VAD 锚点与 ``configs/prompts.yaml`` 保持一致。情感 id 按声明顺序分配，
供声学模型的情感 embedding 表查表使用（因此顺序一旦发布不应随意改动）。
"""

from __future__ import annotations

from prosodia.control.vad import VADPoint
from prosodia.exceptions import ProsodiaError

# 声明顺序即 id 顺序，不要随意重排。
_CATALOG: dict[str, VADPoint] = {
    "neutral": VADPoint(0.0, 0.0, 0.0),
    "happy": VADPoint(0.8, 0.6, 0.4),
    "sad": VADPoint(-0.7, -0.4, -0.4),
    "angry": VADPoint(-0.6, 0.8, 0.6),
    "fear": VADPoint(-0.6, 0.7, -0.6),
    "surprise": VADPoint(0.3, 0.8, 0.0),
    "gentle": VADPoint(0.5, -0.3, -0.1),
    "excited": VADPoint(0.7, 0.9, 0.5),
}

_NAMES: list[str] = list(_CATALOG)
_INDEX: dict[str, int] = {name: i for i, name in enumerate(_NAMES)}


def emotion_names() -> list[str]:
    """按 id 顺序返回全部情感名。"""

    return list(_NAMES)


def num_emotions() -> int:
    return len(_NAMES)


def anchor(emotion: str) -> VADPoint:
    """返回情感的 VAD 锚点。"""

    try:
        return _CATALOG[emotion]
    except KeyError as exc:
        raise ProsodiaError(
            f"未知情感 {emotion!r}；可选：{', '.join(_NAMES)}"
        ) from exc


def emotion_index(emotion: str) -> int:
    """情感名 -> 整数 id（用于 embedding 查表）。"""

    try:
        return _INDEX[emotion]
    except KeyError as exc:
        raise ProsodiaError(f"未知情感 {emotion!r}") from exc


def vad_for(emotion: str | None, intensity: float = 1.0) -> VADPoint:
    """按情感与强度得到 VAD 坐标；``None`` 视为中性。"""

    if emotion is None:
        return VADPoint()
    return anchor(emotion).scaled(intensity)


def nearest_emotion(point: VADPoint) -> str:
    """检索离给定 VAD 点最近的情感名。"""

    return min(_NAMES, key=lambda name: _CATALOG[name].distance(point))
