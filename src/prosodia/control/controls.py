"""合成控制量 :class:`SynthesisControls`。

这是提示系统与声学模型之间的“契约”：提示解析器把自然语言映射成一组
可解释的标量与情感标签，声学模型再据此调整时长、基频与能量，并选择情感
条件向量。所有标量都以 ``1.0`` 为中性值。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

_MIN = 0.1
_MAX = 4.0


def _clamp(value: float, low: float = _MIN, high: float = _MAX) -> float:
    return max(low, min(high, float(value)))


@dataclass(frozen=True)
class SynthesisControls:
    """驱动情感与韵律的可控量。

    参数
    ----
    speed:
        语速倍率，``>1`` 更快、``<1`` 更慢；内部换算为时长控制 ``1 / speed``。
    pitch:
        基频缩放倍率，``>1`` 音调更高。
    energy:
        能量（响度）缩放倍率。
    emotion:
        情感类别名（如 ``"happy"``）；``None`` 表示中性。
    intensity:
        情感强度，``0`` 接近中性，``1`` 为该情感的典型强度，可适度 ``>1``。
    """

    speed: float = 1.0
    pitch: float = 1.0
    energy: float = 1.0
    emotion: str | None = None
    intensity: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "speed", _clamp(self.speed))
        object.__setattr__(self, "pitch", _clamp(self.pitch))
        object.__setattr__(self, "energy", _clamp(self.energy))
        object.__setattr__(self, "intensity", _clamp(self.intensity, 0.0, 3.0))

    @property
    def duration_control(self) -> float:
        """时长控制标量：语速越快，时长越短。"""

        return 1.0 / self.speed

    def merged(self, **changes: Any) -> SynthesisControls:
        """返回覆盖了部分字段的新实例（原实例不变）。"""

        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speed": self.speed,
            "pitch": self.pitch,
            "energy": self.energy,
            "emotion": self.emotion,
            "intensity": self.intensity,
        }

    def describe(self) -> str:
        """人类可读的一行描述，供 CLI 打印。"""

        emo = self.emotion or "neutral"
        return (
            f"emotion={emo}(强度{self.intensity:.2f}) "
            f"speed={self.speed:.2f} pitch={self.pitch:.2f} energy={self.energy:.2f}"
        )
