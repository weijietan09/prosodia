"""VAD 情感空间。

用三维连续坐标刻画情感：
- **valence（愉悦度）** 正向愉快、负向不快；
- **arousal（唤醒度）** 平静到激动；
- **dominance（支配度）** 受控到主导。

三个分量都归一化到 ``[-1, 1]``。连续表示让“情感强度”可以简单地做原点缩放，
不同情感之间也能线性插值，得到混合情感。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, float(x)))


@dataclass(frozen=True)
class VADPoint:
    """VAD 空间中的一点。"""

    valence: float = 0.0
    arousal: float = 0.0
    dominance: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "valence", _clip(self.valence))
        object.__setattr__(self, "arousal", _clip(self.arousal))
        object.__setattr__(self, "dominance", _clip(self.dominance))

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.valence, self.arousal, self.dominance)

    def scaled(self, intensity: float) -> VADPoint:
        """以中性点（原点）为中心缩放，实现情感强度调节。"""

        return VADPoint(
            self.valence * intensity,
            self.arousal * intensity,
            self.dominance * intensity,
        )

    def lerp(self, other: VADPoint, alpha: float) -> VADPoint:
        """向 ``other`` 线性插值，``alpha`` 取 ``[0, 1]``，用于混合情感。"""

        a = max(0.0, min(1.0, alpha))
        return VADPoint(
            self.valence + (other.valence - self.valence) * a,
            self.arousal + (other.arousal - self.arousal) * a,
            self.dominance + (other.dominance - self.dominance) * a,
        )

    def distance(self, other: VADPoint) -> float:
        """欧氏距离，用于最近情感检索。"""

        dv = self.valence - other.valence
        da = self.arousal - other.arousal
        dd = self.dominance - other.dominance
        return math.sqrt(dv * dv + da * da + dd * dd)
