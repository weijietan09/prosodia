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
class Spherical:
    """VAD 的球坐标表示。

    ``radius`` 天然对应“情感强度”，``azimuth`` / ``elevation`` 描述情感在
    VAD 球面上的方向。把强度与方向解耦后，可以固定情感只调强度，或固定强度
    在情感之间平滑旋转。
    """

    radius: float = 0.0
    azimuth: float = 0.0
    elevation: float = 0.0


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

    def to_spherical(self) -> Spherical:
        """转换到球坐标（radius=强度，azimuth/elevation=方向）。"""

        radius = math.sqrt(
            self.valence**2 + self.arousal**2 + self.dominance**2
        )
        if radius < 1e-8:
            return Spherical(0.0, 0.0, 0.0)
        azimuth = math.atan2(self.arousal, self.valence)
        elevation = math.asin(max(-1.0, min(1.0, self.dominance / radius)))
        return Spherical(radius, azimuth, elevation)

    @classmethod
    def from_spherical(cls, sph: Spherical) -> VADPoint:
        """由球坐标还原 VAD 点。"""

        cos_e = math.cos(sph.elevation)
        return cls(
            sph.radius * cos_e * math.cos(sph.azimuth),
            sph.radius * cos_e * math.sin(sph.azimuth),
            sph.radius * math.sin(sph.elevation),
        )
