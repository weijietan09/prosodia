"""示例 02：探索 VAD 情感空间。

演示情感锚点、强度缩放、情感插值与球坐标（强度 / 方向解耦）。
"""

from prosodia.control.emotion import anchor, emotion_names, nearest_emotion
from prosodia.control.vad import VADPoint


def main() -> None:
    print("内置情感锚点：")
    for name in emotion_names():
        v = anchor(name)
        sph = v.to_spherical()
        print(
            f"  {name:<10} VAD=({v.valence:+.2f},{v.arousal:+.2f},{v.dominance:+.2f}) "
            f"半径(强度)={sph.radius:.2f}"
        )

    print("\n强度缩放（happy）：")
    for scale in (0.25, 0.5, 1.0):
        v = anchor("happy").scaled(scale)
        print(f"  强度 {scale:.2f} -> ({v.valence:+.2f},{v.arousal:+.2f},{v.dominance:+.2f})")

    print("\n情感插值 happy -> sad：")
    for alpha in (0.0, 0.5, 1.0):
        v = anchor("happy").lerp(anchor("sad"), alpha)
        print(f"  alpha={alpha:.1f} -> 最近情感 {nearest_emotion(v)}")

    mixed = VADPoint(0.1, 0.7, 0.2)
    print(f"\n自定义点 {mixed.as_tuple()} 最近情感：{nearest_emotion(mixed)}")


if __name__ == "__main__":
    main()
