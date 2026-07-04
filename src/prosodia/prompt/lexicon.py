"""中英双语控制词典。

把提示里的触发词映射到情感类别或韵律标量。标量以乘性方式作用在中性值
``1.0`` 上；强度副词（"非常" / "稍微"）则调节情感强度。词典有意保持精简、
可读，鼓励使用方按领域自行扩充。
"""

from __future__ import annotations

# 触发词 -> 情感类别
EMOTION_KEYWORDS: dict[str, str] = {
    # neutral
    "中性": "neutral",
    "平静": "neutral",
    "平淡": "neutral",
    "neutral": "neutral",
    "calm": "neutral",
    # happy
    "开心": "happy",
    "高兴": "happy",
    "愉快": "happy",
    "欢快": "happy",
    "happy": "happy",
    "cheerful": "happy",
    "joyful": "happy",
    # sad
    "伤心": "sad",
    "难过": "sad",
    "低落": "sad",
    "悲伤": "sad",
    "sad": "sad",
    "down": "sad",
    # angry
    "生气": "angry",
    "愤怒": "angry",
    "恼火": "angry",
    "angry": "angry",
    "mad": "angry",
    # fear
    "害怕": "fear",
    "恐惧": "fear",
    "惊恐": "fear",
    "fear": "fear",
    "scared": "fear",
    # surprise
    "惊讶": "surprise",
    "吃惊": "surprise",
    "意外": "surprise",
    "surprise": "surprise",
    "surprised": "surprise",
    # gentle
    "温柔": "gentle",
    "柔和": "gentle",
    "亲切": "gentle",
    "gentle": "gentle",
    "tender": "gentle",
    # excited
    "激动": "excited",
    "兴奋": "excited",
    "excited": "excited",
    "thrilled": "excited",
}

# 触发词 -> 语速倍率
SPEED_KEYWORDS: dict[str, float] = {
    "快": 1.35,
    "快速": 1.4,
    "急促": 1.5,
    "慢": 0.7,
    "缓慢": 0.65,
    "慢速": 0.7,
    "fast": 1.35,
    "quick": 1.4,
    "slow": 0.7,
}

# 触发词 -> 基频倍率
PITCH_KEYWORDS: dict[str, float] = {
    "高": 1.2,
    "尖": 1.3,
    "低沉": 0.8,
    "低": 0.85,
    "high": 1.2,
    "low": 0.85,
    "deep": 0.8,
}

# 触发词 -> 能量倍率
ENERGY_KEYWORDS: dict[str, float] = {
    "响": 1.3,
    "用力": 1.4,
    "有力": 1.3,
    "轻": 0.75,
    "柔弱": 0.7,
    "loud": 1.3,
    "soft": 0.8,
    "weak": 0.7,
}

# 强度副词 -> 情感强度乘子
INTENSITY_KEYWORDS: dict[str, float] = {
    "非常": 1.5,
    "特别": 1.5,
    "极其": 1.8,
    "十分": 1.4,
    "稍微": 0.5,
    "有点": 0.6,
    "略微": 0.5,
    "very": 1.5,
    "slightly": 0.5,
    "extremely": 1.8,
}
