"""wav 读写。

只依赖标准库 ``wave`` 与 numpy，处理单声道 16-bit PCM。这样在最小依赖下也能
落盘试听，避免引入额外的音频后端。
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def save_wav(path: str | Path, wav: np.ndarray, sample_rate: int = 22050) -> None:
    """把 ``[-1, 1]`` 的浮点波形写成 16-bit PCM wav。"""

    data = np.asarray(wav, dtype=np.float32).reshape(-1)
    data = np.clip(data, -1.0, 1.0)
    pcm = (data * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm.tobytes())


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """读取单声道 wav，返回 ``([-1, 1] 浮点波形, 采样率)``。"""

    with wave.open(str(path), "rb") as fh:
        sample_rate = fh.getframerate()
        n_frames = fh.getnframes()
        raw = fh.readframes(n_frames)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    return pcm / 32768.0, sample_rate
