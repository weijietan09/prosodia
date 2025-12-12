"""梅尔滤波器组与对数梅尔谱。

滤波器组从零实现（HTK 频率刻度），不依赖 librosa，便于离线、可复现地部署。
同时提供近似逆滤波器（伪逆），供 Griffin-Lim 声码器把梅尔谱还原成线性谱。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from prosodia.audio.stft import magnitude


def hz_to_mel(freq: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int = 22050,
    n_fft: int = 1024,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """构造 ``(n_mels, n_fft // 2 + 1)`` 的三角滤波器组。"""

    if fmax is None:
        fmax = sample_rate / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min, mel_max = hz_to_mel(fmin), hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
        rising = (fft_freqs - left) / max(center - left, 1e-8)
        falling = (right - fft_freqs) / max(right - center, 1e-8)
        fb[m - 1] = np.clip(np.minimum(rising, falling), 0.0, None)
    return torch.from_numpy(fb)


def linear_to_mel_basis(mel_fb: torch.Tensor) -> torch.Tensor:
    """近似逆滤波器（伪逆），把梅尔谱粗略映射回线性谱。"""

    return torch.linalg.pinv(mel_fb)


class MelSpectrogram(nn.Module):
    """波形 -> 对数梅尔谱。"""

    mel_basis: torch.Tensor

    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mels: int = 80,
        fmin: float = 0.0,
        fmax: float = 8000.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.eps = eps
        fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)
        self.register_buffer("mel_basis", fb)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """返回形状 ``(..., n_mels, frames)`` 的对数梅尔谱。"""

        mag = magnitude(wav, self.n_fft, self.hop_length, self.win_length)
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(torch.clamp(mel, min=self.eps))
