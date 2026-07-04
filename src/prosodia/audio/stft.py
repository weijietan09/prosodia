"""基于 torch 的短时傅里叶变换封装。

对 ``torch.stft`` / ``torch.istft`` 做一层薄封装，统一窗函数与参数，并提供
幅度谱接口。声码器（Griffin-Lim）与流式重叠相加都会复用这里的窗。
"""

from __future__ import annotations

import torch


def hann_window(win_length: int, device: torch.device | None = None) -> torch.Tensor:
    """周期性 Hann 窗（与 ``torch.stft`` 默认约定一致）。"""

    return torch.hann_window(win_length, periodic=True, device=device)


def stft(
    wav: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
) -> torch.Tensor:
    """返回复数谱，形状 ``(..., n_fft // 2 + 1, frames)``。"""

    window = hann_window(win_length, device=wav.device)
    return torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        pad_mode="reflect",
        normalized=False,
        return_complex=True,
    )


def magnitude(
    wav: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
) -> torch.Tensor:
    """线性幅度谱。"""

    spec = stft(wav, n_fft, hop_length, win_length)
    return spec.abs()


def istft(
    spec: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    length: int | None = None,
) -> torch.Tensor:
    """复数谱逆变换回波形。"""

    window = hann_window(win_length, device=spec.device)
    return torch.istft(
        spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=length,
    )
