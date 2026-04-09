"""声码器：梅尔谱 -> 波形。

默认提供 **Griffin-Lim** 声码器：先用梅尔滤波器组的伪逆把梅尔谱近似还原成
线性幅度谱，再用迭代相位重建合成波形。它无需任何预训练权重即可离线出声，
适合作为参考实现与冒烟测试的默认后端；追求音质时可换成神经声码器。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
from torch import nn

from prosodia.audio.mel import linear_to_mel_basis, mel_filterbank
from prosodia.audio.stft import istft, stft
from prosodia.registry import Registry


@runtime_checkable
class Vocoder(Protocol):
    """声码器接口：对数梅尔谱 ``(B, n_mels, T)`` -> 波形 ``(B, samples)``。

    任何实现该调用签名的对象都可作为声码器插入合成流水线，方便后续替换为
    HiFi-GAN、Vocos 等神经声码器。
    """

    def __call__(self, log_mel: torch.Tensor) -> torch.Tensor: ...


class GriffinLimVocoder(nn.Module):
    """基于 Griffin-Lim 的确定性声码器。

    输入对数梅尔谱 ``(B, n_mels, T)``，输出波形 ``(B, samples)``。
    """

    inv_mel: torch.Tensor

    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mels: int = 80,
        fmin: float = 0.0,
        fmax: float = 8000.0,
        n_iters: int = 32,
        power: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_iters = n_iters
        self.power = power

        mel_fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)
        self.register_buffer("inv_mel", linear_to_mel_basis(mel_fb))

    def mel_to_linear(self, log_mel: torch.Tensor) -> torch.Tensor:
        """对数梅尔谱 -> 线性幅度谱（非负）。"""

        mel = torch.exp(log_mel)
        linear = torch.matmul(self.inv_mel, mel)
        return torch.clamp(linear, min=0.0)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        mag = self.mel_to_linear(log_mel) ** self.power

        # 帧数过少时，自然重建长度会小于 n_fft，导致 STFT 反射填充越界。
        # 复制末帧把梅尔谱补到最小帧数，使 istft/stft 往返保持帧数一致。
        min_frames = self.n_fft // self.hop_length + 1
        if mag.size(-1) < min_frames:
            pad = min_frames - mag.size(-1)
            mag = torch.nn.functional.pad(mag, (0, pad), mode="replicate")

        n_frames = mag.size(-1)
        length = self.hop_length * (n_frames - 1)

        angles = torch.zeros_like(mag)
        spec = torch.polar(mag, angles)
        for _ in range(self.n_iters):
            wav = istft(spec, self.n_fft, self.hop_length, self.win_length, length=length)
            rebuilt = stft(wav, self.n_fft, self.hop_length, self.win_length)
            phase = rebuilt / (rebuilt.abs() + 1e-8)
            spec = mag * phase
        wav = istft(spec, self.n_fft, self.hop_length, self.win_length, length=length)
        return wav


# 声码器注册表：名字 -> 实现类，供配置按名选择。
VOCODERS: Registry[type] = Registry("vocoder")
VOCODERS.register("griffinlim", GriffinLimVocoder)
