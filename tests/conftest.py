"""pytest 公共夹具。

统一提供一个“迷你”配置与合成器：维度极小，能在 CPU 上毫秒级跑完，用于验证
数据流形状与端到端链路，而非音质。
"""

from __future__ import annotations

import pytest
import torch

from prosodia.config import (
    AudioConfig,
    ModelConfig,
    PromptModelConfig,
    ProsodiaConfig,
    StreamingConfig,
    VarianceConfig,
)
from prosodia.synth import Synthesizer
from prosodia.utils.seed import seed_everything


@pytest.fixture(autouse=True)
def _fixed_seed() -> None:
    seed_everything(0)
    torch.set_grad_enabled(False)


@pytest.fixture
def tiny_config() -> ProsodiaConfig:
    return ProsodiaConfig(
        audio=AudioConfig(
            sample_rate=8000,
            n_fft=256,
            hop_length=64,
            win_length=256,
            n_mels=20,
            fmin=0.0,
            fmax=4000.0,
        ),
        model=ModelConfig(
            hidden_dim=16,
            n_heads=2,
            n_enc_layers=2,
            n_dec_layers=2,
            ffn_dim=32,
            conv_kernel=3,
            dropout=0.0,
        ),
        variance=VarianceConfig(
            filter_size=16,
            kernel_size=3,
            dropout=0.0,
            n_bins=16,
        ),
        prompt=PromptModelConfig(embed_dim=16, n_layers=1, n_heads=2, max_tokens=16),
        streaming=StreamingConfig(chunk_frames=8, lookahead_frames=2, overlap_frames=2),
        n_emotions=8,
        cfg_scale=1.5,
    )


@pytest.fixture
def tiny_synth(tiny_config: ProsodiaConfig) -> Synthesizer:
    return Synthesizer(config=tiny_config)
