"""离线合成器：文本 + 提示 -> 梅尔谱。

把文本前端、提示系统、可控声学模型串起来，对外给出简单的一步式接口。模型
默认随机初始化（参考实现），接入训练好的权重后即可产出高质量语音。
"""

from __future__ import annotations

import numpy as np
import torch

from prosodia.config import ProsodiaConfig, load_config
from prosodia.control.controls import SynthesisControls
from prosodia.control.emotion import emotion_index, vad_for
from prosodia.models.acoustic import AcousticModel
from prosodia.models.vocoder import GriffinLimVocoder
from prosodia.prompt.encoder import PromptEncoder
from prosodia.prompt.parser import parse_prompt
from prosodia.text.frontend import TextFrontend


class Synthesizer:
    def __init__(
        self,
        config: ProsodiaConfig | None = None,
        frontend: TextFrontend | None = None,
        model: AcousticModel | None = None,
        prompt_encoder: PromptEncoder | None = None,
        vocoder: torch.nn.Module | None = None,
        device: str = "cpu",
    ) -> None:
        self.config = config or load_config()
        self.device = torch.device(device)
        self.frontend = frontend or TextFrontend()
        self.symbols = self.frontend.symbols

        style_dim = self.config.prompt.embed_dim
        self.prompt_encoder = (
            prompt_encoder
            or PromptEncoder(
                embed_dim=style_dim,
                n_layers=self.config.prompt.n_layers,
                n_heads=self.config.prompt.n_heads,
                max_tokens=self.config.prompt.max_tokens,
            )
        ).to(self.device)

        self.model = (model or self._build_model(style_dim)).to(self.device)
        self.vocoder = (vocoder or self._build_vocoder()).to(self.device)

    def _build_vocoder(self) -> GriffinLimVocoder:
        a = self.config.audio
        return GriffinLimVocoder(
            sample_rate=a.sample_rate,
            n_fft=a.n_fft,
            hop_length=a.hop_length,
            win_length=a.win_length,
            n_mels=a.n_mels,
            fmin=a.fmin,
            fmax=a.fmax,
        )

    def _build_model(self, style_dim: int) -> AcousticModel:
        m, a, v = self.config.model, self.config.audio, self.config.variance
        return AcousticModel(
            n_symbols=len(self.symbols),
            n_mels=a.n_mels,
            hidden_dim=m.hidden_dim,
            n_heads=m.n_heads,
            n_enc_layers=m.n_enc_layers,
            n_dec_layers=m.n_dec_layers,
            ffn_dim=m.ffn_dim,
            conv_kernel=m.conv_kernel,
            dropout=m.dropout,
            n_emotions=self.config.n_emotions,
            style_dim=style_dim,
            var_filter_size=v.filter_size,
            var_kernel=v.kernel_size,
            var_dropout=v.dropout,
            n_bins=v.n_bins,
        )

    def controls_for(
        self, prompt: str | None, controls: SynthesisControls | None
    ) -> SynthesisControls:
        """显式 ``controls`` 优先；否则从提示解析；都没有则用中性默认。"""

        if controls is not None:
            return controls
        if prompt:
            return parse_prompt(prompt)
        return SynthesisControls()

    def text_to_mel(
        self,
        text: str,
        prompt: str | None = None,
        controls: SynthesisControls | None = None,
        use_cfg: bool = True,
    ) -> torch.Tensor:
        """合成对数梅尔谱，形状 ``(1, T, n_mels)``。"""

        ctrl = self.controls_for(prompt, controls)
        ids = self.frontend.encode(text)
        phoneme_ids = torch.tensor([ids], dtype=torch.long, device=self.device)

        emotion_id = torch.tensor(
            [emotion_index(ctrl.emotion) if ctrl.emotion else 0],
            dtype=torch.long,
            device=self.device,
        )
        intensity = torch.tensor([ctrl.intensity], dtype=torch.float32, device=self.device)
        vad_point = vad_for(ctrl.emotion, ctrl.intensity)
        vad = torch.tensor([list(vad_point.as_tuple())], dtype=torch.float32, device=self.device)

        style_embed = self.prompt_encoder([prompt or ""])
        cfg_scale = self.config.cfg_scale if use_cfg else 1.0

        mel, _lengths, _preds = self.model.infer(
            phoneme_ids,
            emotion_id,
            intensity,
            vad,
            style_embed=style_embed,
            d_control=ctrl.duration_control,
            p_control=ctrl.pitch,
            e_control=ctrl.energy,
            cfg_scale=cfg_scale,
        )
        return mel

    def synthesize(
        self,
        text: str,
        prompt: str | None = None,
        controls: SynthesisControls | None = None,
        use_cfg: bool = True,
    ) -> np.ndarray:
        """文本（可带提示）-> 波形，返回 ``[-1, 1]`` 的一维 numpy 数组。"""

        mel = self.text_to_mel(text, prompt=prompt, controls=controls, use_cfg=use_cfg)
        wav = self.vocoder(mel.transpose(1, 2))
        audio = wav.squeeze(0).detach().cpu().numpy()
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
        return audio.astype(np.float32)

    @property
    def sample_rate(self) -> int:
        return self.config.audio.sample_rate
