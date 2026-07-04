"""提示解析器（第一版）：识别情感与情感强度。

采用可解释的“标签式”解析——扫描控制词典，命中即置位。相比端到端的黑盒，
这样的规则解析零训练即可用、结果可预期，也便于给出“为什么这么读”的解释。
后续再叠加韵律标量与可学习的提示编码器。
"""

from __future__ import annotations

from dataclasses import dataclass

from prosodia.control.controls import SynthesisControls
from prosodia.prompt import lexicon
from prosodia.prompt.tokenizer import TokenizedPrompt, tokenize


@dataclass
class PromptParser:
    """把提示串解析为 :class:`SynthesisControls`。"""

    default_intensity: float = 1.0

    def parse(self, prompt: str) -> SynthesisControls:
        tp = tokenize(prompt)
        emotion = self._match_emotion(tp)
        intensity = self._match_intensity(tp)
        speed = self._match_scalar(tp, lexicon.SPEED_KEYWORDS)
        pitch = self._match_scalar(tp, lexicon.PITCH_KEYWORDS)
        energy = self._match_scalar(tp, lexicon.ENERGY_KEYWORDS)
        return SynthesisControls(
            emotion=emotion,
            intensity=intensity,
            speed=speed,
            pitch=pitch,
            energy=energy,
        )

    def _match_emotion(self, tp: TokenizedPrompt) -> str | None:
        # 命中多个情感词时，选在提示中出现位置最靠前的，行为更可预期。
        best: str | None = None
        best_pos: int | None = None
        for keyword, name in lexicon.EMOTION_KEYWORDS.items():
            if tp.contains(keyword):
                pos = tp.text.find(keyword)
                if best_pos is None or pos < best_pos:
                    best_pos, best = pos, name
        return best

    def _match_intensity(self, tp: TokenizedPrompt) -> float:
        intensity = self.default_intensity
        for keyword, mult in lexicon.INTENSITY_KEYWORDS.items():
            if tp.contains(keyword):
                intensity *= mult
                break
        return intensity

    @staticmethod
    def _match_scalar(tp: TokenizedPrompt, table: dict[str, float]) -> float:
        """累乘所有命中的韵律触发词；未命中则保持中性 1.0。"""

        value = 1.0
        for keyword, factor in table.items():
            if tp.contains(keyword):
                value *= factor
        return value


def parse_prompt(prompt: str) -> SynthesisControls:
    """便捷函数：用默认解析器解析提示。"""

    return PromptParser().parse(prompt)
