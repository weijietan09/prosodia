"""prosodia — 提示可控的情感 / 韵律语音合成框架。"""

from prosodia.config import ProsodiaConfig, load_config
from prosodia.control.controls import SynthesisControls
from prosodia.control.emotion import emotion_names
from prosodia.prompt.parser import PromptParser, parse_prompt
from prosodia.stream.synthesizer import StreamingSynthesizer
from prosodia.synth import Synthesizer
from prosodia.text.frontend import TextFrontend
from prosodia.version import __version__

__all__ = [
    "ProsodiaConfig",
    "PromptParser",
    "StreamingSynthesizer",
    "Synthesizer",
    "SynthesisControls",
    "TextFrontend",
    "__version__",
    "emotion_names",
    "load_config",
    "parse_prompt",
]
