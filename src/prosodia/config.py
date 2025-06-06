"""配置对象与 YAML 加载。

设计取舍：模型模块本身只接收普通的 ``int`` / ``float`` 参数，不直接依赖
这里的配置对象；由 :class:`~prosodia.synth.Synthesizer` 负责把配置映射成
构造参数。这样模型更易于单测，配置层也可以独立演进。

注意：本模块刻意 **不** 使用 ``from __future__ import annotations``，因为下面
依赖 ``dataclasses.fields(...).type`` 拿到真实的类型对象来递归构造嵌套配置。
"""

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from prosodia.exceptions import ConfigError


@dataclass
class AudioConfig:
    """声学特征（梅尔谱）相关参数。"""

    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 8000.0


@dataclass
class ModelConfig:
    """Transformer 声学模型的结构参数。"""

    hidden_dim: int = 192
    n_heads: int = 2
    n_enc_layers: int = 4
    n_dec_layers: int = 4
    ffn_dim: int = 768
    conv_kernel: int = 9
    dropout: float = 0.1


@dataclass
class VarianceConfig:
    """时长 / 基频 / 能量预测器参数。"""

    filter_size: int = 192
    kernel_size: int = 3
    dropout: float = 0.5
    n_bins: int = 256
    pitch_min: float = 0.0
    pitch_max: float = 11.0
    energy_min: float = 0.0
    energy_max: float = 4.0


@dataclass
class PromptModelConfig:
    """可学习提示编码器参数。"""

    embed_dim: int = 192
    n_layers: int = 2
    n_heads: int = 2
    max_tokens: int = 64


@dataclass
class StreamingConfig:
    """流式推理的分块参数（单位：梅尔帧）。"""

    chunk_frames: int = 32
    lookahead_frames: int = 4
    overlap_frames: int = 8


@dataclass
class ProsodiaConfig:
    """顶层配置，聚合各子模块配置。"""

    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    variance: VarianceConfig = field(default_factory=VarianceConfig)
    prompt: PromptModelConfig = field(default_factory=PromptModelConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    n_emotions: int = 8
    cfg_scale: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归地把 ``override`` 合并进 ``base``（返回新字典）。"""

    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _from_dict(cls: Any, data: dict[str, Any]) -> Any:
    """按数据类字段递归构造实例，遇到未知键即报错。"""

    kwargs: dict[str, Any] = {}
    known = {f.name: f.type for f in fields(cls)}
    for name, value in data.items():
        if name not in known:
            raise ConfigError(f"未知的配置项：{name}")
        ftype = known[name]
        if is_dataclass(ftype) and isinstance(value, dict):
            kwargs[name] = _from_dict(ftype, value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None, **overrides: Any) -> ProsodiaConfig:
    """加载配置。

    不传 ``path`` 时返回全默认配置；传入 YAML 路径时在默认值之上做深度合并。
    额外的关键字参数会覆盖顶层字段，便于在代码里做临时调整。
    """

    data: dict[str, Any] = ProsodiaConfig().to_dict()
    if path is not None:
        data = _merge(data, _read_yaml(path))
    if overrides:
        data = _merge(data, overrides)
    return _from_dict(ProsodiaConfig, data)


def _read_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"配置文件不存在：{p}")
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - 可选依赖
        raise ConfigError("读取 YAML 需要安装 pyyaml") from exc
    with p.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"配置文件顶层必须是映射：{p}")
    return loaded
