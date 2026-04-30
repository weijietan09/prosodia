"""命令行入口。

子命令：
- ``synth``    合成一段语音并存成 wav；
- ``stream``   流式合成，边合成边写出（后续接入）；
- ``prompt``   解析提示、打印推断出的控制量（后续接入）；
- ``emotions`` 列出内置情感及其 VAD 锚点（后续接入）。

重的依赖（torch / 声学模型）都在各子命令内部惰性导入，保证 ``--help`` 与轻量
子命令快速响应。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from prosodia.control.controls import SynthesisControls
from prosodia.version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prosodia",
        description="提示可控的情感 / 韵律语音合成框架",
    )
    parser.add_argument("--version", action="version", version=f"prosodia {__version__}")
    sub = parser.add_subparsers(dest="command")

    _add_synth_parser(sub)
    _add_stream_parser(sub)
    _add_prompt_parser(sub)
    _add_emotions_parser(sub)
    return parser


def _add_synth_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("synth", help="合成语音并保存为 wav")
    p.add_argument("text", help="要合成的文本")
    p.add_argument("-o", "--out", default="out.wav", help="输出 wav 路径")
    p.add_argument("--prompt", default=None, help="风格 / 情感提示")
    p.add_argument("--emotion", default=None, help="情感类别，覆盖提示解析结果")
    p.add_argument("--speed", type=float, default=None, help="语速倍率")
    p.add_argument("--pitch", type=float, default=None, help="基频倍率")
    p.add_argument("--energy", type=float, default=None, help="能量倍率")
    p.add_argument("--intensity", type=float, default=None, help="情感强度")
    p.add_argument("--no-cfg", action="store_true", help="关闭分类器无关引导")
    p.add_argument("--device", default="cpu", help="推理设备，如 cpu / cuda")
    p.add_argument("--seed", type=int, default=None, help="随机种子（可复现）")
    p.set_defaults(handler=_cmd_synth)


def _add_stream_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("stream", help="流式合成，逐块产出并拼接保存")
    p.add_argument("text", help="要合成的文本")
    p.add_argument("-o", "--out", default="stream.wav", help="输出 wav 路径")
    p.add_argument("--prompt", default=None, help="风格 / 情感提示")
    p.add_argument("--no-cfg", action="store_true", help="关闭分类器无关引导")
    p.add_argument("--device", default="cpu", help="推理设备，如 cpu / cuda")
    p.add_argument("--seed", type=int, default=None, help="随机种子（可复现）")
    p.set_defaults(handler=_cmd_stream)


def _add_prompt_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("prompt", help="解析提示并打印控制量")
    p.add_argument("prompt", help="风格 / 情感提示")
    p.set_defaults(handler=_cmd_prompt)


def _add_emotions_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("emotions", help="列出内置情感及 VAD 锚点")
    p.set_defaults(handler=_cmd_emotions)


def _controls_from_args(args: argparse.Namespace) -> SynthesisControls:
    from prosodia.prompt.parser import parse_prompt

    base = parse_prompt(args.prompt) if args.prompt else SynthesisControls()
    changes = {}
    if args.emotion is not None:
        changes["emotion"] = args.emotion
    if args.speed is not None:
        changes["speed"] = args.speed
    if args.pitch is not None:
        changes["pitch"] = args.pitch
    if args.energy is not None:
        changes["energy"] = args.energy
    if args.intensity is not None:
        changes["intensity"] = args.intensity
    return base.merged(**changes) if changes else base


def _cmd_synth(args: argparse.Namespace) -> int:
    from prosodia.audio.io import save_wav
    from prosodia.synth import Synthesizer
    from prosodia.utils.seed import seed_everything

    if args.seed is not None:
        seed_everything(args.seed)
    controls = _controls_from_args(args)
    synth = Synthesizer(device=args.device)
    wav = synth.synthesize(args.text, controls=controls, use_cfg=not args.no_cfg)
    save_wav(args.out, wav, synth.sample_rate)
    duration = wav.shape[0] / synth.sample_rate
    print(f"已写出 {args.out}（{duration:.2f}s，{controls.describe()}）")
    return 0


def _cmd_stream(args: argparse.Namespace) -> int:
    import numpy as np

    from prosodia.audio.io import save_wav
    from prosodia.stream import StreamingSynthesizer
    from prosodia.synth import Synthesizer
    from prosodia.utils.seed import seed_everything

    if args.seed is not None:
        seed_everything(args.seed)
    controls = _controls_from_args(args)
    streamer = StreamingSynthesizer(synthesizer=Synthesizer(device=args.device))
    chunks: list[np.ndarray] = []
    for i, chunk in enumerate(
        streamer.stream(args.text, controls=controls, use_cfg=not args.no_cfg)
    ):
        chunks.append(chunk)
        print(f"块 {i}: {chunk.shape[0]} 样本")
    if not chunks:
        print("未产出任何音频块")
        return 1
    wav = np.concatenate(chunks)
    save_wav(args.out, wav, streamer.synth.sample_rate)
    duration = wav.shape[0] / streamer.synth.sample_rate
    print(f"已写出 {args.out}（{len(chunks)} 块，共 {duration:.2f}s）")
    return 0


def _cmd_prompt(args: argparse.Namespace) -> int:
    from prosodia.control.emotion import vad_for
    from prosodia.prompt.parser import parse_prompt

    controls = parse_prompt(args.prompt)
    vad = vad_for(controls.emotion, controls.intensity)
    print(f"提示：{args.prompt}")
    print(f"控制量：{controls.describe()}")
    print(f"VAD：valence={vad.valence:.2f} arousal={vad.arousal:.2f} dominance={vad.dominance:.2f}")
    return 0


def _cmd_emotions(args: argparse.Namespace) -> int:
    from prosodia.control.emotion import anchor, emotion_names

    print(f"{'情感':<10} {'valence':>8} {'arousal':>8} {'dominance':>10}")
    for name in emotion_names():
        v = anchor(name)
        print(f"{name:<10} {v.valence:>8.2f} {v.arousal:>8.2f} {v.dominance:>10.2f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        # 未指定子命令：打印用法到 stderr，并以约定的用法错误码 2 退出。
        parser.print_help(sys.stderr)
        return 2
    result: int = handler(args)
    return result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
