"""命令行入口（骨架）。

子命令会在后续逐步接入；此处先搭好参数解析与统一的返回码约定。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from prosodia.version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prosodia",
        description="提示可控的情感 / 韵律语音合成框架",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"prosodia {__version__}",
    )
    parser.set_defaults(handler=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    result: int = handler(args)
    return result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
