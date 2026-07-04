"""轻量日志封装。

统一使用 ``prosodia`` 作为父 logger，库不主动配置 handler，交给使用方决定
输出方式（遵循库开发的惯例，避免污染根 logger）。
"""

import logging

_ROOT = "prosodia"


def get_logger(name: str | None = None) -> logging.Logger:
    """返回挂在 ``prosodia`` 命名空间下的 logger。"""

    logger_name = _ROOT if not name else f"{_ROOT}.{name}"
    logger = logging.getLogger(logger_name)
    logger.addHandler(logging.NullHandler())
    return logger
