"""prosodia 的异常层级。

所有对外抛出的异常都继承自 :class:`ProsodiaError`，方便调用方用一个
``except`` 捕获框架内部的错误，而不误伤标准库异常。
"""

from __future__ import annotations


class ProsodiaError(Exception):
    """框架内所有异常的基类。"""


class ConfigError(ProsodiaError):
    """配置缺失、类型错误或取值非法时抛出。"""


class TextFrontendError(ProsodiaError):
    """文本规整或字音转换（g2p）阶段的错误。"""


class PromptError(ProsodiaError):
    """风格 / 情感提示无法解析时抛出。"""


class ModelError(ProsodiaError):
    """模型结构或前向计算相关的错误。"""


class StreamingError(ProsodiaError):
    """流式推理过程中的状态或分块错误。"""
