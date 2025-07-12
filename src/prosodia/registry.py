"""通用注册表。

框架里有若干“名字 -> 对象”的表（情感锚点、风格预设、声码器实现等）。用一个
统一的 :class:`Registry` 管理它们，既能在库内共享，也方便下游插件注册自定义项。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Generic, TypeVar

from prosodia.exceptions import ProsodiaError

T = TypeVar("T")


class Registry(Generic[T]):
    """带命名空间的注册表。

    既支持直接注册 ``reg.register("name", value)``，也支持当装饰器用：

    >>> reg = Registry[type]("vocoder")
    >>> @reg.register("griffinlim")
    ... class GriffinLim: ...
    """

    def __init__(self, namespace: str) -> None:
        self.namespace = namespace
        self._items: dict[str, T] = {}

    def register(
        self, key: str, value: T | None = None
    ) -> T | Callable[[T], T]:
        if value is not None:
            self._insert(key, value)
            return value

        def _decorator(v: T) -> T:
            self._insert(key, v)
            return v

        return _decorator

    def _insert(self, key: str, value: T) -> None:
        if key in self._items:
            raise ProsodiaError(f"{self.namespace} 中已存在同名项：{key}")
        self._items[key] = value

    def get(self, key: str) -> T:
        try:
            return self._items[key]
        except KeyError as exc:
            available = ", ".join(sorted(self._items)) or "<空>"
            raise ProsodiaError(
                f"{self.namespace} 中没有 {key!r}；可选项：{available}"
            ) from exc

    def keys(self) -> list[str]:
        return list(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)
