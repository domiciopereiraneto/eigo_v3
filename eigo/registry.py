"""Tiny name -> class registries so configs can refer to components by string."""

from __future__ import annotations

from typing import Callable, Dict, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self._items: Dict[str, T] = {}

    def register(self, *names: str) -> Callable[[T], T]:
        def deco(obj: T) -> T:
            for name in names:
                key = name.lower()
                if key in self._items:
                    raise KeyError(f"{self.kind} '{key}' registered twice")
                self._items[key] = obj
            return obj

        return deco

    def get(self, name: str) -> T:
        key = name.lower()
        if key not in self._items:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {', '.join(self.names())}")
        return self._items[key]

    def names(self):
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._items


BACKENDS: Registry = Registry("backend")
OPTIMIZERS: Registry = Registry("optimizer")
OBJECTIVES: Registry = Registry("objective")
