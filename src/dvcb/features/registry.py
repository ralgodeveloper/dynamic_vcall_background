"""Feature discovery: name -> Effect class.

The core resolves effects BY NAME and never imports a feature module.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Type

from ..core.effect import Effect

_REGISTRY: dict[str, Type[Effect]] = {}


def register(name: str) -> Callable[[Type[Effect]], Type[Effect]]:
    """Class decorator: register an Effect under `name`."""
    def deco(cls: Type[Effect]) -> Type[Effect]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"duplicate effect name: {name!r}")
        _REGISTRY[name] = cls
        return cls
    return deco


def build(name: str, config: Mapping[str, Any] | None = None) -> Effect:
    """Instantiate a registered effect."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown effect {name!r}; available: {available()}")
    return _REGISTRY[name](config=config or {})


def available() -> list[str]:
    return sorted(_REGISTRY)
