"""Variant strategy registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import get_args

from swarm_seek.errors import ParameterError, SwarmSeekError, UnknownVariantError
from swarm_seek.types import VariantName
from swarm_seek.variants.protocol import VariantStrategy

VARIANT_NAMES: tuple[VariantName, ...] = get_args(VariantName)

_REGISTRY: dict[str, Callable[[], VariantStrategy]] = {}


def register_variant(
    name: VariantName | str,
    factory: Callable[[], VariantStrategy],
    *,
    replace: bool = False,
) -> None:
    """Register a strategy factory under ``name``.

    Parameters
    ----------
    name
        New name, to be passed as ``variant=``. The names in
        :data:`VARIANT_NAMES` are taken unless ``replace`` is true.
    factory
        Zero-argument callable returning a :class:`VariantStrategy`.
    replace
        If ``True``, allow overwriting an existing registration.

    Raises
    ------
    SwarmSeekError
        If ``name`` is already registered and ``replace`` is ``False``.
    ParameterError
        If ``name`` is not a string or ``factory`` is not callable.
    """
    if not isinstance(name, str):
        msg = f"name must be a string; got {name!r}."
        raise ParameterError(msg)
    if not callable(factory):
        msg = f"factory must be callable, such as a strategy class; got {factory!r}."
        raise ParameterError(msg)
    if name in _REGISTRY and not replace:
        msg = f"Variant {name!r} is already registered."
        raise SwarmSeekError(msg)
    _REGISTRY[name] = factory


def get_variant(name: VariantName | str) -> VariantStrategy:
    """Construct a registered variant strategy.

    Raises
    ------
    UnknownVariantError
        If ``name`` has not been registered.
    """
    if not isinstance(name, str) or name not in _REGISTRY:
        available = ", ".join(repr(key) for key in sorted(_REGISTRY))
        msg = f"Unknown variant {name!r}; available: {available}."
        raise UnknownVariantError(msg)
    return _REGISTRY[name]()


def list_variants() -> tuple[str, ...]:
    """Return sorted registered variant names."""
    return tuple(sorted(_REGISTRY))
