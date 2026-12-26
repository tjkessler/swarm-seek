"""Artificial Bee Colony variant strategies and their registry."""

from swarm_seek.variants.base import BaseStrategy, Parameter
from swarm_seek.variants.cabc import CombinatorialABC
from swarm_seek.variants.gabc import GbestABC
from swarm_seek.variants.mabc import ModifiedABC
from swarm_seek.variants.original import OriginalABC
from swarm_seek.variants.protocol import VariantStrategy
from swarm_seek.variants.qabc import QuickABC
from swarm_seek.variants.registry import (
    VARIANT_NAMES,
    get_variant,
    list_variants,
    register_variant,
)

__all__ = [
    "VARIANT_NAMES",
    "BaseStrategy",
    "CombinatorialABC",
    "GbestABC",
    "ModifiedABC",
    "OriginalABC",
    "Parameter",
    "QuickABC",
    "VariantStrategy",
    "get_variant",
    "list_variants",
    "register_variant",
]
