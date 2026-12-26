"""Tests for the variant registry."""

from __future__ import annotations

from enum import Enum

import pytest

from swarm_seek.errors import ParameterError, SwarmSeekError, UnknownVariantError
from swarm_seek.variants import (
    VARIANT_NAMES,
    GbestABC,
    OriginalABC,
    VariantStrategy,
    get_variant,
    list_variants,
    register_variant,
)


def test_shipped_variants_are_registered() -> None:
    assert set(list_variants()) == set(VARIANT_NAMES)
    for name in VARIANT_NAMES:
        strategy = get_variant(name)
        assert isinstance(strategy, VariantStrategy)
        assert strategy.name == name
        assert "doi:" in strategy.citation


def test_unknown_variant_lists_the_choices() -> None:
    with pytest.raises(UnknownVariantError, match="Unknown variant 'pso'.*gabc") as e:
        get_variant("pso")
    assert not str(e.value).startswith('"')


def test_variant_names_can_come_from_an_enum() -> None:
    class Name(str, Enum):
        GABC = "gabc"

    assert isinstance(get_variant(Name.GABC), GbestABC)
    for name in (None, ["gabc"]):
        with pytest.raises(UnknownVariantError, match="Unknown variant"):
            get_variant(name)


def test_registering_a_custom_variant() -> None:
    class Custom(OriginalABC):
        name = "custom"

    register_variant("custom", Custom)
    assert isinstance(get_variant("custom"), Custom)
    with pytest.raises(SwarmSeekError, match="already registered"):
        register_variant("custom", OriginalABC)
    with pytest.raises(ParameterError, match="factory must be callable"):
        register_variant("instance", Custom())
    with pytest.raises(ParameterError, match="name must be a string"):
        register_variant(None, Custom)
    register_variant("custom", OriginalABC, replace=True)
    assert type(get_variant("custom")) is OriginalABC
