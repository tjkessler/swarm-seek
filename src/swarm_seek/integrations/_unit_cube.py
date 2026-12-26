"""Colony over the unit cube, shared by the adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from swarm_seek.colony import Colony
from swarm_seek.errors import ParameterError
from swarm_seek.space import ContinuousSpace
from swarm_seek.variants import get_variant


def max_idle_batches(colony: Colony) -> int:
    """Return how many batches in a row may bring nothing new before a search gives up.

    A food source that finds nothing better is abandoned after about ``limit`` batches,
    and only then does a scout look elsewhere. The upper bound is for huge limits.
    """
    return min(max(100, 2 * colony.limit), 2_000)


def unit_cube_colony(
    n_params: int,
    *,
    variant: str,
    variant_params: Mapping[str, Any] | None,
    **options: Any,
) -> Colony:
    """Return a colony over ``[0, 1]`` for each of ``n_params`` parameters.

    ``variant_params`` may only hold parameters of the variant, not other options.
    """
    if not isinstance(variant_params, Mapping | None):
        msg = f"variant_params must be a dict or None; got {variant_params!r}."
        raise ParameterError(msg)
    params = dict(variant_params or {})
    strategy = get_variant(variant)
    strategy.validate_params(params)
    if strategy.space_kind != "continuous":
        msg = f"variant {variant!r} only searches permutations; try 'gabc' instead."
        raise ParameterError(msg)
    space = ContinuousSpace([(0.0, 1.0)] * n_params)
    return Colony(space, strategy=strategy, **options, **params)
