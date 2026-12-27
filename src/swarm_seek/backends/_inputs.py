"""Checks of the kernel inputs, shared by all backends."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from swarm_seek._validation import to_indices
from swarm_seek.errors import BoundsError
from swarm_seek.types import FloatArray, IntArray


def _as_indices(name: str, values: NDArray[np.integer[Any]], n_pop: int) -> IntArray:
    try:
        indices = to_indices(values)
    except ValueError as exc:
        raise BoundsError(f"{name}: {exc}") from exc
    if indices.ndim != 1:
        msg = f"{name} must be 1-D; got shape {indices.shape}."
        raise BoundsError(msg)
    if indices.size and (indices.min() < 0 or indices.max() >= n_pop):
        msg = f"{name} must lie in [0, {n_pop - 1}]."
        raise BoundsError(msg)
    return indices


def validate_generate_inputs(
    population: FloatArray,
    source_indices: NDArray[np.integer[Any]],
    partner_indices: NDArray[np.integer[Any]],
    phi: FloatArray,
) -> tuple[FloatArray, IntArray, IntArray, FloatArray]:
    """Validate and normalize arrays for ``generate_candidates``."""
    pop = np.asarray(population, dtype=np.float64)
    if pop.ndim != 2 or pop.shape[0] == 0:
        msg = f"population must be 2-D (n, d) with n >= 1; got shape {pop.shape}."
        raise BoundsError(msg)
    n_pop, n_dim = pop.shape
    sources = _as_indices("source_indices", source_indices, n_pop)
    partners = _as_indices("partner_indices", partner_indices, n_pop)
    if partners.shape != sources.shape:
        msg = (
            f"partner_indices must have shape {sources.shape} to match "
            f"source_indices; got {partners.shape}."
        )
        raise BoundsError(msg)
    weights = np.asarray(phi, dtype=np.float64)
    if weights.shape != (sources.size, n_dim):
        msg = f"phi must have shape ({sources.size}, {n_dim}); got {weights.shape}."
        raise BoundsError(msg)
    return pop, sources, partners, weights
