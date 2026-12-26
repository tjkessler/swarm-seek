"""Synthetic traveling-salesman helpers for combinatorial ABC."""

from __future__ import annotations

import numpy as np

from swarm_seek.errors import BoundsError
from swarm_seek.types import FloatArray


def random_cities(
    n: int,
    *,
    seed: int | None = 0,
    low: float = 0.0,
    high: float = 1.0,
) -> FloatArray:
    """Return ``(n, 2)`` random coordinates between ``low`` and ``high``.

    The seed is 0 by default, so repeated calls return the same cities.
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, size=(n, 2))


def tour_length(tours: FloatArray, cities: FloatArray) -> float | FloatArray:
    """Closed-tour Euclidean length for one or more permutations.

    Parameters
    ----------
    tours
        City index codes, shape ``(n_cities,)`` or ``(n, n_cities)``.
    cities
        Coordinates, shape ``(n_cities, 2)``.

    Returns
    -------
    float or ndarray
        A scalar for a single tour, otherwise shape ``(n,)``.

    Raises
    ------
    BoundsError
        If ``cities`` does not have shape ``(n_cities, 2)``, or a tour is not a
        permutation of ``0 … n_cities - 1``.
    """
    codes = np.asarray(tours, dtype=np.float64)
    coordinates = np.asarray(cities, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        msg = f"cities must have shape (n_cities, 2); got {coordinates.shape}."
        raise BoundsError(msg)
    n = len(coordinates)
    if codes.shape[-1:] != (n,) or np.any(np.sort(codes, axis=-1) != np.arange(n)):
        msg = f"every tour must be a permutation of 0..{n - 1}."
        raise BoundsError(msg)
    points = coordinates[codes.astype(np.int64)]
    legs = points - np.roll(points, -1, axis=-2)
    lengths = np.sum(np.hypot(legs[..., 0], legs[..., 1]), axis=-1)
    return float(lengths) if codes.ndim == 1 else lengths
