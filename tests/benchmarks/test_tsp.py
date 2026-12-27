"""Tests for the traveling-salesman helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from swarm_seek.benchmarks import random_cities, tour_length
from swarm_seek.errors import BoundsError

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def test_tour_length_closes_the_tour() -> None:
    assert tour_length(np.array([0.0, 1.0, 2.0, 3.0]), SQUARE) == pytest.approx(4.0)
    assert isinstance(tour_length(np.arange(4.0), SQUARE), float)
    lengths = tour_length(np.array([[0, 1, 2, 3], [0, 2, 1, 3]]), SQUARE)
    np.testing.assert_allclose(lengths, [4.0, 2.0 + 2.0 * np.sqrt(2.0)])


@pytest.mark.parametrize("shape", [(4, 3), (8,)])
def test_cities_must_be_points_in_the_plane(shape: tuple[int, ...]) -> None:
    with pytest.raises(BoundsError, match=r"shape \(n_cities, 2\)"):
        tour_length(np.arange(4.0), np.zeros(shape))


@pytest.mark.parametrize(
    "tours",
    [
        0.0,
        [0, 1, 2],
        [0, 1, 2, 2],
        [0, 1, 2, 4],
        [-1, 0, 1, 2],
        [0.0, 1.0, 2.0, 3.2],
        [np.nan, 1.0, 2.0, 3.0],
        [[0, 1, 2, 3], [0, 1, 2, 0]],
    ],
)
def test_tours_must_visit_every_city_once(tours: Any) -> None:
    with pytest.raises(BoundsError, match=r"permutation of 0\.\.3"):
        tour_length(tours, SQUARE)


def test_random_cities_in_the_unit_square() -> None:
    cities = random_cities(500)
    np.testing.assert_array_equal(cities, random_cities(500, seed=0))
    assert not np.array_equal(random_cities(5, seed=None), random_cities(5, seed=None))
    np.testing.assert_allclose([cities.min(), cities.max()], [0.0, 1.0], atol=0.02)


def test_random_cities() -> None:
    cities = random_cities(500, seed=3, low=-2.0, high=5.0)
    assert cities.shape == (500, 2)
    np.testing.assert_allclose([cities.min(), cities.max()], [-2.0, 5.0], atol=0.1)
    np.testing.assert_allclose(np.corrcoef(cities.T), np.eye(2), atol=0.2)
    again = random_cities(500, seed=3, low=-2.0, high=5.0)
    np.testing.assert_array_equal(cities, again)
