"""Tests for :class:`swarm_seek.space.ContinuousSpace`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from swarm_seek.errors import BoundsError
from swarm_seek.space import ContinuousSpace, Space


def test_continuous_space_from_sequence_of_pairs() -> None:
    space = ContinuousSpace([(-1.0, 1.0), (0.0, 5.0)])
    assert space.n_dim == 2
    assert isinstance(space, Space)
    np.testing.assert_allclose(space.lower, [-1.0, 0.0])
    np.testing.assert_allclose(space.upper, [1.0, 5.0])


def test_continuous_space_from_ndarray() -> None:
    bounds = np.array([[-2.0, 2.0], [-3.0, 3.0], [0.0, 1.0]])
    space = ContinuousSpace(bounds)
    assert space.n_dim == 3


@pytest.mark.parametrize(
    "bounds",
    [
        [],
        [(-1.0,)],
        [(-1.0, -1.0)],
        [(-1.0, 1.0), (np.nan, 1.0)],
        [(-1.0, 1.0), (2.0, 1.0)],
        [(0.0, 1.1e150)],
        [(-1.1e150, 0.0)],
        [(0.0, 1.0), (0.0,)],
        [("low", "high")],
        [("0", "1")],
        [(0, 10**400)],
        np.zeros(3),
        np.zeros((2, 3)),
        np.zeros((0, 2)),
        np.arange(8.0).reshape(2, 2, 2),
    ],
)
def test_invalid_bounds_raise(bounds: object) -> None:
    with pytest.raises(BoundsError):
        ContinuousSpace(bounds)


def test_message_names_the_invalid_dimensions() -> None:
    with pytest.raises(BoundsError, match=r"invalid dimensions: \[1, 2\]"):
        ContinuousSpace([(0.0, 1.0), (2.0, 1.0), (3.0, 3.0)])


def test_bounds_are_copied() -> None:
    bounds = np.array([[-1.0, 1.0]])
    space = ContinuousSpace(bounds)
    bounds[0] = 5.0, -5.0
    space.lower[0] = space.upper[0] = 9.0
    np.testing.assert_array_equal(space.lower, [-1.0])
    np.testing.assert_array_equal(space.upper, [1.0])


def test_nan_coordinates_are_rejected() -> None:
    space = ContinuousSpace([(0.0, 1.0)] * 2)
    with pytest.raises(BoundsError, match="outside"):
        space.validate(np.array([np.nan, 0.5]))
    with pytest.raises(BoundsError, match="NaN"):
        space.repair(np.array([np.nan, 0.5]))
    np.testing.assert_array_equal(space.repair(np.array([np.inf, -np.inf])), [1, 0])


@pytest.mark.parametrize("points", [[0.5, 0.5j], ["0.5", "0.5"], [[0.5, 0.5], [0.5]]])
def test_points_that_are_not_real_numbers_are_rejected(points: Any) -> None:
    space = ContinuousSpace([(0.0, 1.0)] * 2)
    for method in (space.validate, space.repair):
        with pytest.raises(BoundsError, match="points must be real numbers: "):
            method(points)


def test_sample_shape_bounds_and_seed_determinism() -> None:
    space = ContinuousSpace([(-1.0, 1.0), (0.0, 2.0)])
    rng_a = np.random.default_rng(0)
    rng_b = np.random.default_rng(0)
    a = space.sample(5, rng_a)
    b = space.sample(5, rng_b)
    assert a.shape == (5, 2)
    np.testing.assert_allclose(a, b)
    assert np.all(a >= space.lower)
    assert np.all(a <= space.upper)


def test_every_dimension_has_a_range_of_its_own() -> None:
    space = ContinuousSpace([(0.0, 1.0), (10.0, 20.0), (-3.0, -2.0)])
    points = space.sample(4_000, np.random.default_rng(0))
    quantiles = np.quantile(
        (points - space.lower) / (space.upper - space.lower), [0.25, 0.5, 0.75], axis=0
    )
    np.testing.assert_allclose(quantiles.T, [[0.25, 0.5, 0.75]] * 3, atol=0.04)
    np.testing.assert_allclose(np.corrcoef(points.T), np.eye(3), atol=0.08)
    space.validate(points)

    repaired = space.repair(np.array([[5.0, 5.0, 5.0], [-5.0, 25.0, -5.0]]))
    np.testing.assert_array_equal(repaired, [[1.0, 10.0, -2.0], [0.0, 20.0, -3.0]])
    for point in ([5.0, 15.0, -2.5], [0.5, 5.0, -2.5], [0.5, 15.0, 0.5]):
        with pytest.raises(BoundsError, match="outside"):
            space.validate(np.array(point))


def test_sample_rejects_non_positive_n_and_bad_rng() -> None:
    space = ContinuousSpace([(-1.0, 1.0)])
    rng = np.random.default_rng(1)
    with pytest.raises(BoundsError, match="n must be"):
        space.sample(0, rng)
    with pytest.raises(TypeError, match="Generator"):
        space.sample(1, np.random.RandomState(0))


def test_repair_clips_out_of_box() -> None:
    space = ContinuousSpace([(0.0, 1.0), (0.0, 1.0)])
    raw = np.array([[-1.0, 0.5], [0.2, 3.0], [0.1, 0.9]])
    repaired = space.repair(raw)
    np.testing.assert_allclose(repaired, [[0.0, 0.5], [0.2, 1.0], [0.1, 0.9]])
    assert raw[0, 0] == -1.0  # the argument is not changed
    vector = space.repair(np.array([-2.0, 4.0]))
    np.testing.assert_allclose(vector, [0.0, 1.0])


def test_validate_accepts_in_box_and_rejects_oob() -> None:
    space = ContinuousSpace([(0.0, 1.0), (0.0, 1.0)])
    space.validate(np.array([0.0, 1.0]))
    space.validate(np.array([[0.25, 0.75], [1.0, 0.0]]))
    with pytest.raises(BoundsError, match="outside"):
        space.validate(np.array([-0.01, 0.5]))
    with pytest.raises(BoundsError, match="shape"):
        space.validate(np.array([0.0, 0.0, 0.0]))


def test_empty_bounds_matrix_and_empty_point_batch_raise() -> None:
    with pytest.raises(BoundsError, match="at least one dimension"):
        ContinuousSpace(np.empty((0, 2)))
    space = ContinuousSpace([(0.0, 1.0)])
    with pytest.raises(BoundsError, match=r"expected shape \(1,\) or \(n >= 1, 1\)"):
        space.validate(np.empty((0, 1)))
    with pytest.raises(BoundsError, match="expected shape"):
        space.repair(np.zeros((2, 2, 2)))
