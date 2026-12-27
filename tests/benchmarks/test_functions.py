"""Tests for classical benchmark objectives."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import numpy as np
import pytest

from swarm_seek.benchmarks import ackley, griewank, rastrigin, rosenbrock, sphere
from swarm_seek.errors import BoundsError


@pytest.mark.parametrize(
    "func",
    [sphere, rastrigin, griewank, ackley],
)
def test_origin_is_global_minimum(func: object) -> None:
    x = np.zeros(5)
    assert func(x) == pytest.approx(0.0, abs=1e-12)


def test_rosenbrock_ones_is_global_minimum() -> None:
    assert rosenbrock(np.ones(4)) == pytest.approx(0.0, abs=1e-12)


def test_rosenbrock_rejects_1d() -> None:
    with pytest.raises(BoundsError, match="d >= 2"):
        rosenbrock(np.array([1.0]))


def test_vectorized_batch_matches_rowwise() -> None:
    rng = np.random.default_rng(0)
    batch = rng.uniform(-2.0, 2.0, size=(7, 3))
    for func in (sphere, rastrigin, griewank, ackley, rosenbrock):
        got = np.asarray(func(batch), dtype=np.float64)
        expected = np.array([float(func(row)) for row in batch])
        np.testing.assert_allclose(got, expected, atol=1e-12)


@pytest.mark.parametrize("func", [sphere, rastrigin, griewank, ackley, rosenbrock])
def test_formulas_away_from_the_optimum(func: Callable[..., float]) -> None:
    """Compare with scalar transcriptions of the published formulas."""
    e, pi, cos, exp, sqrt = math.e, math.pi, math.cos, math.exp, math.sqrt
    formulas: dict[Callable[..., float], Callable[[list[float]], float]] = {
        sphere: lambda x: sum(v**2 for v in x),
        rastrigin: lambda x: sum(v**2 - 10 * cos(2 * pi * v) + 10 for v in x),
        rosenbrock: lambda x: sum(
            100 * (b - a**2) ** 2 + (a - 1) ** 2 for a, b in itertools.pairwise(x)
        ),
        griewank: lambda x: (
            sum(v**2 for v in x) / 4000
            - math.prod(cos(v / sqrt(i)) for i, v in enumerate(x, start=1))
            + 1
        ),
        ackley: lambda x: (
            20
            + e
            - 20 * exp(-0.2 * sqrt(sum(v**2 for v in x) / len(x)))
            - exp(sum(cos(2 * pi * v) for v in x) / len(x))
        ),
    }
    for x in np.random.default_rng(0).uniform(-3.0, 3.0, size=(20, 4)):
        assert func(x) == pytest.approx(formulas[func](x.tolist()), rel=1e-12)


def test_ackley_parameters() -> None:
    x = np.array([0.5, 1.0])
    decay = math.exp(-0.5 * math.sqrt(0.625))
    # Both cosines are 1 for this c, so their term cancels the constant e.
    value = ackley(x, a=7.0, b=0.5, c=4.0 * math.pi)
    assert value == pytest.approx(7.0 * (1.0 - decay))


def test_empty_batches_give_empty_results() -> None:
    for func in (sphere, rastrigin, griewank, ackley, rosenbrock):
        assert func(np.zeros((0, 3))).shape == (0,)


def test_rejects_bad_shapes() -> None:
    with pytest.raises(BoundsError):
        sphere(np.zeros((2, 2, 2)))
    with pytest.raises(BoundsError):
        sphere(np.array([]))
    with pytest.raises(BoundsError):
        sphere(np.zeros((3, 0)))
