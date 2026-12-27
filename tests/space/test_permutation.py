"""Tests for PermutationSpace."""

from __future__ import annotations

import numpy as np
import pytest

from swarm_seek.errors import BoundsError, ParameterError
from swarm_seek.space import PermutationSpace, Space


def test_sample_are_permutations() -> None:
    space = PermutationSpace(5)
    rng = np.random.default_rng(0)
    samples = space.sample(20, rng)
    assert samples.shape == (20, 5)
    for row in samples:
        space.validate(row)


def test_all_permutations_are_equally_likely() -> None:
    samples = PermutationSpace(3).sample(6_000, np.random.default_rng(0))
    _, counts = np.unique(samples, axis=0, return_counts=True)
    assert counts.size == 6
    np.testing.assert_allclose(counts, 1_000, atol=150)  # five standard deviations


def test_repair_restores_permutation() -> None:
    space = PermutationSpace(4)
    noisy = np.array([[0.1, 3.9, 1.2, 2.0], [10.0, -1.0, 0.0, 5.0]], dtype=np.float64)
    repaired = space.repair(noisy)
    np.testing.assert_array_equal(repaired, [[0, 3, 1, 2], [3, 0, 1, 2]])


def test_repair_keeps_permutations_and_breaks_ties_in_order() -> None:
    space = PermutationSpace(40)
    assert isinstance(space, Space)
    tours = space.sample(5, np.random.default_rng(0))
    np.testing.assert_array_equal(space.repair(tours), tours)
    np.testing.assert_array_equal(space.repair(np.zeros(40)), np.arange(40))
    with pytest.raises(BoundsError, match="NaN"):
        space.repair(np.append(np.nan, np.arange(39.0)))


def test_validate_rejects_duplicates() -> None:
    space = PermutationSpace(3)
    with pytest.raises(BoundsError, match="permutation"):
        space.validate(np.array([0.0, 0.0, 1.0], dtype=np.float64))
    with pytest.raises(BoundsError, match="permutation"):
        space.validate(np.array([0.2, 1.0, 2.0]))
    with pytest.raises(BoundsError, match=r"row 1 is not a permutation of 0..2"):
        space.validate(np.array([[0.0, 2.0, 1.0], [0.0, 1.0, np.nan]]))


def test_shortest_length() -> None:
    assert PermutationSpace(2).n_dim == 2


@pytest.mark.parametrize("n", [1, 0, -3, 2.5, "4", None, True])
def test_invalid_length(n: object) -> None:
    with pytest.raises(ParameterError, match="length n"):
        PermutationSpace(n)


def test_sample_rejects_bad_n_and_rng() -> None:
    space = PermutationSpace(3)
    with pytest.raises(BoundsError):
        space.sample(0, np.random.default_rng(0))
    with pytest.raises(TypeError):
        space.sample(1, np.random.RandomState(0))


def test_repair_validate_shape_errors() -> None:
    space = PermutationSpace(3)
    with pytest.raises(BoundsError):
        space.repair(np.array([0.0, 1.0], dtype=np.float64))
    for shape in ((), (0,), (0, 3), (2, 2), (2, 3, 3)):
        with pytest.raises(BoundsError, match=r"expected shape \(3,\)"):
            space.validate(np.zeros(shape))
