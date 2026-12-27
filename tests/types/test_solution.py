"""Tests for :class:`swarm_seek.types.Solution`."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from swarm_seek.errors import SolutionValidationError
from swarm_seek.types import Solution


def test_solution_accepts_1d_finite_vector() -> None:
    sol = Solution(x=np.array([1.0, 2.0], dtype=np.float64), fitness=3.5)
    assert sol.x.shape == (2,)
    assert sol.x.dtype == np.float64
    assert sol.fitness == 3.5


def test_solution_coerces_list_input() -> None:
    sol = Solution(x=[0.0, -1.5], fitness=0)
    assert isinstance(sol.x, np.ndarray)
    assert sol.x.tolist() == [0.0, -1.5]
    assert type(sol.fitness) is float


def test_solution_accepts_other_number_types() -> None:
    sol = Solution(x=[Fraction(1, 2), Decimal("0.25"), 3], fitness=Decimal("1.5"))
    assert sol.x.tolist() == [0.5, 0.25, 3.0]
    assert sol.fitness == 1.5


def test_solution_is_immutable() -> None:
    x = np.zeros(2)
    sol = Solution(x=x, fitness=0.0)
    with pytest.raises(AttributeError):
        sol.fitness = 1.0
    with pytest.raises(ValueError, match="read-only"):
        sol.x[0] = 1.0
    x[0] = 7.0
    assert sol.x.tolist() == [0.0, 0.0]


@pytest.mark.parametrize(
    "duplicate", [copy.copy, copy.deepcopy, lambda s: pickle.loads(pickle.dumps(s))]
)
def test_copies_are_immutable_too(duplicate: Callable[[Solution], Solution]) -> None:
    sol = Solution(x=[1.0, 2.0], fitness=3.0)
    other = duplicate(sol)
    assert other == sol
    assert not other.x.flags.writeable


def test_solution_equality_and_hash() -> None:
    a = Solution(x=[0.0, 1.0], fitness=2.0)
    same = Solution(x=[-0.0, 1.0], fitness=2.0)
    assert a == same
    assert hash(a) == hash(same)
    assert a != Solution(x=[0.0, 1.0], fitness=3.0)
    assert a != Solution(x=[0.5, 1.0], fitness=2.0)
    assert a != "solution"


@pytest.mark.parametrize(
    ("x", "fitness"),
    [
        (np.zeros((2, 2)), 0.0),
        (np.array([]), 0.0),
        (np.array([1.0, np.nan]), 0.0),
        (np.array([1.0, np.inf]), 0.0),
        (np.zeros(2), np.nan),
        (np.zeros(2), np.inf),
        (["bad"], 0.0),
        ([[1.0, 2.0], [3.0]], 0.0),
        ([10**400], 0.0),
        (np.array([1j]), 0.0),
        (np.array([np.complex128(1j)], dtype=object), 0.0),
        (np.array([np.datetime64("2026-01-01")], dtype=object), 0.0),
        (np.array([1], dtype="timedelta64[s]"), 0.0),
        (np.array(["2.5"], dtype=object), 0.0),
        (np.array([b"2.5"], dtype=object), 0.0),
        (np.zeros(2), "2.5"),
        ([1.0, None], 0.0),
        (np.zeros(2), None),
        (np.zeros(2), [1.0, 2.0]),
        (np.zeros(2), 10**400),
    ],
)
def test_solution_rejects_invalid_inputs(x: object, fitness: object) -> None:
    with pytest.raises(SolutionValidationError):
        Solution(x=x, fitness=fitness)
