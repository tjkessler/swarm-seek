"""Tests for the public ABC façade."""

from __future__ import annotations

import inspect
import itertools
from typing import Any

import numpy as np
import pytest

from swarm_seek import ABC, ContinuousSpace, PermutationSpace, Solution
from swarm_seek.benchmarks import sphere, tour_length
from swarm_seek.colony import Colony
from swarm_seek.errors import FitnessError, SwarmSeekError, TellShapeError
from swarm_seek.variants import CombinatorialABC

SPACE = ContinuousSpace([(-5.0, 5.0)] * 3)


@pytest.mark.parametrize("variant", ["original", "gabc", "qabc", "mabc"])
def test_largest_allowed_bounds(variant: str) -> None:
    space = ContinuousSpace([(-1e150, 1e150)] * 3)
    optimizer = ABC(space, variant=variant, max_evals=3_000, seed=0)
    best = optimizer.minimize(lambda x: np.max(np.abs(x), axis=1))
    assert best.fitness < 1e149


@pytest.mark.parametrize("variant", ["original", "gabc", "qabc", "mabc"])
def test_minimize_solves_sphere(variant: str) -> None:
    optimizer = ABC(SPACE, variant=variant, max_evals=4_000, seed=1)
    best = optimizer.minimize(sphere)
    assert isinstance(best, Solution)
    assert best is optimizer.best is optimizer.colony.best
    assert best.fitness < 1e-8
    assert optimizer.converged
    assert optimizer.n_evals == optimizer.colony.n_evals == 4_000
    assert optimizer.n_iters == optimizer.colony.n_iters > 90


def test_constructor_forwards_every_option(monkeypatch: pytest.MonkeyPatch) -> None:
    assert inspect.signature(ABC) == inspect.signature(Colony)
    received: dict[str, Any] = {}

    def colony(space: Any, **options: Any) -> None:
        received.update(options, space=space)

    monkeypatch.setattr("swarm_seek.abc.Colony", colony)
    names = list(inspect.signature(ABC).parameters)[:-1]  # without **variant_params
    options = {name: object() for name in [*names, "C"]}
    ABC(**options)
    assert received == options


def test_ask_tell_equals_minimize() -> None:
    by_hand = ABC(SPACE, max_evals=500, seed=0)
    while not by_hand.converged:
        by_hand.tell(sphere(by_hand.ask()))
    assert by_hand.best == ABC(SPACE, max_evals=500, seed=0).minimize(sphere)


def test_minimize_honors_sense() -> None:
    best = ABC(SPACE, sense="maximize", max_evals=2_000, seed=0).minimize(sphere)
    np.testing.assert_allclose(np.abs(best.x), 5.0)


@pytest.mark.parametrize("convert", [np.ndarray.tolist, np.ma.masked_array])
def test_minimize_accepts_other_sequences(convert: Any) -> None:
    best = ABC(SPACE, max_evals=100, seed=0).minimize(lambda x: convert(sphere(x)))
    assert best == ABC(SPACE, max_evals=100, seed=0).minimize(sphere)


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (["a"] * 20, FitnessError),
        (iter([0.0] * 20), FitnessError),
        (np.ones(20) * 1j, FitnessError),
        (np.full(20, "2026-01-01", dtype="datetime64[D]"), FitnessError),
        (None, FitnessError),
        (np.ma.masked_array(np.zeros(20), mask=[True] + [False] * 19), FitnessError),
        (0.0, TellShapeError),
    ],
)
def test_minimize_rejects_wrong_values(values: Any, error: type[Exception]) -> None:
    with pytest.raises(error, match=r"tell\(\) expected"):
        ABC(SPACE, max_evals=100).minimize(lambda x: values)


def test_minimize_rejects_numpy_strings() -> None:
    dtypes = pytest.importorskip("numpy.dtypes")
    if not hasattr(dtypes, "StringDType"):
        pytest.skip("needs NumPy 2")
    values = np.array(["1.0"] * 20, dtype=dtypes.StringDType())
    with pytest.raises(FitnessError, match="got text"):
        ABC(SPACE, max_evals=100).minimize(lambda x: values)


@pytest.mark.parametrize("in_constructor", [True, False])
@pytest.mark.parametrize(
    ("budget", "n_evals"),
    [
        ({"max_evals": 50}, 50),
        ({"max_iters": 3}, 20 + 3 * 40),
        ({"stall_evals": 30}, 40),  # checked after whole batches
    ],
)
def test_every_budget_stops_the_run(
    budget: dict[str, int], n_evals: int, in_constructor: bool
) -> None:
    first, second = (budget, {}) if in_constructor else ({}, budget)
    optimizer = ABC(SPACE, pop_size=20, **{"max_evals": 1_000, **first})
    optimizer.minimize(lambda x: np.zeros(len(x)), **second)
    assert optimizer.n_evals == n_evals


def test_budget_can_be_given_to_minimize() -> None:
    optimizer = ABC(SPACE, seed=0)
    optimizer.minimize(sphere, max_evals=50)
    assert optimizer.n_evals == 50
    replaced = ABC(SPACE, max_evals=10_000, seed=0)
    replaced.minimize(sphere, max_evals=50)
    assert replaced.best == optimizer.best
    with pytest.raises(SwarmSeekError, match="before the first ask"):
        optimizer.minimize(sphere, max_evals=100)


@pytest.mark.parametrize("cls", [ABC, Colony])
def test_documented_defaults(cls: Any) -> None:
    explicit = {"variant": "original", "sense": "minimize", "backend": "numpy"}
    runs = []
    for options in ({}, {**explicit, "pop_size": 20, "limit": 60}):
        optimizer = cls(SPACE, max_evals=5_000, seed=0, **options)
        points = []
        while not optimizer.converged:
            points.append(optimizer.ask())
            optimizer.tell(np.round(sphere(points[-1])))  # plateaus lead to scouts
        runs.append(np.concatenate(points))
    np.testing.assert_array_equal(*runs)


def test_a_finished_optimizer_cannot_be_reused() -> None:
    optimizer = ABC(SPACE, max_evals=50, seed=0)
    best = optimizer.minimize(sphere)
    with pytest.raises(SwarmSeekError, match="finished; see `best`"):
        optimizer.minimize(lambda x: sphere(x - 3.0))
    assert optimizer.best is best


def test_minimize_raises_if_nothing_is_feasible() -> None:
    optimizer = ABC(SPACE, max_evals=50, seed=0)
    with pytest.raises(SwarmSeekError, match="No solution available"):
        optimizer.minimize(lambda x: np.full(len(x), np.inf))
    assert optimizer.n_evals == 50


def test_representations() -> None:
    space = ContinuousSpace([(0, 1), (-2.5, 2)])
    assert repr(space) == "ContinuousSpace([(0.0, 1.0), (-2.5, 2.0)])"
    assert repr(ContinuousSpace([(0, 1)] * 6)) == "<ContinuousSpace: 6 dimensions>"
    optimizer = ABC(PermutationSpace(9), variant="cabc", max_evals=20)
    optimizer.tell(np.ones(len(optimizer.ask())))
    text = ": variant 'cabc', PermutationSpace(9), 20 evaluations>"
    assert (repr(optimizer), repr(optimizer.colony)) == (
        f"<ABC{text}",
        f"<Colony{text}",
    )


def test_minimize_resumes_after_the_objective_raises() -> None:
    calls = itertools.count()

    def flaky(x: np.ndarray) -> np.ndarray:
        if next(calls) == 3:
            raise RuntimeError("simulator crashed")
        return sphere(x)

    optimizer = ABC(SPACE, seed=0)
    with pytest.raises(RuntimeError, match="simulator crashed"):
        optimizer.minimize(flaky, max_evals=300)
    resumed = optimizer.minimize(flaky, max_evals=300)
    assert resumed == ABC(SPACE, seed=0).minimize(sphere, max_evals=300)


class RandomTours(CombinatorialABC):
    """Ignores the food sources."""

    def propose(self, population: Any, sources: Any, rng: Any, **context: Any) -> Any:
        return context["space"].sample(len(sources), rng)


def test_cabc_finds_the_optimal_tour() -> None:
    """The shortest tour of cities on a circle visits them in order."""
    n = 12
    angles = 2 * np.pi * np.random.default_rng(0).permutation(n) / n
    cities = np.column_stack([np.cos(angles), np.sin(angles)])
    optimum = 2 * n * np.sin(np.pi / n)

    def solve(**options: Any) -> Solution:
        """Return the best tour of three runs."""
        runs = [
            ABC(PermutationSpace(n), max_evals=20_000, seed=seed, **options).minimize(
                lambda tours: tour_length(tours, cities)
            )
            for seed in range(3)
        ]
        return min(runs, key=lambda best: best.fitness)

    for operator in ("swap", "insertion", "random"):
        best = solve(variant="cabc", operator=operator)
        PermutationSpace(n).validate(best.x)
        assert best.fitness == pytest.approx(optimum), operator
    # Guessing the same number of tours does not come close.
    assert solve(strategy=RandomTours()).fitness > 1.1 * optimum
