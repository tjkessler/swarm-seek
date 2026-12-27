"""Tests for the Colony ask/tell engine."""

from __future__ import annotations

import itertools
import pickle
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from swarm_seek import ContinuousSpace, PermutationSpace
from swarm_seek.backends import NumpyBackend
from swarm_seek.benchmarks import random_cities, rastrigin, rosenbrock, tour_length
from swarm_seek.colony import Colony
from swarm_seek.errors import (
    BoundsError,
    FitnessError,
    ParameterError,
    SwarmSeekError,
    TellShapeError,
)
from swarm_seek.variants import VARIANT_NAMES, OriginalABC, get_variant

KINDS = {name: get_variant(name).space_kind for name in VARIANT_NAMES}
CONTINUOUS = [name for name, kind in KINDS.items() if kind == "continuous"]
ONE_COORDINATE = ("original", "gabc", "qabc")  # variants that change just one value
SPACE = ContinuousSpace([(-5.0, 5.0)] * 2)


def _sphere(x: np.ndarray) -> np.ndarray:
    return np.sum(x**2, axis=1)


def _colony(**kwargs: Any) -> Colony:
    options = {"space": SPACE, "pop_size": 6, "max_evals": 200, "seed": 0}
    return Colony(**{**options, **kwargs})


def _drive(
    colony: Colony, objective: Callable[[np.ndarray], np.ndarray]
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Run to convergence; return ``(phase, candidates, fitnesses)`` per batch."""
    history = []
    while not colony.converged:
        phase, x = colony.phase, colony.ask()
        y = objective(x)
        colony.tell(y)
        history.append((phase, x, y))
    return history


class ScriptedStrategy(OriginalABC):
    """Proposes fixed candidates for chosen sources in the onlooker phase."""

    name = "scripted"

    def __init__(self, sources: Any, candidates: Any) -> None:
        self._onlookers = sources, candidates

    def onlooker_step(self, *args: Any, **kwargs: Any) -> Any:
        return self._onlookers


# --- phases and accounting ---------------------------------------------------


@pytest.mark.parametrize("variant", CONTINUOUS)
def test_cycle_costs_two_evaluations_per_source(variant: str) -> None:
    colony = _colony(variant=variant, max_evals=None, max_iters=5, limit=10_000)
    history = _drive(colony, _sphere)
    phases = [phase for phase, _, _ in history]
    assert phases == ["init"] + ["employed", "onlooker"] * 5
    assert all(x.shape == (6, 2) for _, x, _ in history)
    assert colony.n_iters == 5
    assert colony.n_evals == 6 + 5 * 12


def test_batches_are_never_empty_and_scouts_are_single() -> None:
    colony = _colony(limit=1, max_evals=600)
    history = _drive(colony, _sphere)
    scouts = [len(x) for phase, x, _ in history if phase == "scout"]
    assert len(scouts) > 5
    assert set(scouts) == {1}
    assert {len(x) for phase, x, _ in history[:-1] if phase != "scout"} == {6}


@pytest.mark.parametrize("max_evals", [6, 7, 11, 12, 13, 50, 200])
def test_max_evals_is_never_exceeded(max_evals: int) -> None:
    colony = _colony(max_evals=max_evals, limit=1)
    evaluated = sum(len(x) for _, x, _ in _drive(colony, _sphere))
    assert evaluated == colony.n_evals == max_evals


def test_onlookers_compete_in_order_and_count_trials() -> None:
    # Four onlookers visit source 0 and one visits source 1.
    points = [[1, 1], [2, 2], [4, 4], [0, 1], [3, 3]]
    strategy = ScriptedStrategy([0, 0, 1, 0, 0], points)
    colony = _colony(strategy=strategy, pop_size=4, max_evals=100)
    colony.ask()
    colony.tell([10.0, 10.0, 10.0, 10.0])
    colony.ask()
    colony.tell([11.0, 11.0, np.inf, 11.0])  # infeasible candidates are failures, too
    assert colony._trials.tolist() == [1, 1, 1, 1]
    np.testing.assert_array_equal(colony.ask(), points)
    colony.tell([5.0, 7.0, 10.0, 3.0, 4.0])
    # Source 0: improved to 5, failed with 7, improved to 3, failed with 4 (although
    # that beats the 10 from before this batch). Source 1: a tie fails.
    assert colony._fitness.tolist() == [3.0, 10.0, 10.0, 10.0]
    assert colony._population[0].tolist() == [0.0, 1.0]
    assert colony._trials.tolist() == [1, 2, 1, 1]


@pytest.mark.parametrize("sign", [1, -1])
def test_tiny_differences_between_values_count(sign: int) -> None:
    """The papers compare ``1 / (1 + f)`` instead, which is 1 for all these values."""
    colony = _colony(pop_size=3, sense="minimize" if sign > 0 else "maximize")
    colony.ask()
    colony.tell([sign * 3e-20] * 3)
    colony.ask()
    colony.tell([sign * 2e-20, sign * 4e-20, sign * 1e-20])
    assert colony._fitness.tolist() == [sign * 2e-20, sign * 3e-20, sign * 1e-20]
    assert colony.best.fitness == sign * 1e-20


@pytest.mark.parametrize("value", [50.0, np.inf])
def test_scout_installs_a_new_source(value: float) -> None:
    colony = _colony(pop_size=2, limit=1, max_evals=100)
    colony.ask()
    colony.tell([1.0, 1.0])
    for _ in range(2):  # one employed and one onlooker batch without improvement
        colony.ask()
        colony.tell([2.0, 2.0])
    assert colony.phase == "scout"
    assert colony.n_iters == 0  # the cycle ends with the scout
    abandoned = int(np.argmax(colony._trials))
    replacement = colony.ask()
    colony.tell([value])
    assert colony.phase == "employed"
    assert colony.n_iters == 1
    np.testing.assert_array_equal(colony._population[abandoned], replacement[0])
    assert colony._fitness[abandoned] == value  # worse, but installed anyway
    assert colony._trials[abandoned] == 0
    assert colony._trials[1 - abandoned] > 0  # the other source is not affected
    assert colony.best.fitness == 1.0


def test_max_iters_includes_the_last_scout() -> None:
    colony = _colony(limit=1, max_evals=None, max_iters=1)
    history = _drive(colony, lambda x: np.ones(len(x)))  # nothing ever improves
    assert [phase for phase, _, _ in history] == [
        "init",
        "employed",
        "onlooker",
        "scout",
    ]
    assert colony.n_iters == 1


def test_default_limit_is_sources_times_dimensions() -> None:
    assert _colony(space=ContinuousSpace([(0, 1)] * 7)).limit == 42
    assert _colony(limit=3).limit == 3


# --- best-so-far -------------------------------------------------------------


@pytest.mark.parametrize("batch", ["scout", "last"])
def test_scouts_and_shortened_batches_can_set_the_best(batch: str) -> None:
    """Such improvements are rare in real runs, so script them."""
    colony = _colony(limit=1, max_evals=47)
    lowest = 5.0
    n_improved = 0
    while not colony.converged:
        is_scout = colony.phase == "scout"
        x = colony.ask()
        values = np.full(len(x), 5.0)
        improves = {"scout": is_scout, "last": colony.n_evals + len(x) == 47}
        if improves[batch]:
            assert is_scout or len(x) < 6
            lowest -= 1.0
            values[0] = lowest
            n_improved += 1
        colony.tell(values)
        assert colony.best.fitness == lowest
    assert n_improved >= 1


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
@pytest.mark.parametrize("variant", CONTINUOUS)
def test_best_is_the_best_point_ever_evaluated(variant: str, sense: str) -> None:
    sign = 1.0 if sense == "minimize" else -1.0
    colony = _colony(variant=variant, sense=sense, limit=3, max_evals=3_000)
    seen = np.inf
    n_scouts = 0
    while not colony.converged:
        n_scouts += colony.phase == "scout"
        x = colony.ask()
        y = rosenbrock(x)
        colony.tell(sign * y)
        seen = min(seen, float(y.min()))
        assert sign * colony.best.fitness == seen
        assert rosenbrock(colony.best.x) == seen
    assert n_scouts > 20  # sources, including the best one, are being abandoned


def test_best_survives_scouts_on_tours() -> None:
    cities = random_cities(8, seed=0)
    colony = _colony(space=PermutationSpace(8), variant="cabc", limit=2, max_evals=2000)
    history = _drive(colony, lambda x: tour_length(x, cities))
    assert colony.best.fitness == min(float(y.min()) for _, _, y in history)


def test_strategies_are_given_the_current_state() -> None:
    seen = []

    class Spy(OriginalABC):
        def onlooker_step(self, *arrays: Any, **kwargs: Any) -> Any:
            np.testing.assert_array_equal(arrays[0], colony._population)
            np.testing.assert_array_equal(arrays[1], colony._fitness)
            return super().onlooker_step(*arrays, **kwargs)

        def propose(self, *args: Any, best: np.ndarray, **kwargs: Any) -> np.ndarray:
            seen.append((best.copy(), colony.best.x.copy()))
            return super().propose(*args, best=best, **kwargs)

    colony = _colony(strategy=Spy(), limit=1, max_evals=500)
    _drive(colony, rastrigin)
    assert len(seen) > 20
    for used, best in seen:
        np.testing.assert_array_equal(used, best)


def test_best_requires_a_finite_fitness() -> None:
    colony = _colony()
    with pytest.raises(SwarmSeekError, match="No solution available"):
        _ = colony.best
    colony.ask()
    colony.tell([np.inf] * 6)
    with pytest.raises(SwarmSeekError, match="No solution available"):
        _ = colony.best
    colony.ask()
    colony.tell([np.inf, 4.0, np.inf, 3.0, np.inf, np.inf])
    assert colony.best.fitness == 3.0


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
def test_feasible_candidates_replace_infeasible_sources(sense: str) -> None:
    worst = np.inf if sense == "minimize" else -np.inf
    colony = _colony(sense=sense)
    population = colony.ask()
    colony.tell([worst, worst, 5.0, worst, worst, worst])
    candidates = colony.ask()
    colony.tell([worst, 4.0, worst, 1e300, worst, worst])
    assert colony._fitness.tolist() == [worst, 4.0, 5.0, 1e300, worst, worst]
    assert colony._trials.tolist() == [1, 0, 1, 0, 1, 1]
    expected = population.copy()
    expected[[1, 3]] = candidates[[1, 3]]
    np.testing.assert_array_equal(colony._population, expected)


# --- sense, seeding, isolation -----------------------------------------------


@pytest.mark.parametrize("variant", CONTINUOUS)
def test_maximizing_mirrors_minimizing_the_negative(variant: str) -> None:
    runs = []
    for sense, sign in (("minimize", 1.0), ("maximize", -1.0)):
        colony = _colony(variant=variant, sense=sense, limit=4, max_evals=400)
        # Shifted so that objective values of both signs occur.
        runs.append(_drive(colony, lambda x, s=sign: s * (rastrigin(x) - 20.0)))
    for (_, x_min, y_min), (_, x_max, y_max) in zip(*runs, strict=True):
        np.testing.assert_array_equal(x_min, x_max)
        np.testing.assert_array_equal(y_min, -y_max)


@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_seeded_runs_repeat(variant: str) -> None:
    space = SPACE if variant in CONTINUOUS else PermutationSpace(6)

    def constrained(x: np.ndarray) -> np.ndarray:
        return np.where(x[:, 0] < 1.0, np.inf, _sphere(x[:, :2]))

    runs = [
        np.concatenate(
            [
                x
                for _, x, _ in _drive(
                    _colony(space=space, variant=variant, limit=3, seed=s), constrained
                )
            ]
        )
        for s in (3, 3, np.random.default_rng(3), 4)
    ]
    np.testing.assert_array_equal(runs[0], runs[1])
    np.testing.assert_array_equal(runs[0], runs[2])
    assert not np.array_equal(runs[0], runs[3])


def test_unseeded_runs_differ() -> None:
    assert not np.array_equal(_colony(seed=None).ask(), _colony(seed=None).ask())


def test_changing_a_batch_in_place_does_not_affect_the_colony() -> None:
    def shifting(x: np.ndarray) -> np.ndarray:
        x -= 1.0
        return np.sum(x**2, axis=1)

    colony = _colony(max_evals=600)
    _drive(colony, shifting)
    np.testing.assert_allclose(colony.best.x, [1.0, 1.0], atol=0.05)
    assert colony.best.fitness == pytest.approx(np.sum((colony.best.x - 1.0) ** 2))


def test_objectives_may_reuse_their_output_array() -> None:
    buffer = np.empty(6)

    def reusing(x: np.ndarray) -> np.ndarray:
        buffer[: len(x)] = _sphere(x)
        return buffer[: len(x)]

    colony, reference = _colony(), _colony()
    _drive(colony, reusing)
    _drive(reference, _sphere)
    assert colony.best == reference.best
    np.testing.assert_array_equal(colony._fitness, reference._fitness)


def test_colony_can_be_pickled_mid_run() -> None:
    colony = _colony()
    for _ in range(3):
        colony.tell(_sphere(colony.ask()))
    colony.ask()
    clone = pickle.loads(pickle.dumps(colony))
    for c in (colony, clone):
        c.tell(_sphere(c.pending))
        _drive(c, _sphere)
    assert clone.best == colony.best


# --- ask/tell contract -------------------------------------------------------


def test_ask_and_tell_must_alternate() -> None:
    colony = _colony()
    with pytest.raises(SwarmSeekError, match="ask"):
        colony.tell([1.0])
    colony.ask()
    with pytest.raises(SwarmSeekError, match="tell"):
        colony.ask()


@pytest.mark.parametrize(
    "budget", [{"max_evals": 50}, {"max_iters": 2}, {"stall_evals": 20}]
)
def test_ask_after_convergence_raises(budget: dict[str, int]) -> None:
    colony = _colony(**{"max_evals": 10_000, **budget})
    _drive(colony, lambda x: np.ones(len(x)))
    with pytest.raises(SwarmSeekError, match="converged"):
        colony.ask()


def test_pending_batch_can_be_read_again() -> None:
    colony = _colony()
    assert colony.pending is None
    x = colony.ask()
    np.testing.assert_array_equal(colony.pending, x)
    colony.pending[:] = 0.0  # a copy
    np.testing.assert_array_equal(colony.pending, x)
    colony.tell(_sphere(x))
    assert colony.pending is None


@pytest.mark.parametrize(
    "fitnesses", [[], [1.0] * 5, [1.0] * 7, 1.0, np.ones((6, 1)), np.ones((1, 6))]
)
def test_tell_rejects_wrong_shapes_and_can_be_repeated(fitnesses: Any) -> None:
    colony = _colony()
    x = colony.ask()
    with pytest.raises(TellShapeError, match="expected 6 values, one per candidate"):
        colony.tell(fitnesses)
    assert colony.n_evals == 0
    colony.tell(_sphere(x))
    assert colony.n_evals == 6


@pytest.mark.parametrize(
    ("sense", "bad"),
    [
        ("minimize", np.nan),
        ("minimize", -np.inf),
        ("maximize", np.nan),
        ("maximize", np.inf),
    ],
)
def test_tell_rejects_nan_and_infinitely_good_values(sense: str, bad: float) -> None:
    colony = _colony(sense=sense)
    colony.ask()
    infeasible = np.inf if sense == "minimize" else -np.inf
    with pytest.raises(FitnessError, match=rf"finite.*got \[{bad}\]"):
        colony.tell([1.0, 2.0, bad, 4.0, infeasible, 6.0])


@pytest.mark.parametrize(
    "bad",
    ["high", "2.0", [2.0, 3.0], 10**400, 1j, {}, np.timedelta64(1, "s")],
)
def test_tell_rejects_values_that_are_not_numbers(bad: Any) -> None:
    colony = _colony()
    x = colony.ask()
    with pytest.raises(FitnessError, match="expected 6 real numbers"):
        colony.tell([1.0, 2.0, bad, 4.0, 5.0, 6.0])
    colony.tell(_sphere(x))
    assert colony.n_evals == 6


@pytest.mark.parametrize(("sense", "sign"), [("minimize", 1.0), ("maximize", -1.0)])
def test_infeasible_candidates_can_be_penalized_with_inf(
    sense: str, sign: float
) -> None:
    def constrained(x: np.ndarray) -> np.ndarray:
        return sign * np.where(x[:, 0] < 1.0, np.inf, _sphere(x))

    colony = _colony(sense=sense, max_evals=2_000)
    _drive(colony, constrained)
    np.testing.assert_allclose(colony.best.x, [1.0, 0.0], atol=0.05)


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
@pytest.mark.parametrize("variant", CONTINUOUS)
def test_bees_leave_infeasible_sources_for_random_points(
    variant: str, sense: str
) -> None:
    worst = np.inf if sense == "minimize" else -np.inf
    options = {"variant": variant, "sense": sense, "limit": 10_000}
    options["space"] = ContinuousSpace([(-5.0, 5.0)] * 4)
    colony = _colony(**options)
    population = colony.ask()
    colony.tell([1.0, *[worst] * 5])
    candidates = colony.ask()
    if variant in ONE_COORDINATE:  # an ordinary move
        assert np.sum(candidates[0] == population[0]) == 3
    assert np.all(candidates[1:] != population[1:])
    colony.tell([worst] * 6)
    assert colony.phase == "onlooker"  # all onlookers choose the feasible source
    n_kept = np.sum(colony.ask() == population[0], axis=1)
    if variant in ONE_COORDINATE:
        assert np.all(n_kept == 3)
    elif variant == "mabc":  # keeps each value with a probability of 0.6
        assert np.sum(n_kept) >= 6

    colony = _colony(**options)
    population = colony.ask()
    colony.tell([worst] * 6)
    for phase in ("employed", "onlooker"):
        assert colony.phase == phase
        candidates = colony.ask()
        assert not np.isin(candidates, population).any()
        colony.tell([worst] * 6)

    colony = _colony(**{**options, "max_evals": 6_000, "limit": None})
    points = np.concatenate(
        [x for _, x, _ in _drive(colony, lambda x: [worst] * len(x))]
    )
    shares = np.histogram(points, bins=5, range=(-5.0, 5.0))[0] / points.size
    np.testing.assert_allclose(shares, 0.2, atol=0.02)


def test_bees_leave_infeasible_tours_for_random_ones() -> None:
    colony = _colony(space=PermutationSpace(8), variant="cabc", pop_size=100)
    population = colony.ask()
    colony.tell([np.inf] * 100)
    # Two random tours agree in one city of eight on average, neighbors in five.
    assert np.mean(colony.ask() == population) < 0.2


def test_narrow_feasible_regions_are_found() -> None:
    """Random sampling finds this region with the same budget in 95% of all runs."""

    def objective(x: np.ndarray) -> np.ndarray:
        return np.where(np.all(np.abs(x - 3.0) < 0.5, axis=1), _sphere(x), np.inf)

    n_found = 0
    for seed in range(20):
        colony = _colony(max_evals=300, seed=seed)
        _drive(colony, objective)
        n_found += colony._best is not None
    assert n_found >= 16


@pytest.mark.parametrize(
    ("sources", "candidates", "match"),
    [
        ([0, 1], [[1.0, 1.0]], r"shapes \(2,\) and \(1, 2\)"),
        ([0], [[1.0, 1.0, 1.0]], "one candidate of length 2"),
        ([], np.empty((0, 2)), "one candidate of length 2"),
        ([[0]], [[1.0, 1.0]], r"shapes \(1, 1\) and \(1, 2\)"),
        ([0, 6], [[1.0, 1.0]] * 2, r"must lie in \[0, 5\]"),
        ([-1, 5], [[1.0, 1.0]] * 2, r"must lie in \[0, 5\]"),
        ([0], [[1.0, 6.0]], "outside the box"),
        ([0], [[1.0, np.nan]], "must be finite"),
        ([0.9], [[1.0, 1.0]], "expected integers"),
        ([0], [["1.0", "1.0"]], "got text"),
        ([0], [None], "got None"),
        ([0], np.ma.masked_array([[1.0, 1.0]], mask=[[True, False]]), "masked"),
    ],
)
def test_invalid_candidates_from_a_custom_strategy(
    sources: list[int], candidates: Any, match: str
) -> None:
    colony = _colony(strategy=ScriptedStrategy(sources, candidates))
    for _ in range(2):
        colony.tell(_sphere(colony.ask()))
    with pytest.raises(SwarmSeekError, match=f"onlooker batch.*'scripted'.*{match}"):
        colony.ask()


@pytest.mark.parametrize(
    ("scouts", "match"),
    [(([0], [[9.0, 0.0]]), "outside the box"), ((0, [[1.0, 0.0]]), "got shapes")],
)
def test_invalid_scouts_from_a_custom_strategy(scouts: Any, match: str) -> None:
    class Faulty(OriginalABC):
        name = "faulty"

        def scout_step(self, *args: Any, **kwargs: Any) -> Any:
            return scouts

    colony = _colony(strategy=Faulty())
    for _ in range(3):
        colony.tell(_sphere(colony.ask()))
    with pytest.raises(SwarmSeekError, match=f"scout batch.*'faulty'.*{match}"):
        colony.ask()


@pytest.mark.parametrize("step", ["onlooker_step", "scout_step"])
@pytest.mark.parametrize(
    "returned", [None, ([0], [[0.0, 0.0]], "extra"), ([0, [1]], [[0.0, 0.0]] * 2)]
)
def test_steps_must_return_sources_and_candidates(step: str, returned: Any) -> None:
    strategy = OriginalABC()
    setattr(strategy, step, lambda *args, **kwargs: returned)
    colony = _colony(strategy=strategy)
    with pytest.raises(SwarmSeekError, match="'original' must return .sources, cand"):
        for _ in range(3):
            colony.tell(_sphere(colony.ask()))


def test_spaces_may_reuse_the_array_that_they_return() -> None:
    class Reusing(ContinuousSpace):
        buffer = np.empty((6, 2))

        def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
            self.buffer[:n] = super().sample(n, rng)
            return self.buffer[:n]

    runs = []
    for space in (SPACE, Reusing([(-5.0, 5.0)] * 2)):
        colony = _colony(space=space, limit=1)
        phases = []
        points = []
        while not colony.converged:
            space.sample(6, np.random.default_rng(1))  # as another colony would do
            phases.append(colony.phase)
            points.extend(colony.ask().tolist())
            space.sample(6, np.random.default_rng(1))
            colony.tell(_sphere(colony.pending))
        assert {"init", "scout"} < set(phases)
        runs.append(points)
    assert runs[0] == runs[1]


class Even(ContinuousSpace):
    """Only even numbers are feasible."""

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.repair(super().sample(n, rng))

    def repair(self, x: np.ndarray) -> np.ndarray:
        return 2.0 * np.round(super().repair(x) / 2.0)

    def validate(self, x: np.ndarray) -> None:
        super().validate(x)
        if np.any(x % 2.0):
            raise BoundsError("odd")


class Precedence(PermutationSpace):
    """Element 0 has to come before element 1."""

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.repair(super().sample(n, rng))

    def repair(self, x: np.ndarray) -> np.ndarray:
        x = super().repair(x)
        for row in x:
            i, j = sorted(np.flatnonzero(row < 2.0))
            row[i], row[j] = 0.0, 1.0
        return x

    def validate(self, x: np.ndarray) -> None:
        super().validate(x)
        if any(np.argmin(row) > np.flatnonzero(row == 1.0)[0] for row in x):
            raise BoundsError("wrong order")


@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_every_variant_repairs_its_candidates(variant: str) -> None:
    is_continuous = variant in CONTINUOUS
    space = Even([(-20.0, 20.0)] * 5) if is_continuous else Precedence(5)
    colony = _colony(space=space, variant=variant, max_evals=2_000)
    _drive(colony, lambda x: _sphere(x[:, ::2] - 4.0))
    space.validate(colony.best.x[np.newaxis])
    assert colony.best.fitness == (0.0 if is_continuous else 5.0)


@pytest.mark.parametrize("points", [np.zeros((1, 2)), np.zeros((9, 2)), [["a", "b"]]])
def test_invalid_random_points_from_a_custom_space(points: Any) -> None:
    class Broken(ContinuousSpace):
        broken = False

        def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
            return points if self.broken else super().sample(n, rng)

    space = Broken([(-5.0, 5.0)] * 2)
    colony = _colony(space=space)
    colony.ask()
    colony.tell([np.inf] * 6)
    space.broken = True
    with pytest.raises(SwarmSeekError, match="Invalid employed batch.*Broken"):
        colony.ask()
    with pytest.raises(SwarmSeekError, match="Invalid init batch.*Broken"):
        _colony(space=space).ask()


def test_strategies_cannot_modify_trial_counters_or_parameters() -> None:
    n_steps = 0

    class Careless(OriginalABC):
        def propose(self, *args: Any, params: Any, **kwargs: Any) -> Any:
            nonlocal n_steps
            with pytest.raises(TypeError):
                params["limit"] = 1_000
            n_steps += 1
            return super().propose(*args, params=params, **kwargs)

        def scout_step(self, trials: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            with pytest.raises(TypeError):
                kwargs["params"]["limit"] = 1_000
            trials[:] = 0

    colony = _colony(strategy=Careless())
    for _ in range(2):
        colony.tell(_sphere(colony.ask()))
    colony.ask()
    assert n_steps == 2
    with pytest.raises(ValueError, match="read-only"):
        colony.tell([1.0] * 6)


def test_strategies_may_send_several_scouts() -> None:
    class Scouts(OriginalABC):
        def scout_step(self, *args: Any, **kwargs: Any) -> Any:
            return [4, 1], [[1.0, 2.0], [3.0, 4.0]]

    colony = _colony(strategy=Scouts())
    for _ in range(3):  # nothing improves, so all trial counters increase
        colony.ask()
        colony.tell([1.0] * 6)
    assert colony.phase == "scout"
    assert np.all(colony._trials > 0)
    np.testing.assert_array_equal(colony.ask(), [[1.0, 2.0], [3.0, 4.0]])
    colony.tell([70.0, 80.0])
    assert colony._population[[4, 1]].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert colony._fitness[[4, 1]].tolist() == [70.0, 80.0]
    assert colony._trials[[4, 1]].tolist() == [0, 0]


@pytest.mark.parametrize("name", ["population", "fitness"])
def test_strategies_cannot_modify_the_colony(name: str) -> None:
    class Careless(OriginalABC):
        def employed_step(
            self, population: np.ndarray, fitness: np.ndarray, *args: Any, **kwargs: Any
        ) -> Any:
            {"population": population, "fitness": fitness}[name][0] = 1.0
            return super().employed_step(population, fitness, *args, **kwargs)

    colony = _colony(strategy=Careless())
    colony.tell(_sphere(colony.ask()))
    with pytest.raises(ValueError, match="read-only"):
        colony.ask()


class Flaky(OriginalABC):
    """Fails while ``broken`` is true."""

    broken = True

    def scout_step(self, *args: Any, **kwargs: Any) -> Any:
        if self.broken:
            raise RuntimeError("no scouts today")
        return super().scout_step(*args, **kwargs)


def test_failing_scout_leaves_the_colony_unchanged() -> None:
    strategy = Flaky()
    colony = _colony(strategy=strategy, max_evals=100)
    for _ in range(2):
        colony.tell(_sphere(colony.ask()))
    colony.ask()
    values = [0.0] * 6  # every candidate improves its source
    before = pickle.dumps(colony)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="no scouts today"):
            colony.tell(values)
        assert pickle.dumps(colony) == before
    strategy.broken = False
    colony.tell(values)
    assert colony.n_iters == 1


class WarmStart(ContinuousSpace):
    """Starts from given points."""

    def __init__(self, bounds: Any, initial: np.ndarray) -> None:
        super().__init__(bounds)
        self.initial = initial

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.initial if n == len(self.initial) else super().sample(n, rng)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
def test_custom_initial_population_is_copied_as_float64(dtype: type) -> None:
    initial = np.random.default_rng(0).integers(-5, 6, size=(6, 2)).astype(dtype)
    space = WarmStart([(-5.0, 5.0)] * 2, initial.copy())
    bests = []
    for _ in range(2):
        colony = _colony(space=space, max_evals=1_000)
        _drive(colony, lambda x: _sphere(x - 0.5))
        bests.append(colony.best)
    assert bests[0] == bests[1]
    assert bests[0].fitness < 1e-6
    np.testing.assert_array_equal(space.initial, initial)


def test_scalar_is_accepted_for_a_single_candidate() -> None:
    colony = _colony(max_evals=7)
    colony.tell(_sphere(colony.ask()))
    assert colony.ask().shape == (1, 2)
    with pytest.raises(TellShapeError):
        colony.tell([[0.5]])
    colony.tell(np.float64(0.5))
    assert colony.converged


def _state(colony: Colony) -> list[Any]:
    """Return everything that ``tell`` changes, except for a scout's random point."""
    best = colony.best
    return [
        colony._population.tolist(),
        colony._fitness.tolist(),
        colony._trials.tolist(),
        (best.x.tolist(), best.fitness, colony._evals_since_best),
        (colony.n_evals, colony.n_iters, colony.phase),
        None if colony._scouts is None else colony._scouts.sources.tolist(),
    ]


def test_an_interrupted_tell_can_be_repeated() -> None:
    """Interrupt every function call that ``tell`` makes, in every phase."""

    def interrupted_tell(colony: Colony, values: np.ndarray, call: int) -> bool:
        calls = itertools.count()

        def interrupt(_frame: Any, _event: str, function: Any) -> None:
            if function is not sys.setprofile and next(calls) == call:
                raise KeyboardInterrupt

        sys.setprofile(interrupt)
        try:
            colony.tell(values)
        except KeyboardInterrupt:
            return True
        finally:
            sys.setprofile(None)
        return False

    colony = _colony(pop_size=4, limit=1, max_evals=60)
    phases = set()
    while not colony.converged:
        phases.add(colony.phase)
        values = _sphere(colony.ask())
        before = pickle.dumps(colony)
        colony.tell(values)
        for call in itertools.count():
            copy = pickle.loads(before)
            if not interrupted_tell(copy, values, call):
                break
            if copy.pending is not None:
                copy.tell(values)
            assert _state(copy) == _state(colony)
        assert call > 20
    assert phases == {"init", "employed", "onlooker", "scout"}


# --- stopping criteria -------------------------------------------------------


def test_stall_counts_evaluations_since_the_last_improvement() -> None:
    colony = _colony(pop_size=4, max_evals=1_000, stall_evals=6)
    colony.ask()
    colony.tell([3.0, 1.0, 2.0, 4.0])  # two evaluations since the best
    assert not colony.converged
    colony.ask()
    colony.tell([1.0, 1.0, np.inf, np.inf])  # neither ties nor failures improve
    assert colony.converged
    assert colony.n_evals == 8

    colony = _colony(pop_size=4, max_evals=1_000, stall_evals=8)
    _drive(colony, lambda x: [np.inf] * len(x))  # nothing feasible at all
    assert colony.n_evals == 8


@pytest.mark.parametrize("position", [0, 1, 3])
def test_stall_limit_is_exact(position: int) -> None:
    values = np.full(4, 5.0)
    values[position] = 1.0
    since_best = 3 - position
    for stall_evals, stops in ((since_best + 4, True), (since_best + 5, False)):
        colony = _colony(pop_size=4, max_evals=1_000, stall_evals=stall_evals)
        colony.ask()
        colony.tell(values)
        colony.ask()
        colony.tell([5.0] * 4)
        assert colony.converged is stops


def test_stall_is_not_reset_by_losing_the_best_source() -> None:
    colony = _colony(limit=1, max_evals=50_000, stall_evals=300)
    history = _drive(colony, lambda x: np.round(_sphere(x), 1))
    values = np.concatenate([y for _, _, y in history])
    last_improvement = int(np.argmin(values))
    assert 300 <= values.size - 1 - last_improvement < 300 + 6


def test_run_without_a_budget_raises_at_the_first_ask() -> None:
    colony = _colony(max_evals=None, stall_evals=1_000)  # may never stop
    with pytest.raises(SwarmSeekError, match="max_evals or max_iters"):
        colony.ask()
    colony.configure_budgets(max_iters=1)
    _drive(colony, _sphere)
    assert colony.n_iters == 1


def test_budgets_can_only_change_before_the_first_ask() -> None:
    colony = _colony(max_evals=500)
    colony.configure_budgets(max_evals=20, stall_evals=1_000)
    colony.ask()
    with pytest.raises(SwarmSeekError, match="before the first ask"):
        colony.configure_budgets(max_evals=30)
    colony.tell([1.0] * 6)
    for budget in ("max_evals", "max_iters", "stall_evals"):
        with pytest.raises(SwarmSeekError, match="before the first ask"):
            colony.configure_budgets(**{budget: 30})
    _drive(colony, _sphere)
    assert colony.n_evals == 20


def test_only_complete_cycles_are_counted() -> None:
    for max_evals, n_iters in ((12, 0), (13, 0), (17, 0), (18, 1), (29, 1), (30, 2)):
        colony = _colony(max_evals=max_evals)
        _drive(colony, _sphere)
        assert colony.n_iters == n_iters, max_evals


def test_rejected_budgets_leave_the_colony_unchanged() -> None:
    colony = _colony(max_evals=30)
    with pytest.raises(ParameterError, match="stall_evals"):
        colony.configure_budgets(max_evals=100, stall_evals=0)
    _drive(colony, _sphere)
    assert colony.n_evals == 30


# --- constructor validation --------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pop_size": 1}, "pop_size must be >= 2"),
        ({"pop_size": 6.5}, "pop_size must be an integer"),
        ({"limit": 0}, "limit must be >= 1"),
        ({"limit": 2.9}, "limit must be an integer"),
        ({"limit": "x"}, "limit must be an integer"),
        ({"limit": True}, "limit must be an integer"),
        ({"max_evals": 0}, "max_evals must be >= 1"),
        ({"max_evals": 5}, r"at least pop_size \(6\)"),
        ({"max_evals": float("inf")}, "max_evals must be an integer"),
        ({"max_iters": 0}, "max_iters must be >= 1"),
        ({"stall_evals": 0}, "stall_evals must be >= 1"),
        ({"sense": "sideways"}, "sense must be one of"),
        ({"seed": -1}, "seed must be a non-negative integer"),
        ({"seed": "abc"}, "seed must be a non-negative integer"),
        ({"max_eval": 5}, "Unknown parameter.*'max_eval'"),
        ({"variant": "gabc", "c": 9}, "Unknown parameter.*'c'.*Accepted.*'C'"),
        ({"variant": "mabc", "MR": 2}, "MR must be a finite number"),
        ({"variant": "cabc"}, "'cabc' needs a permutation space"),
        (
            {"space": PermutationSpace(4)},
            "needs a continuous space.*Use variant='cabc'",
        ),
        (
            {"space": [(0.0, 1.0)]},
            "must implement Space, like ContinuousSpace.*lacks n_dim, kind",
        ),
        ({"space": ContinuousSpace}, "space must be an instance.*ContinuousSpace"),
        ({"strategy": OriginalABC}, "strategy must be an instance.*OriginalABC"),
        ({"backend": NumpyBackend}, "backend must be an instance.*NumpyBackend"),
        ({"limit": np.True_}, "limit must be an integer"),
        ({"variant": "gabc", "C": 10**400}, "C must be a finite number"),
        ({"backend": None}, "backend must implement BackendProtocol"),
        ({"strategy": object()}, "strategy must implement VariantStrategy"),
        (
            {"variant": OriginalABC()},
            "must be a name such as 'gabc'; got .*Pass strategy instances as",
        ),
    ],
)
def test_invalid_arguments_raise_immediately(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ParameterError, match=match):
        _colony(**kwargs)


def test_integral_floats_are_accepted() -> None:
    assert len(_drive(_colony(max_evals=1e2, pop_size=np.int64(6)), _sphere)) > 0


def test_strategy_takes_precedence_over_variant() -> None:
    colony = _colony(variant="does-not-exist", strategy=OriginalABC())
    _drive(colony, _sphere)
    assert colony.best.fitness < 1.0
