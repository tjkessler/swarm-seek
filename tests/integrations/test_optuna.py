"""Tests for ABCSampler (requires Optuna)."""

from __future__ import annotations

import contextlib
import copy
import gc
import math
import os
import pickle
import subprocess
import sys
import time
import weakref
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

optuna = pytest.importorskip("optuna")

from swarm_seek.colony import Colony
from swarm_seek.errors import ParameterError
from swarm_seek.integrations import ABCSampler, optuna_sampler

N_DIM = 4


@pytest.fixture(autouse=True)
def _quiet() -> Iterator[None]:
    level = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    yield
    optuna.logging.set_verbosity(level)


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Any]:
    storage = optuna.storages.RDBStorage(f"sqlite:///{tmp_path}/study.db")
    yield storage
    storage.engine.dispose()


def _value(x: np.ndarray) -> np.ndarray:
    return np.sum(x**2, axis=-1)


def _suggest(trial: Any) -> float:
    """Sphere on [-5, 5]^N_DIM."""
    x = [trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(N_DIM)]
    return float(_value(np.array(x)))


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Record ``(expected, told)`` values for every batch of a Sphere study."""
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    tell = Colony.tell

    def recording(self: Colony, fitnesses: Any) -> None:
        expected = _value(self.pending * 10.0 - 5.0)  # unit cube to [-5, 5]
        batches.append((expected, np.array(fitnesses, dtype=float)))
        tell(self, fitnesses)

    monkeypatch.setattr(Colony, "tell", recording)
    return batches


def _assert_scores_match(
    batches: list[tuple[np.ndarray, np.ndarray]],
    *,
    at_least: int,
    n_infeasible: int | None = 0,
    study: Any = None,
) -> None:
    """Check that every candidate got its own value.

    Exactly ``n_infeasible`` candidates have to be infeasible instead, or any number if
    it is ``None``. If ``study`` is given, candidates of its pruned trials are not
    compared.
    """
    expected = np.concatenate([batch[0] for batch in batches])
    values = np.concatenate([batch[1] for batch in batches])
    assert values.size >= at_least
    compared = np.isfinite(values)
    if n_infeasible is not None:
        assert np.count_nonzero(~compared) == n_infeasible
    if study is not None:
        pruned = study.get_trials(states=[optuna.trial.TrialState.PRUNED])
        points = [list(trial.params.values()) for trial in pruned]
        skipped = _value(np.array(points)).round(9)
        compared &= ~np.isin(expected.round(9), skipped)
        assert 0 < np.count_nonzero(compared) < values.size
    np.testing.assert_allclose(values[compared], expected[compared])


def _attempts(n: int = 200) -> Iterator[int]:
    """Bound a loop that waits for something that depends on the seed."""
    yield from range(n)
    pytest.fail("It never happened. Choose another seed.")


def _study(sampler: Any = None, **kwargs: Any) -> Any:
    return optuna.create_study(sampler=sampler or ABCSampler(seed=0), **kwargs)


def test_every_score_reaches_its_candidate(told: list[Any]) -> None:
    _study().optimize(_suggest, n_trials=200)
    # One random trial, then whole batches: at most the last one is incomplete.
    _assert_scores_match(told, at_least=194)


def _discrete(trial: Any) -> float:
    """Optimum 0 at (3, 0.2, "b"), out of 180 combinations."""
    k = trial.suggest_int("k", 0, 9)
    s = trial.suggest_float("s", 0.0, 0.5, step=0.1)
    c = trial.suggest_categorical("c", ["a", "b", "c"])
    return float((k - 3) ** 2 + (10 * s - 2) ** 2 + (c != "b"))


def test_known_proposals_are_not_evaluated_again() -> None:
    def objective(trial: Any) -> float:
        trial.suggest_categorical("constant", ["c"])
        return _discrete(trial)

    best = []
    for seed in range(5):
        study = _study(ABCSampler(seed=seed))
        study.optimize(objective, n_trials=80)
        assert len({tuple(trial.params.values()) for trial in study.trials}) >= 79
        best.append(study.best_value)
    assert np.median(best) == 0.0


@pytest.mark.filterwarnings("ignore:Choices for a categorical")
@pytest.mark.parametrize(
    "layers", [[[8], [16, 8], [32, 16, 8], [64]], [[8, 8], [16, 8], [64, 64]]]
)
def test_categories_may_be_unhashable(layers: list[list[int]]) -> None:
    def objective(trial: Any) -> float:
        chosen = trial.suggest_categorical("layers", layers)
        return float(abs(sum(chosen) - 24) + trial.suggest_float("x", 0.0, 1.0))

    study = _study()
    study.optimize(objective, n_trials=40)
    assert study.best_params["layers"] == [16, 8]


def test_nan_can_be_a_category(told: list[Any]) -> None:
    def objective(trial: Any) -> float:
        return float(math.isnan(trial.suggest_categorical("c", [math.nan, 1.0, 2.0])))

    _study().optimize(objective, n_trials=12)
    assert all(np.isfinite(values).all() for _, values in told)


def test_no_proposal_runs_twice_at_the_same_time() -> None:
    """With four values, a batch of five has at least one of them twice."""

    def suggest(trial: Any) -> float:
        return float(trial.suggest_int("x", 0, 3))

    study = _study()
    study.optimize(suggest, n_trials=1)
    trials = [study.ask() for _ in range(5)]
    values = [suggest(trial) for trial in trials]
    guided = [
        v for v, trial in zip(values, trials, strict=True) if trial.relative_params
    ]
    assert len(guided) == len(set(guided)) > 1


@pytest.mark.parametrize("outcome", ["FAIL", "PRUNED"])
def test_proposals_without_a_value_are_not_evaluated_again(outcome: str) -> None:
    def objective(trial: Any) -> float:
        value = _discrete(trial)
        if trial.params["k"] % 3 == 0:
            trial.report(value, step=0)
            raise RuntimeError if outcome == "FAIL" else optuna.TrialPruned
        return value

    study = _study()
    study.optimize(objective, n_trials=100, catch=(RuntimeError,))
    states = [trial.state for trial in study.trials]
    first = states.index(optuna.trial.TrialState.COMPLETE)  # random trials until then
    guided = [tuple(trial.params.values()) for trial in study.trials[first + 1 :]]
    assert states.count(optuna.trial.TrialState[outcome]) > 5
    assert len(set(guided)) == len(guided) > 90


@pytest.mark.parametrize("error", [RuntimeError, optuna.TrialPruned])
def test_proposals_that_end_early_are_not_evaluated_again(error: Any) -> None:
    guided = []

    def objective(trial: Any) -> float:
        k = trial.suggest_int("k", 0, 9)
        if trial.relative_params:
            guided.append(tuple(trial.relative_params.values()))
        if k % 3 == 0:
            raise error  # before it suggests the other parameters
        s = trial.suggest_float("s", 0.0, 0.5, step=0.1)
        c = trial.suggest_categorical("c", ["a", "b", "c"])
        return float((k - 3) ** 2 + (10 * s - 2) ** 2 + (c != "b"))

    _study().optimize(objective, n_trials=100, catch=(RuntimeError,))
    assert len(set(guided)) == len(guided) > 80


def test_categories_keep_their_order() -> None:
    sizes = optuna.distributions.CategoricalDistribution(["small", "medium", "large"])
    decoded = [optuna_sampler._decode(u, sizes) for u in (0.0, 0.3, 0.5, 0.7, 1.0)]
    assert decoded == ["small", "small", "medium", "large", "large"]


def test_trials_that_fail_before_they_use_their_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study = _study()
    study.optimize(_discrete, n_trials=1)

    def fail(*args: Any) -> None:
        monkeypatch.undo()
        raise OSError

    monkeypatch.setattr(study._storage, "set_trial_param", fail)
    study.optimize(_discrete, n_trials=1, catch=(OSError,))
    assert study.trials[-1].state == optuna.trial.TrialState.FAIL
    assert not study.sampler._run.known  # so the proposal can come again


def test_interrupts_while_switching_studies(monkeypatch: pytest.MonkeyPatch) -> None:
    sampler = ABCSampler(seed=0)
    _study(sampler).optimize(_suggest, n_trials=2)
    second = _study(sampler)

    def interrupted() -> None:
        monkeypatch.undo()
        raise KeyboardInterrupt

    monkeypatch.setattr(optuna_sampler, "IntersectionSearchSpace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        second.ask().suggest_float("y", 0, 1)
    second.optimize(lambda t: t.suggest_float("y", 0, 1), n_trials=10)
    assert set(sampler._run.search_space) == {"y"}


def test_known_values_are_told_to_the_colony(monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study()
    n_told = 0
    tell = Colony.tell

    def checking(self: Colony, fitnesses: Any) -> None:
        nonlocal n_told
        for row, value in zip(self.pending, fitnesses, strict=True):
            params = study.sampler._run._to_params(row)
            assert value == _discrete(optuna.trial.FixedTrial(params))
            n_told += 1
        tell(self, fitnesses)

    monkeypatch.setattr(Colony, "tell", checking)
    study.optimize(_discrete, n_trials=80)
    assert n_told > 160


def test_studies_continue_at_random_when_the_space_is_used_up() -> None:
    guided = []

    def objective(trial: Any) -> int:
        k: int = trial.suggest_int("k", 0, 3)
        guided.append(bool(trial.relative_params))
        return k

    study = _study()
    study.optimize(objective, n_trials=40)
    assert {trial.params["k"] for trial in study.trials} == {0, 1, 2, 3}
    assert 3 <= sum(guided) <= 4
    assert not any(guided[-30:])
    n_evals = study.sampler._run.colony.n_evals
    study.optimize(objective, n_trials=1)
    assert study.sampler._run.colony.n_evals == n_evals  # does not search again


def test_failed_trials_count_as_infeasible(told: list[Any]) -> None:
    def objective(trial: Any) -> float:
        value = _suggest(trial)
        if trial.number % 7 == 3:
            raise RuntimeError("crashed")
        if trial.number % 7 == 5:
            raise optuna.TrialPruned  # without having reported anything
        return float("nan") if trial.number % 7 == 6 else value

    _study().optimize(objective, n_trials=200, catch=(RuntimeError,))
    _assert_scores_match(told, at_least=189, n_infeasible=None)
    n_infeasible = sum(int(np.isinf(values).sum()) for _, values in told)
    assert 70 < n_infeasible < 95


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_pruned_trials_count_with_their_last_value_or_the_median(
    direction: str, told: list[Any]
) -> None:
    study = _study(direction=direction)
    study.optimize(_suggest, n_trials=1)
    trials = [study.ask() for _ in range(5)]
    values = [_suggest(trial) for trial in trials]
    for i in np.argsort(values[:3]):  # the last value is not the median
        study.tell(trials[i], values[i])
    pruned = optuna.trial.TrialState.PRUNED
    for trial, last in ((trials[3], 1e6), (trials[4], -1e6)):
        trial.report(5.0, step=0)
        trial.report(last, step=1)
        study.tell(trial, state=pruned)
    median = float(np.median([study.trials[0].value, *values[:3]]))
    scores = [1e6, median] if direction == "minimize" else [median, -1e6]
    np.testing.assert_allclose(told[0][1], [*values[:3], *scores])


@pytest.mark.parametrize(
    "pruner", [None, optuna.pruners.HyperbandPruner(max_resource=9)]
)
def test_the_median_covers_all_completed_trials(pruner: Any, told: list[Any]) -> None:
    """Hyperband hides the trials of other brackets from the sampler."""
    study = _study(pruner=pruner, study_name="hyperband")
    study.optimize(_suggest, n_trials=11)  # a random trial and two batches
    for _ in range(5):
        trial = study.ask()
        _suggest(trial)
        trial.report(-1e6, step=0)
        trial.should_prune()  # Hyperband only sets up its brackets now
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    completed = [trial.value for trial in study.trials[:11]]
    np.testing.assert_allclose(told[2][1], np.median(completed))


@pytest.mark.parametrize(("direction", "sign"), [("minimize", 1), ("maximize", -1)])
def test_infeasible_trials_do_not_make_pruned_ones_infeasible(
    direction: str, sign: int, told: list[Any]
) -> None:
    """Otherwise, the median would be infinite once half of all trials are."""
    study = _study(direction=direction)
    for value in (7.0, math.inf, math.inf, 7.0):  # the first trial is random
        trial = study.ask()
        _suggest(trial)
        study.tell(trial, sign * value)
    for value in (9.0, 5.0):
        trial = study.ask()
        _suggest(trial)
        trial.report(sign * value, step=0)
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    assert (sign * told[0][1]).tolist() == [math.inf, math.inf, 7.0, 9.0, 7.0]


def test_trials_can_be_pruned_before_all_parameters_are_known(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=6)
    values = []
    for _ in range(5):
        trial = study.ask()
        values.append(200.0 + trial.suggest_float("x0", -5.0, 5.0))
        trial.report(values[-1], step=0)
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    np.testing.assert_allclose(told[1][1], values)  # not infeasible
    trial = study.ask()
    trial.suggest_float("x0", -5.0, 5.0)
    assert set(trial.relative_params) == {"x0", "x1", "x2", "x3"}


@pytest.mark.parametrize("final_value", [8.0, sys.float_info.max, math.inf])
def test_early_values_do_not_mislead_the_colony(
    final_value: float, told: list[Any]
) -> None:
    """They can look better than any final one, before the colony has seen any."""
    study = _study()
    for trial in [study.ask(), study.ask()]:
        _suggest(trial)
        study.tell(trial, final_value)
    for _ in range(5):
        trial = study.ask()
        _suggest(trial)
        trial.report(0.001, step=0)
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    assert told[0][1].tolist() == [final_value] * 5


def test_pruners_do_not_stop_the_search_of_a_resumed_study() -> None:
    """All first trials of the new colony are worse than the study, and pruned."""

    def objective(trial: Any) -> float:
        value = _suggest(trial)
        for step in range(16):
            trial.report(value + 3 * math.exp(-step / 4), step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return value

    for seed in range(5):
        pruner = optuna.pruners.SuccessiveHalvingPruner()
        study = _study(ABCSampler(seed=seed), pruner=pruner)
        study.optimize(objective, n_trials=100)
        study.sampler = ABCSampler(seed=seed)
        study.optimize(objective, n_trials=50)
        assert np.isfinite(study.sampler._run.colony._fitness).any()


def test_pruning_does_not_end_the_guided_search() -> None:
    """Scouts are pruned nearly always. As infeasible points, they would stay random."""

    def objective(trial: Any) -> float:
        value = _suggest(trial)
        for step in range(16):
            trial.report(value + 30 * math.exp(-step / 4), step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return value

    bests = []
    for seed in range(5):
        pruner = optuna.pruners.SuccessiveHalvingPruner()
        study = _study(ABCSampler(seed=seed), pruner=pruner)
        study.optimize(objective, n_trials=300)
        assert np.isfinite(study.sampler._run.colony._fitness).all()
        bests.append(study.best_value)
    assert np.median(bests) < 0.03


@pytest.mark.skipif(
    not hasattr(optuna.trial.Trial, "set_constraint"), reason="needs Optuna 5"
)
def test_trials_that_violate_a_constraint_are_infeasible(told: list[Any]) -> None:
    def objective(trial: Any) -> float:
        value = _suggest(trial)
        trial.set_constraint("first", 2.0 - trial.params["x0"])
        trial.set_constraint("second", trial.params["x1"])
        trial.set_constraint("third", -100.0)  # does not make up for the others
        trial.set_constraint("fourth", 0.0)  # satisfied
        return value

    study = _study()
    study.optimize(objective, n_trials=150)
    _assert_scores_match(told, at_least=140, n_infeasible=None)
    violated = {
        (round(trial.value, 9), trial.params["x0"] < 2.0 or trial.params["x1"] > 0.0)
        for trial in study.trials
    }
    for expected, values in told:
        pairs = zip(expected.round(9).tolist(), np.isinf(values).tolist(), strict=True)
        assert set(pairs) <= violated
    late = [trial.params["x0"] for trial in study.trials[-50:]]
    assert np.median(late) >= 2.0


@pytest.mark.skipif(
    not hasattr(optuna.trial.Trial, "set_constraint"), reason="needs Optuna 5"
)
def test_pruned_trials_can_violate_a_constraint(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=6)
    for violation in (1.0, -1.0, 1.0, 0.0, 0.0):
        trial = study.ask()
        _suggest(trial)
        trial.set_constraint("c", violation)
        trial.report(500.0, step=0)
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    assert told[1][1].tolist() == [math.inf, 500.0, math.inf, 500.0, 500.0]


@pytest.mark.skipif(
    not hasattr(optuna.trial.Trial, "set_constraint"), reason="needs Optuna 5"
)
def test_the_median_ignores_trials_that_violate_a_constraint(told: list[Any]) -> None:
    study = _study()
    for value, violation in ((7.0, 0.0), (100.0, 1.0), (100.0, 1.0)):
        trial = study.ask()
        _suggest(trial)
        trial.set_constraint("c", violation)
        study.tell(trial, value)
    for _ in range(5):
        trial = study.ask()
        _suggest(trial)
        trial.report(5.0, step=0)
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    assert set(told[0][1]) == {math.inf, 7.0}


@pytest.mark.parametrize(
    "method", ["_to_params", "_key", "_tell_if_complete", "record"]
)
def test_interrupts_do_not_break_the_sampler(
    method: str, told: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=20)
    for _ in _attempts():
        if None not in study.sampler._run.scores:
            break
        study.optimize(_suggest, n_trials=1)
    # The next trial starts a new batch.
    original = getattr(optuna_sampler._Run, method)

    def interrupted(*_: Any, **__: Any) -> Any:
        monkeypatch.setattr(optuna_sampler._Run, method, original)
        raise KeyboardInterrupt

    monkeypatch.setattr(optuna_sampler._Run, method, interrupted)
    # Optuna fails with the other error if ``after_trial`` is interrupted.
    with pytest.raises((KeyboardInterrupt, UnboundLocalError)):
        study.optimize(_suggest, n_trials=1)
    study.optimize(_suggest, n_trials=30)
    _assert_scores_match(told, at_least=45)


def test_interrupts_while_a_result_is_recorded(told: list[Any]) -> None:
    """The same proposal can be in a batch twice, and both need the score."""

    def objective(trial: Any) -> float:
        return float(trial.suggest_int("x", 0, 3))

    def interrupt(frame: Any, event: str, arg: Any) -> Any:
        nonlocal lines_left
        if frame.f_code is not optuna_sampler._Run.record.__code__:
            return None
        lines_left -= event == "line"
        if lines_left == 0:
            sys.settrace(None)
            raise KeyboardInterrupt
        return interrupt

    for n_lines in _attempts():
        study = _study()
        study.optimize(objective, n_trials=1)
        trial = study.ask()
        objective(trial)
        proposals = [proposal["x"] for proposal in study.sampler._run.proposals]
        assert proposals.count(trial.params["x"]) > 1
        lines_left = n_lines + 1
        previous = sys.gettrace()
        sys.settrace(interrupt)
        with contextlib.suppress(KeyboardInterrupt):
            study.tell(trial, trial.params["x"])
        sys.settrace(previous)
        told.clear()
        study.optimize(objective, n_trials=10)
        assert told[0][1].tolist() == proposals
        if lines_left > 0:  # not interrupted
            break
    assert n_lines > 3


@pytest.mark.parametrize("method", ["_to_params", "_key"])
def test_late_results_after_an_interrupt_are_ignored(
    method: str, told: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=1)
    slow = study.ask()
    value = _suggest(slow)
    study.optimize(_suggest, n_trials=9)  # the last one before the slow one is given up
    assert not told
    original = getattr(optuna_sampler._Run, method)

    def interrupted(*args: Any) -> Any:
        if told:  # starting the next batch
            raise KeyboardInterrupt
        return original(*args)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(optuna_sampler._Run, method, interrupted)
        study.optimize(_suggest, n_trials=1)
    study.tell(slow, value)
    study.optimize(_suggest, n_trials=30)
    _assert_scores_match(told, at_least=30, n_infeasible=1)


def test_failed_trials_when_maximizing(told: list[Any]) -> None:
    def objective(trial: Any) -> float:
        value = _suggest(trial)
        return float("nan") if trial.number % 4 == 0 else value

    study = _study(direction="maximize")
    study.optimize(objective, n_trials=100)
    values = np.concatenate([batch[1] for batch in told])
    assert set(values[~np.isfinite(values)]) == {-np.inf}
    _assert_scores_match(told, at_least=90, n_infeasible=None)


def test_enqueued_trials_are_ignored_by_the_colony(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=30)
    for x0 in (1.0, 2.0, 3.0):
        study.enqueue_trial({"x0": x0})
    study.enqueue_trial({f"x{i}": 0.5 for i in range(N_DIM)})
    study.optimize(_suggest, n_trials=100)
    _assert_scores_match(told, at_least=110)


def test_trials_enqueued_without_parameters_are_guided() -> None:
    study = _study()
    study.optimize(_suggest, n_trials=1)
    study.enqueue_trial({}, user_attrs={"note": "no parameters"})
    trial = study.ask()
    _suggest(trial)
    assert trial.user_attrs
    assert trial.relative_params


def test_retried_trials_are_ignored_by_the_colony(told: list[Any]) -> None:
    """Optuna retries a crashed trial with the parameters it had so far."""
    study = _study()
    study.optimize(_suggest, n_trials=20)
    distribution = optuna.distributions.FloatDistribution(-5.0, 5.0)
    for x0 in (0.1, 0.2):
        study.add_trial(
            optuna.trial.create_trial(
                state=optuna.trial.TrialState.WAITING,
                params={"x0": x0},
                distributions={"x0": distribution},
            )
        )
    study.optimize(_suggest, n_trials=60)
    _assert_scores_match(told, at_least=70)


@pytest.mark.parametrize("prune", [True, False])
@pytest.mark.parametrize(
    ("old", "new"), [("z", "a"), ("z", 0.5), ("z", None), (0.5, "z"), (None, "z")]
)
def test_parameters_can_be_fixed_to_new_values(
    old: Any, new: Any, prune: bool, told: list[Any]
) -> None:
    """In memory, Optuna accepts imported trials whose parameters had other values."""
    distributions = {
        "x": optuna.distributions.FloatDistribution(0.0, 1.0),
        "c": optuna.distributions.CategoricalDistribution([old, "b"]),
    }

    def objective(trial: Any) -> float:
        x = trial.suggest_float("x", 0.0, 1.0)
        assert trial.suggest_categorical("c", [new]) == new
        if prune:
            trial.report(x, step=0)
            raise optuna.TrialPruned
        return float(x)

    study = _study()
    for c in (old, "b", old):
        study.add_trial(
            optuna.trial.create_trial(
                params={"x": 0.5, "c": c}, distributions=distributions, value=0.0
            )
        )
    study.optimize(objective, n_trials=20)
    assert len(told) >= 3
    # Pruned trials leave the search space as it is, and none of them has completed.
    assert all(np.isposinf(values).all() == prune for _, values in told)


def test_enqueued_trial_that_fails_early(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=20)
    study.enqueue_trial({"x3": 1.0})

    def crash(trial: Any) -> float:
        trial.suggest_float("x0", -5.0, 5.0)
        raise RuntimeError

    study.optimize(crash, n_trials=1, catch=(RuntimeError,))
    study.optimize(_suggest, n_trials=40)
    assert all(np.isfinite(values).all() for _, values in told)


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_proposals_of_lost_trials_count_as_infeasible(
    direction: str, told: list[Any]
) -> None:
    study = _study(direction=direction)
    study.optimize(_suggest, n_trials=1)
    batch = [study.ask() for _ in range(5)]
    values = [_suggest(trial) for trial in batch]
    for i in (0, 1, 3):
        study.tell(batch[i], values[i])
    # Five more trials have to finish, since only one trial runs at a time.
    study.optimize(_suggest, n_trials=3)
    for _ in range(2):  # failed trials count as well
        trial = study.ask()
        _suggest(trial)
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
    assert not told
    study.optimize(_suggest, n_trials=1)
    worst = math.inf if direction == "minimize" else -math.inf
    expected = [values[0], values[1], worst, values[3], worst]
    np.testing.assert_allclose(told[0][1], expected)
    for i in (2, 4):  # too late
        study.tell(batch[i], values[i])
    for _ in range(10):  # the patience starts anew for every batch
        overlapping = [study.ask() for _ in range(8)]
        values = [_suggest(trial) for trial in overlapping]
        for trial, value in zip(overlapping, values, strict=True):
            study.tell(trial, value)
    _assert_scores_match(told, at_least=45, n_infeasible=2)


@pytest.mark.parametrize("n_workers", [2, 8, 64])
def test_no_trial_is_given_up_with_many_workers(
    n_workers: int, told: list[Any]
) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=1)
    rng = np.random.default_rng(0)
    running: list[tuple[float, int, Any, float]] = []
    now = 0.0
    for _ in range(12 * n_workers):  # on average, trials take one unit of time
        while len(running) < n_workers:
            trial, end = study.ask(), now + rng.uniform(0.5, 1.5)
            running.append((end, trial.number, trial, _suggest(trial)))
        running.sort()
        now, _, trial, value = running.pop(0)
        study.tell(trial, value)
    _assert_scores_match(told, at_least=15)


def test_every_lost_trial_costs_the_same_patience(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=1)
    costs = []
    for _ in range(2):
        for _ in _attempts():
            lost = study.ask()
            value = _suggest(lost)
            if lost.relative_params:
                break
            study.tell(lost, value)
        n_infeasible = sum(np.isinf(values).sum() for _, values in told)
        n_before = len(study.trials)
        for _ in _attempts():
            if sum(np.isinf(values).sum() for _, values in told) > n_infeasible:
                break
            study.optimize(_suggest, n_trials=1)
        costs.append(len(study.trials) - n_before)
        study.optimize(_suggest, n_trials=300)
    assert max(costs) <= 12  # at most the rest of the batch, and then 5 or 6 more


@pytest.mark.parametrize("n_workers", [2, 8, 32])
def test_lost_trials_are_given_up_while_others_run(
    n_workers: int, told: list[Any]
) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=1)
    _suggest(study.ask())  # is never told
    running: list[tuple[Any, float]] = []
    for _ in range(20 * n_workers):
        while len(running) < n_workers:
            trial = study.ask()
            running.append((trial, _suggest(trial)))
        study.tell(*running.pop(0))
    assert len(told) > 1


@pytest.mark.parametrize("killed", [True, False])
def test_patience_follows_the_number_of_workers(killed: bool, told: list[Any]) -> None:
    """After 50 trials at once, it must not take 250 single ones to give one up."""
    study = _study()
    study.optimize(_suggest, n_trials=1)
    trials = [study.ask() for _ in range(50)]
    values = [_suggest(trial) for trial in trials]
    for trial, value in zip(trials[1:], values[1:], strict=True):
        study.tell(trial, value)
        if killed:  # while the workers run their next trials
            _suggest(study.ask())
    n_before = len(study.trials)
    for _ in _attempts():
        if told:
            break
        study.optimize(_suggest, n_trials=1)
    assert 5 <= len(study.trials) - n_before <= 100
    np.testing.assert_allclose(told[0][1], [math.inf, *values[1:5]])


@pytest.mark.parametrize("lost", ["sometimes", "in a region"])
def test_steady_losses_do_not_end_the_guided_search(lost: str) -> None:
    study = _study()
    rng = np.random.default_rng(0)
    guided = []
    for _ in range(400):
        trial = study.ask()
        value = _suggest(trial)
        guided.append(bool(trial.relative_params))
        is_lost = rng.random() < 0.1 if lost == "sometimes" else trial.params["x0"] < -3
        if not is_lost:
            study.tell(trial, value)
    assert sum(guided[-200:]) > 60
    assert study.best_value < 0.5  # random search reaches about 2


def test_many_trials_can_be_asked_for_at_once(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=1)
    for _ in range(5):
        trials, values = [], []
        for _ in range(100):
            trials.append(study.ask())
            values.append(_suggest(trials[-1]))
        for trial, value in zip(trials, values, strict=True):
            study.tell(trial, value)
    _assert_scores_match(told, at_least=25)


def test_old_unfinished_trials_do_not_delay_the_colony() -> None:
    study = _study()
    study.optimize(_suggest, n_trials=1)
    for _ in range(100):  # for example from a worker that was stopped
        study.ask()
    study.optimize(_suggest, n_trials=20)  # from here on, only one trial is missing
    _suggest(study.ask())
    batch = study.sampler._run.batch
    study.optimize(_suggest, n_trials=50)
    assert study.sampler._run.batch > batch


def test_trials_can_finish_in_any_order(told: list[Any]) -> None:
    study = _study()
    rng = np.random.default_rng(0)
    for _ in range(40):
        trials = [study.ask() for _ in range(5)]
        values = [_suggest(trial) for trial in trials]
        for i in rng.permutation(5):
            study.tell(trials[i], values[i])
    _assert_scores_match(told, at_least=130)


@pytest.fixture
def _never_give_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests with threads, where a busy computer can delay one short trial a lot."""
    monkeypatch.setattr(optuna_sampler, "_PATIENCE", 10**6)


@pytest.mark.usefixtures("_never_give_up")
def test_parallel_trials(told: list[Any]) -> None:
    study = _study()
    # Switch threads as often as possible, so that a missing lock is noticed.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        study.optimize(_suggest, n_trials=200, n_jobs=8)
    finally:
        sys.setswitchinterval(interval)
    assert len(study.trials) == 200
    _assert_scores_match(told, at_least=40)  # the rest is sampled at random


def test_abandoned_trials_do_not_block_the_colony(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=5)
    abandoned = [study.ask() for _ in range(6)]
    values = [_suggest(trial) for trial in abandoned]
    study.optimize(_suggest, n_trials=200)
    _assert_scores_match(told, at_least=100, n_infeasible=1)
    for trial, value in zip(abandoned, values, strict=True):  # late results
        study.tell(trial, value)
    study.optimize(_suggest, n_trials=50)
    # Only one of the six had a proposal of the colony.
    _assert_scores_match(told, at_least=140, n_infeasible=1)


@pytest.mark.usefixtures("_never_give_up")
def test_slow_parallel_trials_are_not_repeated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handed_out: Counter[tuple[int, int]] = Counter()
    next_slot = optuna_sampler._Run.next_slot

    def recording(self: optuna_sampler._Run, *args: Any) -> int | None:
        slot = next_slot(self, *args)
        if slot is not None:
            handed_out[self.batch, slot] += 1
        return slot

    monkeypatch.setattr(optuna_sampler._Run, "next_slot", recording)

    def objective(trial: Any) -> float:
        value = _suggest(trial)
        time.sleep(0.02 if trial.number % 7 == 0 else 0.002)
        return value

    _study().optimize(objective, n_trials=150, n_jobs=8)
    assert len(handed_out) > 10
    assert max(handed_out.values()) == 1


def test_replaced_proposals_do_not_block_the_colony() -> None:
    """Optuna replaces values outside a range that depends on another parameter."""

    def objective(trial: Any) -> float:
        kind = trial.suggest_categorical("kind", ["wide", "narrow"])
        k = trial.suggest_int("k", 1, 100 if kind == "wide" else 10)
        x = trial.suggest_float("x", 0.0, 1.0)
        if kind == "narrow":
            raise optuna.TrialPruned
        return (k - 60) ** 2 + x

    n_pruned = []
    for seed in range(5):
        study = _study(ABCSampler(seed=seed))
        study.optimize(objective, n_trials=100)
        late = study.trials[-50:]
        n_pruned.append(sum(t.state == optuna.trial.TrialState.PRUNED for t in late))
    assert np.median(n_pruned) < 20


@pytest.mark.parametrize("name", ["a", "z"])  # before and after "b" in the space
def test_values_that_optuna_rejects_are_infeasible(name: str, told: list[Any]) -> None:
    """Rounding makes Optuna replace many points of such a fine grid."""

    def objective(trial: Any) -> float:
        a = trial.suggest_float(name, 300, 400, step=1e-7)
        b = trial.suggest_float("b", -5.0, 5.0)  # is never replaced
        return float(_value(np.array([a / 10 - 35, b])))  # as if a were on [-5, 5]

    _study().optimize(objective, n_trials=100)
    expected, values = (np.concatenate([b[i] for b in told]) for i in (0, 1))
    assert values.size >= 94
    evaluated = np.isfinite(values)
    np.testing.assert_allclose(values[evaluated], expected[evaluated], atol=1e-5)
    assert 0.1 < np.mean(evaluated) < 0.9


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_sampler_beats_random_search(direction: str) -> None:
    sign = 1.0 if direction == "minimize" else -1.0

    def median_best(make: Any) -> float:
        bests = []
        for seed in range(5):
            study = _study(make(seed=seed), direction=direction)
            study.optimize(lambda t: sign * _suggest(t), n_trials=250)
            bests.append(sign * study.best_value)
        return float(np.median(bests))

    assert median_best(ABCSampler) < median_best(optuna.samplers.RandomSampler) / 10


@pytest.mark.parametrize("first", [True, False])
def test_parameters_with_one_value_do_not_stop_the_colony(first: bool) -> None:
    """Optuna sets such parameters itself, possibly before it asks the sampler."""
    guided = 0

    def objective(trial: Any) -> float:
        nonlocal guided
        if first:
            trial.suggest_categorical("optimizer", ["adam"])
        value = _suggest(trial)
        trial.suggest_float("fixed", 7.0, 7.0)
        guided += bool(trial.relative_params)
        return value

    _study().optimize(objective, n_trials=30)
    assert guided == 29  # all but the first


def test_every_distribution_is_sampled_evenly() -> None:
    choices = ["x", None, float("nan")]

    def objective(trial: Any) -> float:
        trial.suggest_float("plain", 2.0, 4.0)
        trial.suggest_float("step", 0.0, 1.0, step=0.25)
        trial.suggest_float("log", 1e-5, 1e-1, log=True)
        trial.suggest_int("int", 1, 3)
        trial.suggest_int("int_step", 0, 100, step=50)
        trial.suggest_int("int_log", 1, 4, log=True)
        trial.suggest_categorical("choice", choices)
        trial.suggest_float("single", 7.0, 7.0)
        return 0.0

    n = 1_500
    study = _study(ABCSampler(pop_size=n, seed=0))
    study.optimize(objective, n_trials=n + 1)
    params = [trial.params for trial in study.trials[1:]]

    def shares(name: str) -> dict[str, float]:
        counts = Counter(str(p[name]) for p in params)
        return {value: count / n for value, count in counts.items()}

    def share_below(name: str, bound: float) -> float:
        return float(np.mean([p[name] < bound for p in params]))

    even = pytest.approx
    assert shares("step") == even(
        dict.fromkeys(["0.0", "0.25", "0.5", "0.75", "1.0"], 1 / 5), abs=0.05
    )
    assert shares("int") == even(dict.fromkeys("123", 1 / 3), abs=0.05)
    for name, values in (("int_step", "0 50 100"), ("choice", "x None nan")):
        assert shares(name) == even(dict.fromkeys(values.split(), 1 / 3), abs=0.05)
    assert share_below("plain", 3.0) == even(0.5, abs=0.05)
    assert share_below("log", 1e-3) == even(0.5, abs=0.05)
    int_log = {str(i): math.log((i + 0.5) / (i - 0.5), 9) for i in range(1, 5)}
    assert shares("int_log") == even(int_log, abs=0.04)
    assert shares("single") == {"7.0": 1.0}
    searched = study.sampler.infer_relative_search_space(study, study.trials[-1])
    assert searched.keys() == study.trials[-1].params.keys() - {"single"}


def test_decoded_values_stay_in_range() -> None:
    rng = np.random.default_rng(0)
    for low, high in np.sort(rng.uniform(0.1, 100.0, size=(200, 2))).tolist():
        for dist in (
            optuna.distributions.FloatDistribution(low, high),
            optuna.distributions.FloatDistribution(low, high, log=True),
            optuna.distributions.FloatDistribution(
                round(low, 1), round(high, 1) + 1.0, step=0.1
            ),
            optuna.distributions.IntDistribution(int(low) + 1, int(high) + 2, log=True),
        ):
            for u in (0.0, 1.0):
                value = optuna_sampler._decode(u, dist)
                assert dist.low <= value <= dist.high
                assert type(value) is type(dist.low)


@pytest.mark.parametrize(
    ("low", "high", "step", "n_points"),
    [
        (0.1, 1.0, 0.3, 4),  # 0.1 + 3 * 0.3 is 0.9999999999999999
        (0.0, 0.7, 0.1, 8),  # 0.7 / 0.1 is 6.999999999999999
    ],
)
def test_every_grid_point_has_one_value(
    low: float, high: float, step: float, n_points: int
) -> None:
    dist = optuna.distributions.FloatDistribution(low, high, step=step)
    values = {optuna_sampler._decode(float(u), dist) for u in np.linspace(0, 1, 101)}
    grid = low + step * np.arange(n_points)
    np.testing.assert_allclose(sorted(values), grid, atol=1e-12)


def test_unknown_distributions_are_rejected() -> None:
    with pytest.raises(NotImplementedError, match="does not support object"):
        optuna_sampler._decode(0.5, object())


def test_seeded_studies_repeat() -> None:
    values = []
    for _ in range(2):
        study = _study(ABCSampler(seed=5))
        study.optimize(_suggest, n_trials=60)
        values.append([trial.value for trial in study.trials])
    assert values[0] == values[1]


def test_seeded_studies_do_not_depend_on_the_storage(database: Any) -> None:
    def objective(trial: Any) -> float:
        return sum(trial.suggest_float(name, 0.0, 1.0) for name in "zcxa")

    values = []
    for storage in (None, database):
        study = _study(storage=storage)
        study.optimize(objective, n_trials=30)
        values.append([trial.value for trial in study.trials])
    assert values[0] == values[1]


def test_seeded_scripts_can_be_repeated() -> None:
    """In particular, the hash of a string differs between processes."""
    code = (
        "import optuna\n"
        "from swarm_seek.integrations import ABCSampler\n"
        "optuna.logging.set_verbosity(optuna.logging.ERROR)\n"
        "study = optuna.create_study(sampler=ABCSampler(seed=0))\n"
        "study.optimize(lambda t: t.suggest_float('x', -1, 1) ** 2, n_trials=10)\n"
        "print([trial.value for trial in study.trials])"
    )
    results = [
        subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
        ).stdout
        for hash_seed in ("1", "2")
    ]
    assert results[0] == results[1] != ""


def test_reseeding_changes_the_proposals() -> None:
    """Optuna reseeds copies of a sampler so that parallel workers differ."""
    study = _study(ABCSampler(seed=5))
    study.optimize(_suggest, n_trials=10)
    copies = [pickle.loads(pickle.dumps(study.sampler)) for _ in range(2)]
    proposals = []
    for sampler in copies:
        sampler.reseed_rng()
        worker = _study(sampler, study_name=study.study_name)
        worker.add_trials(study.trials)
        worker.optimize(_suggest, n_trials=20)
        proposals.append({tuple(t.params.values()) for t in worker.trials[20:]})
    assert proposals[0].isdisjoint(proposals[1])


def test_reseeding_changes_the_current_sampler() -> None:
    late, independent = [], []
    for _ in range(2):
        study = _study(ABCSampler(seed=5))
        study.optimize(_suggest, n_trials=10)
        study.sampler.reseed_rng()
        study.optimize(_suggest, n_trials=20)
        late.append([tuple(t.params.values()) for t in study.trials[-10:]])
        independent.append(_independent_values(study.sampler))
    # Single points can coincide, because both start from the same food sources.
    assert late[0] != late[1]
    assert independent[0] != independent[1]


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy])
def test_reseeding_a_copy_leaves_the_original_alone(duplicate: Any) -> None:
    values = []
    for reseed in (False, True):
        study = _study(ABCSampler(seed=5))
        study.optimize(_suggest, n_trials=8)
        sampler = duplicate(study.sampler)
        if reseed:
            sampler.reseed_rng()
        study.optimize(_suggest, n_trials=12)
        guided = [trial.value for trial in study.trials]
        values.append((guided, _independent_values(study.sampler)))
    assert values[0] == values[1]


def test_unseeded_samplers_differ() -> None:
    assert _values(seed=None)[0] != _values(seed=None)[0]


def test_unseeded_copies_differ() -> None:
    """Each worker process gets a copy of the sampler, without ``reseed_rng``."""
    study = _study(ABCSampler())
    study.optimize(_suggest, n_trials=3)
    proposals = []
    for _ in range(2):
        worker = _study(pickle.loads(pickle.dumps(study.sampler)))
        worker.add_trials(study.trials)
        trial = worker.ask()
        _suggest(trial)
        proposals.append(trial.relative_params)
    assert proposals[0]
    assert proposals[0] != proposals[1]


def _suggest_sometimes(trial: Any) -> float:
    """Suggest a parameter that some trials lack, so it is never guided."""
    value = _suggest(trial)
    if trial.number % 2 == 0:
        trial.suggest_float("sometimes", 0.0, 1.0)
    return value


def _independent_values(sampler: ABCSampler, n_trials: int = 3) -> list[float]:
    study = _study(sampler)
    study.optimize(_suggest_sometimes, n_trials=n_trials)
    return [t.params["sometimes"] for t in study.trials if "sometimes" in t.params]


@pytest.mark.parametrize("method", ["fork", "pickle"])
def test_other_processes_start_a_colony_of_their_own(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=8)
    colony = study.sampler._run
    if method == "pickle":
        study.sampler = pickle.loads(pickle.dumps(study.sampler))
    else:
        monkeypatch.setattr(optuna_sampler.os, "getpid", lambda: -1)
    study.optimize(_suggest, n_trials=1)
    new_colony = study.sampler._run
    assert new_colony is not None
    assert new_colony is not colony
    study.optimize(_suggest, n_trials=9)
    assert study.sampler._run is new_colony  # only starts anew once


def test_seeded_copies_depend_on_the_trial_number() -> None:
    """Even with the same process id, which is common in containers."""
    state = pickle.dumps(ABCSampler(seed=0))
    failed = optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL)
    values = []
    for n_failed in (0, 1):
        study = _study(pickle.loads(state))
        study.add_trials([failed] * n_failed)
        study.optimize(_suggest, n_trials=1)
        values.append(study.trials[-1].params["x0"])
    assert values[0] != values[1]


@pytest.mark.parametrize("seed", [None, 0])
def test_trials_asked_for_in_another_process(
    seed: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before Optuna 4.6, ``ask`` inferred the search space, not the first suggest."""
    study = _study(ABCSampler(seed=seed))
    study.optimize(_suggest, n_trials=3)
    space = study.sampler.infer_relative_search_space(study, study.trials[-1])
    trials = [study.ask() for _ in range(2)]
    frozen = [study._storage.get_trial(trial._trial_id) for trial in trials]
    state = pickle.dumps(study.sampler)
    monkeypatch.setattr(optuna_sampler.os, "getpid", lambda: -1)
    values = []
    for trial in frozen:
        worker = pickle.loads(state)
        values.append(worker.sample_independent(study, trial, "x0", space["x0"]))
    assert values[0] != values[1]
    # A forked process starts with the original's colony, which it must not use.
    assert study.sampler.sample_relative(study, frozen[0], space) == {}


def test_trials_for_worker_processes_can_be_guided() -> None:
    """If the workers only get the parameters, one colony sees all results."""
    distribution = optuna.distributions.FloatDistribution(-5.0, 5.0)
    distributions = {f"x{i}": distribution for i in range(N_DIM)}
    study = _study(ABCSampler(seed=0, pop_size=4))
    n_guided = 0
    for _ in range(20):
        trials = [study.ask(distributions) for _ in range(4)]
        n_guided += sum(bool(trial.relative_params) for trial in trials)
        for trial in trials:
            study.tell(trial, float(_value(np.array(list(trial.params.values())))))
    assert n_guided > 70


@pytest.mark.parametrize("same_process", [True, False])
def test_seeded_copies_are_reproducible(
    same_process: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    sampler = ABCSampler(seed=0)
    copies = []
    for _ in range(2):
        copies.append(pickle.dumps(sampler))
        _independent_values(sampler)  # copies do not depend on what it did before
    if not same_process:
        monkeypatch.setattr(optuna_sampler.os, "getpid", lambda: -1)
    first, second = (_independent_values(pickle.loads(state)) for state in copies)
    assert first == second


@pytest.mark.parametrize("n_trials_before", [0, 1, 7])
def test_samplers_with_the_same_seed_differ_in_one_study(n_trials_before: int) -> None:
    """The same script may run in several processes, or again to resume a study."""
    study = _study()
    for _ in range(4):
        study.sampler = ABCSampler(seed=0)
        if n_trials_before:  # in a study of its own
            _study(study.sampler).optimize(_suggest, n_trials=n_trials_before)
        study.optimize(_suggest_sometimes, n_trials=5)
    for name in ("x0", "sometimes"):
        values = [t.params[name] for t in study.trials if name in t.params]
        assert len(set(values)) == len(values) >= 10


def test_random_parameters_of_a_trial_differ() -> None:
    study = _study()
    trial = study.ask()
    values = []
    for i in range(3):  # each suggested by another copy
        study.sampler = pickle.loads(pickle.dumps(study.sampler))
        values.append(trial.suggest_float(f"x{i}", 0.0, 1.0))
    assert len(set(values)) == 3


def test_the_seed_reaches_random_values() -> None:
    first, again, *others = (
        _independent_values(ABCSampler(seed=seed), n_trials=9)
        for seed in (0, 0, 1, 2, 3)
    )
    assert first == again
    values = sum(others, first)
    assert len(set(values)) == len(values) == 4 * 5


def test_discrete_studies_wait_for_scouts() -> None:
    n_guided = 0

    def objective(trial: Any) -> float:
        nonlocal n_guided
        x = [trial.suggest_int(name, 0, 3) for name in "abcd"]
        n_guided += bool(trial.relative_params)
        return float(sum((v - 2) ** 2 for v in x))

    study = _study(ABCSampler(limit=200, seed=0))
    study.optimize(objective, n_trials=150)
    assert n_guided > 140  # otherwise the sampler gives up and turns to random points


def test_values_told_through_another_study_object(
    database: Any, told: list[Any]
) -> None:
    study = _study(storage=database, study_name="shared")
    worker = optuna.load_study(study_name="shared", storage=database)
    n_guided = 0
    for i in range(40):
        trial = study.ask()
        value = _suggest(trial)
        n_guided += bool(trial.relative_params)
        if i % 10 == 9:
            worker.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        elif i % 10 == 8:
            trial.report(-1.0, step=0)
            worker.tell(trial.number, state=optuna.trial.TrialState.PRUNED)
        else:
            worker.tell(trial.number, value)
    # Trials 9, 19, 29, and 39 failed, but the last batch is incomplete.
    _assert_scores_match(told, at_least=25, n_infeasible=3, study=study)
    assert all((values > 0.0).all() for _, values in told)  # the median, not -1
    assert n_guided > 25


def test_sampler_can_be_reused_for_another_study() -> None:
    sampler = ABCSampler(seed=0)
    _study(sampler).optimize(lambda t: t.suggest_float("x", -1, 1) ** 2, n_trials=30)
    second = _study(sampler, direction="maximize")
    second.optimize(lambda t: t.suggest_float("x", 100, 200), n_trials=150)
    late = [trial.params["x"] for trial in second.trials[-50:]]
    assert np.median(late) > 150.0  # searches the new range in the new direction


@pytest.mark.parametrize(
    ("url", "name", "n_queued"),
    [
        ("sqlite:///{}/reused.db", "same", 0),  # only the number of trials differs
        ("sqlite:///{}/reused.db", None, 20),  # only the name differs
        (None, "same", 20),  # only the id differs
    ],
)
def test_a_new_study_can_look_like_a_deleted_one(
    url: str | None, name: str | None, n_queued: int, tmp_path: Path
) -> None:
    """This only happens if both studies use the same storage object."""
    url = url and url.format(tmp_path)
    storage = optuna.storages.get_storage(url)
    sampler = ABCSampler(seed=0)
    for direction, n_first in (("minimize", 0), ("maximize", n_queued)):
        study = _study(sampler, storage=storage, study_name=name, direction=direction)
        for _ in range(n_first):
            study.enqueue_trial({"x": 0.5})
        study.optimize(lambda t: t.suggest_float("x", 0.0, 1.0), n_trials=n_first + 8)
        assert sampler._run.minimize is (direction == "minimize")
        optuna.delete_study(study_name=study.study_name, storage=storage)
    if url:
        storage._backend.engine.dispose()


def test_studies_in_other_storages_can_have_the_same_name_and_id() -> None:
    sampler = ABCSampler(seed=0)
    for direction, n_first in (("minimize", 0), ("maximize", 20)):
        study = _study(sampler, study_name="same", direction=direction)
        assert study._study_id == 0
        for _ in range(n_first):
            study.enqueue_trial({"x": 0.5})
        study.optimize(lambda t: t.suggest_float("x", 0.0, 1.0), n_trials=n_first + 8)
        assert sampler._run.minimize is (direction == "minimize")


def test_studies_that_share_a_sampler_do_not_mix(database: Any) -> None:
    sampler = ABCSampler(seed=0)
    proposals = []
    for _ in range(2):  # same name, different study
        study = _study(sampler, study_name="same", storage=database)
        study.optimize(_suggest, n_trials=12)
        proposals.append([tuple(t.params.values()) for t in study.trials])
        optuna.delete_study(study_name="same", storage=database)
    for _ in range(2):  # same name and id in separate in-memory storages
        study = _study(sampler, study_name="same")
        study.optimize(_suggest, n_trials=12)
        proposals.append([tuple(t.params.values()) for t in study.trials])
    shared = optuna.storages.InMemoryStorage()
    for _ in range(2):  # different ids in one storage
        study = _study(sampler, storage=shared)
        study.optimize(_suggest, n_trials=12)
        proposals.append([tuple(t.params.values()) for t in study.trials])
    # Every study starts a colony with the same seed, not where the last one stopped.
    assert all(p[1:] == proposals[0][1:] for p in proposals)


def test_late_results_of_another_study_are_ignored(told: list[Any]) -> None:
    sampler = ABCSampler(seed=0)
    other = _study(sampler)
    other.optimize(lambda t: t.suggest_float("y", 0, 1), n_trials=3)
    late = other.ask()
    late.suggest_float("y", 0, 1)
    told.clear()
    study = _study(sampler)
    study.optimize(_suggest, n_trials=3)
    trial = study.ask()  # has the same number as the late trial
    value = _suggest(trial)
    other.tell(late, -999.0)
    study.tell(trial, value)
    study.optimize(_suggest, n_trials=60)
    _assert_scores_match(told, at_least=50)


def test_unfinished_trials_of_an_earlier_study_are_forgotten(told: list[Any]) -> None:
    """The second study has no trial with the number of the unfinished one."""
    sampler = ABCSampler(seed=0)
    first = _study(sampler)
    first.optimize(_suggest, n_trials=20)
    _suggest(first.ask())  # never finishes
    told.clear()
    second = _study(sampler)
    second.optimize(_suggest, n_trials=1)
    trials = [second.ask() for _ in range(8)]  # more than one batch
    for trial, value in [(trial, _suggest(trial)) for trial in trials]:
        second.tell(trial, value)
    _assert_scores_match(told, at_least=5)


def test_resumed_study_does_not_repeat_trials() -> None:
    study = _study()
    study.optimize(_suggest, n_trials=30)
    study.sampler = ABCSampler(seed=0)
    study.optimize(_suggest, n_trials=30)
    points = [tuple(trial.params.values()) for trial in study.trials]
    assert set(points[1:30]).isdisjoint(points[30:])


@pytest.mark.parametrize("shared", [True, False])
def test_interleaved_studies_do_not_share_a_colony(shared: bool) -> None:
    sampler = ABCSampler(seed=0)
    storage = optuna.storages.InMemoryStorage() if shared else None
    first = _study(sampler, storage=storage)
    second = _study(sampler, storage=storage, direction="maximize")
    space = {"x": optuna.distributions.FloatDistribution(0.0, 1.0)}
    trial = optuna.trial.create_trial(state=optuna.trial.TrialState.RUNNING)
    for study in (first, second):
        study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)
        sampler.infer_relative_search_space(study, trial)
    # ``second`` took over the sampler, so ``first`` gets no proposal from its colony.
    assert sampler.sample_relative(first, trial, space) == {}
    assert sampler.sample_relative(second, trial, space) != {}


@pytest.mark.parametrize(("direction", "sign"), [("minimize", 1), ("maximize", -1)])
def test_infinite_values(direction: str, sign: int, told: list[Any]) -> None:
    for extreme, reported in (
        (sign * math.inf, sign * math.inf),
        (-sign * math.inf, -sign * sys.float_info.max),  # the best possible value
    ):
        told.clear()

        def objective(trial: Any, extreme: float = extreme) -> float:
            value = _suggest(trial)
            return extreme if trial.number % 5 == 4 else value

        _study(direction=direction).optimize(objective, n_trials=60)
        values = np.concatenate([batch[1] for batch in told])
        expected = np.concatenate([batch[0] for batch in told])
        assert 5 < np.count_nonzero(values == reported) < 30
        usual = values != reported
        np.testing.assert_allclose(values[usual], expected[usual])


def test_conditional_parameters(told: list[Any]) -> None:
    def objective(trial: Any) -> float:
        value = _suggest(trial)
        if trial.suggest_categorical("kind", ["a", "b"]) == "a":
            return value + trial.suggest_float("only_a", 0.0, 1.0)
        return value

    bests = []
    for seed in range(5):
        study = _study(ABCSampler(seed=seed))
        study.optimize(objective, n_trials=150)
        bests.append(study.best_value)
    assert np.median(bests) < 1.5  # random search reaches about 3
    assert len(told) > 0


def test_good_combinations_are_repeated_if_other_parameters_are_random() -> None:
    """The same proposal can score differently then, so one trial does not settle it."""
    n_best = 0

    def objective(trial: Any) -> float:
        nonlocal n_best
        a, b = (trial.suggest_int(name, 0, 3) for name in "ab")
        rate = trial.suggest_float(f"rate_{a}", 0.0, 1.0)
        n_best += bool(trial.relative_params) and (a, b) == (1, 2)
        return float((a - 1) ** 2 + (b - 2) ** 2 + (rate - 0.7) ** 2)

    study = _study()
    study.optimize(objective, n_trials=200)
    assert n_best > 20
    assert study.best_value < 1e-3


@pytest.mark.parametrize("error", [RuntimeError, optuna.TrialPruned])
def test_trials_that_end_early_do_not_exclude_their_proposal(error: Any) -> None:
    """Another trial with the same proposal can have good values of the others."""
    n_best = 0
    stop = False

    def objective(trial: Any) -> float:
        nonlocal n_best, stop
        a, b = (trial.suggest_int(name, 0, 3) for name in "ab")
        if trial.relative_params and (a, b) == (1, 2):
            n_best += 1
            if stop:
                stop = False
                trial.report(9.0, step=0)
                raise error
        rate = trial.suggest_float(f"rate_{a}", 0.0, 1.0)
        return float((a - 1) ** 2 + (b - 2) ** 2 + (rate - 0.7) ** 2)

    study = _study()
    study.optimize(objective, n_trials=60)
    stop, n_best = True, 0
    study.optimize(objective, n_trials=100, catch=(RuntimeError,))
    assert not stop
    assert n_best > 10


def test_scores_are_only_reused_if_nothing_else_varies() -> None:
    stop = True
    plain = []

    def objective(trial: Any) -> float:
        nonlocal stop
        x = trial.suggest_int("x", 0, 9)
        kind = trial.suggest_categorical("kind", ["plain", "tuned"])
        if kind == "plain":
            if trial.relative_params:
                plain.append(x)
            return float(x)
        if stop and set(trial.relative_params) == {"kind", "x"}:
            stop = False
            raise RuntimeError  # looks as if there were no other parameters
        return x + trial.suggest_float("rate", 0.0, 1.0)

    study = _study()
    study.optimize(objective, n_trials=80, catch=(RuntimeError,))
    assert not stop
    # Scores from before the first "rate" are forgotten, so a few come again.
    assert len(plain) < len(set(plain)) + 5
    assert {kind for kind, _ in study.sampler._run.known} == {0}  # only "plain"


@pytest.mark.parametrize(("direction", "sign"), [("minimize", 1), ("maximize", -1)])
@pytest.mark.parametrize(
    "order",
    [
        ["second succeeds", "first fails"],
        ["first succeeds", "second fails"],
        ["second fails", "first succeeds"],
        ["first succeeds"],  # and the second is lost
    ],
)
def test_bad_results_do_not_replace_good_ones(
    order: list[str], direction: str, sign: int, told: list[Any]
) -> None:
    """Two trials can have the same proposal if the first one is given up."""

    def objective(trial: Any) -> float:
        return sign * (100.0 + trial.suggest_int("x", 0, 20))

    study = _study(ABCSampler(seed=3), direction=direction)
    study.optimize(objective, n_trials=1)
    trials = {"first": study.ask()}
    value = objective(trials["first"])
    for _ in _attempts():
        trial = study.ask()
        if objective(trial) == value and trial.relative_params:
            trials["second"] = trial
            break
        study.tell(trial, objective(trial))
    told.clear()
    for event in order:
        name, outcome = event.split()
        if outcome == "succeeds":
            study.tell(trials[name], value)
        else:
            study.tell(trials[name], state=optuna.trial.TrialState.FAIL)
    assert not told  # the batch still has other proposals
    study.optimize(objective, n_trials=20)
    assert told
    assert all(np.isfinite(values).all() for _, values in told)


@pytest.mark.parametrize("state", ["FAIL", "PRUNED"])
def test_late_failures_do_not_replace_a_running_trial(
    state: str, told: list[Any]
) -> None:
    """Its proposal has come again, and is the last one without a score."""

    def objective(trial: Any) -> float:
        return 100.0 + trial.suggest_int("x", 0, 20)

    study = _study()
    study.optimize(objective, n_trials=1)
    late = study.ask()
    value = objective(late)
    late.report(1e6, step=0)
    for _ in _attempts():
        trial = study.ask()
        if objective(trial) == value and trial.relative_params:
            break
        study.tell(trial, objective(trial))
    study.optimize(objective, n_trials=len(study.sampler._run.unassigned))
    assert not study.sampler._run.unassigned
    told.clear()
    study.tell(late, state=optuna.trial.TrialState[state])
    assert not told
    study.tell(trial, value)
    assert value in told[0][1]


@pytest.mark.parametrize(("has_others", "seed"), [(False, 22), (True, 2)])
def test_late_results_count_for_the_current_batch(has_others: bool, seed: int) -> None:
    """Unless there are random parameters. Then the proposal gets a trial of its own."""
    guided = []

    def objective(trial: Any) -> float:
        x = trial.suggest_int("x", 0, 20)
        if has_others:
            trial.suggest_float(f"y{x}", 0.0, 1.0)
        if trial.relative_params:
            guided.append(x)
        return 100.0 + x

    study = _study(ABCSampler(seed=seed))
    study.optimize(objective, n_trials=5 if has_others else 1)
    slow = study.ask()
    objective(slow)
    x = slow.params["x"]
    run = study.sampler._run
    batch = run.batch
    for _ in _attempts():
        study.optimize(objective, n_trials=1)
        open_proposals = [run.proposals[slot]["x"] for slot in run.unassigned]
        assert study.sampler._run is run
        if run.batch > batch and open_proposals[:1] == [x]:
            break
    assert len(open_proposals) > 1
    study.tell(slow, 100.0 + x)
    guided.clear()
    study.optimize(objective, n_trials=1)
    assert (guided == [x]) == has_others


def test_used_copies_do_not_disturb_the_original(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=1)
    pending = [study.ask() for _ in range(3)]
    values = [_suggest(trial) for trial in pending]
    _study(copy.copy(study.sampler)).optimize(_suggest, n_trials=8)
    told.clear()
    for trial, value in zip(pending, values, strict=True):
        study.tell(trial, value)
    study.optimize(_suggest, n_trials=2)
    np.testing.assert_allclose(told[0][1][:3], values)


def test_proposals_that_were_given_up_can_come_again() -> None:
    guided = []

    def objective(trial: Any) -> float:
        x = trial.suggest_int("x", 0, 5)
        if trial.relative_params:
            guided.append(x)
        return float(x)

    study = _study()
    study.optimize(objective, n_trials=1)
    objective(study.ask())  # never told
    study.optimize(objective, n_trials=30)
    assert guided.count(guided[0]) == 2  # once more, and then its score is known


def test_late_results_are_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    guided, told = [], []
    tell = Colony.tell

    def recording(self: Colony, fitnesses: Any) -> None:
        told.extend(fitnesses)
        tell(self, fitnesses)

    def objective(trial: Any) -> float:
        x = trial.suggest_int("x", 0, 20)
        if trial.relative_params:
            guided.append(x)
        return 100.0 + x

    monkeypatch.setattr(Colony, "tell", recording)
    study = _study()
    study.optimize(objective, n_trials=1)
    slow = study.ask()
    value = objective(slow)
    for _ in _attempts():
        if told:
            break
        study.optimize(objective, n_trials=1)
    assert told[0] == math.inf
    study.tell(slow, value)
    study.optimize(objective, n_trials=40)
    assert guided.count(guided[0]) == 1
    assert value in told


def test_late_results_with_random_parameters_are_not_reused() -> None:
    def objective(trial: Any) -> float:
        x = trial.suggest_int("x", 0, 20)
        return trial.suggest_float(f"y{x}", 0.0, 1.0)

    study = _study()
    study.optimize(objective, n_trials=5)
    slow = study.ask()
    value = objective(slow)
    assert set(slow.relative_params) == {"x"}
    run = study.sampler._run
    batch = run.batch
    study.optimize(objective, n_trials=20)
    assert run.batch > batch  # the slow trial was given up
    study.tell(slow, value)
    assert not run.known


def test_sampler_can_be_pickled(told: list[Any]) -> None:
    study = _study()
    study.optimize(_suggest, n_trials=15)
    study.sampler = pickle.loads(pickle.dumps(study.sampler))
    told.clear()
    study.optimize(_suggest, n_trials=100)
    _assert_scores_match(told, at_least=95)


@pytest.mark.filterwarnings("ignore:Choices for a categorical")
def test_samplers_can_be_pickled_after_any_study() -> None:
    study = _study()
    choices = [lambda: 1.0, lambda: 2.0]  # cannot be pickled
    study.optimize(lambda t: t.suggest_categorical("f", choices)(), n_trials=8)
    pickle.loads(pickle.dumps(study.sampler))


def test_the_sampler_does_not_keep_studies_alive() -> None:
    study = _study()
    study.optimize(_suggest, n_trials=8)
    sampler = study.sampler
    storage = weakref.ref(study._storage)
    del study
    gc.collect()
    assert storage() is None
    assert sampler._run is not None


@pytest.mark.filterwarnings("ignore::optuna.exceptions.ExperimentalWarning")
def test_partially_fixed_parameters() -> None:
    guided = []

    def objective(trial: Any) -> float:
        x, y = (trial.suggest_int(name, 0, 3) for name in "xy")
        guided.append(set(trial.relative_params))
        return float((x - 1) ** 2 + y)

    sampler = optuna.samplers.PartialFixedSampler({"y": 2}, ABCSampler(seed=0))
    study = _study(sampler)
    study.optimize(objective, n_trials=40)
    assert {trial.params["y"] for trial in study.trials} == {2}
    assert guided[0] == set()
    # Scores are not reused, so the four values of "x" are not used up.
    assert all(names == {"x"} for names in guided[1:])


def test_hyperband_pruner(told: list[Any]) -> None:
    guided = []

    def objective(trial: Any) -> float:
        value = _suggest(trial)
        if trial.number == 0:
            trial.suggest_float("dropped", 0.0, 1.0)
        guided.append(set(trial.relative_params))
        for step in range(9):
            trial.report(value + 9 - step, step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return value

    pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=9)
    # The pruner derives its brackets from the study name, which is random by default.
    study = _study(pruner=pruner, study_name="hyperband")
    study.optimize(objective, n_trials=100)
    # All brackets share the search space that the first two completed trials define.
    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    expected = {f"x{i}" for i in range(N_DIM)}
    assert all(names == expected for names in guided[completed[1].number + 1 :])
    _assert_scores_match(told, at_least=60, n_infeasible=None, study=study)


@pytest.mark.usefixtures("_never_give_up")
def test_hyperband_pruner_with_overlapping_trials(told: list[Any]) -> None:
    """Hyperband hides the trials of other brackets from the sampler."""

    def objective(trial: Any) -> float:
        nonlocal n_guided
        value = _suggest(trial)
        n_guided += bool(trial.relative_params)
        for step in range(9):
            time.sleep(0.001)
            trial.report(value + 9 - step, step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return value

    n_guided = 0
    pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=9)
    study = _study(pruner=pruner, study_name="hyperband")
    study.optimize(objective, n_trials=150, n_jobs=4)
    assert len(study.trials) == 150
    assert n_guided > 40
    _assert_scores_match(told, at_least=30, n_infeasible=None, study=study)


def test_multi_objective_studies_are_rejected() -> None:
    study = _study(directions=["minimize", "maximize"])
    with pytest.raises(ValueError, match="multi-objective"):
        study.optimize(lambda t: (t.suggest_float("x", 0, 1), 0.0), n_trials=1)


def _values(**options: Any) -> list[float]:
    study = _study(ABCSampler(**{"seed": 0, **options}))
    study.optimize(_suggest, n_trials=60)
    return [trial.value for trial in study.trials]


@pytest.mark.parametrize(
    "option",
    [
        {"seed": 1},
        {"pop_size": 6},
        {"limit": 1},
        {"variant": "original"},
        {"variant_params": {"C": 4.0}},
    ],
)
def test_options_reach_the_colony(option: dict[str, Any]) -> None:
    assert _values(**option) != _values()


def test_large_seeds_are_accepted() -> None:
    assert _values(seed=2**40 - 1) == _values(seed=2**40 - 1) != _values(seed=0)


def test_documented_defaults() -> None:
    assert _values(pop_size=5, variant="gabc", variant_params={"C": 1.5}) == _values()
    study = _study()
    study.optimize(lambda t: t.suggest_float("x", 0.0, 1.0), n_trials=2)
    assert study.sampler._run.colony.limit == 5


def test_any_mapping_can_hold_the_variant_params() -> None:
    options = {"C": 2.0}
    sampler = ABCSampler(variant_params=MappingProxyType(options), seed=0)
    options["C"] = 1.0  # later changes have no effect
    pickle.loads(pickle.dumps(sampler))
    _study(sampler).optimize(_suggest, n_trials=8)
    assert sampler._run.colony._params["C"] == 2.0


@pytest.mark.parametrize(
    "options",
    [
        {"pop_size": 1},
        {"limit": 0},
        {"variant": "cabc"},
        {"variant_params": {"c": 1.0}},
        {"variant_params": 3},
        {"variant_params": [("C", 1.5)]},
        {"variant_params": {"pop_size": 20}},
        {"variant_params": {"stall_evals": 5}},
        {"seed": -1},
    ],
)
def test_invalid_options_raise_immediately(options: dict[str, Any]) -> None:
    with pytest.raises(ParameterError):
        ABCSampler(**options)
