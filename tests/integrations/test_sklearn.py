"""Tests for ABCSearchCV (requires scikit-learn)."""

from __future__ import annotations

import inspect
import sys
import warnings
from typing import Any

import numpy as np
import pytest

pytest.importorskip("sklearn")

from scipy.stats import halfcauchy, loguniform, norm, randint, rv_discrete, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import load_iris
from sklearn.exceptions import FitFailedWarning
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    RandomizedSearchCV,
    ShuffleSplit,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.estimator_checks import check_estimator

from swarm_seek.colony import Colony
from swarm_seek.errors import ParameterError
from swarm_seek.integrations import ABCSearchCV
from swarm_seek.integrations import sklearn as sklearn_module

X, y = load_iris(return_X_y=True)


class Probe(ClassifierMixin, BaseEstimator):
    """Classifier that scores best at ``a = c = d = e = 0.7``, whatever the data."""

    def __init__(
        self,
        a: Any = 0.7,
        b: Any = None,
        c: float = 0.7,
        d: float = 0.7,
        e: float = 0.7,
        fail_above: float = np.inf,
    ) -> None:
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.fail_above = fail_above

    def fit(self, X: Any, y: Any) -> Probe:
        if self.a > self.fail_above:
            raise ValueError("cannot fit")
        self.classes_ = np.unique(y)
        return self

    def predict(self, X: Any) -> Any:
        return np.full(len(X), self.classes_[0])

    def score(self, X: Any, y: Any) -> float:
        return -sum((v - 0.7) ** 2 for v in (self.a, self.c, self.d, self.e))


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> list[list[float]]:
    """Record the scores of every batch."""
    batches: list[list[float]] = []
    tell = Colony.tell

    def recording(self: Colony, fitnesses: Any) -> None:
        batches.append(list(fitnesses))
        tell(self, fitnesses)

    monkeypatch.setattr(Colony, "tell", recording)
    return batches


def _search(distributions: Any, estimator: Any = None, **kwargs: Any) -> ABCSearchCV:
    options = {"cv": 2, "random_state": 0, **kwargs}
    return ABCSearchCV(estimator or Probe(), distributions, **options)


def _tried(search: ABCSearchCV, name: str = "a") -> list[Any]:
    return [params[name] for params in search.cv_results_["params"]]


def _best_over_seeds(distribution: Any, **kwargs: Any) -> np.ndarray:
    """Return the best value of ``a`` for each of 7 seeds."""
    options = {"n_iter": 100, "refit": False, **kwargs}
    return np.array(
        [
            _search({"a": distribution}, random_state=seed, **options)
            .fit(X, y)
            .best_params_["a"]
            for seed in range(7)
        ]
    )


def test_passes_scikit_learn_estimator_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    # If OpenBLAS does not know the processor, a helper of scikit-learn 1.3 fails for
    # every estimator, even its own. Newer versions no longer look at OpenBLAS.
    monkeypatch.setattr(
        "sklearn.utils._testing.threadpool_info", lambda: [], raising=False
    )
    search = ABCSearchCV(SVC(), {"C": loguniform(1e-2, 1e2)}, n_iter=6, cv=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_estimator(search)


def test_constructor_stores_every_option() -> None:
    options = {name: object() for name in inspect.signature(ABCSearchCV).parameters}
    assert ABCSearchCV(**options).get_params(deep=False) == options
    ours, theirs = (
        {name: p.default for name, p in inspect.signature(search).parameters.items()}
        for search in (ABCSearchCV, RandomizedSearchCV)
    )
    shared = (ours.keys() & theirs.keys()) - {"n_iter", "error_score"}
    assert len(shared) > 8
    assert {k: ours[k] for k in shared} == {k: theirs[k] for k in shared}


def test_documented_defaults() -> None:
    options = {"n_iter": 50, "pop_size": 5, "limit": None, "variant": "gabc"}
    options["variant_params"] = None
    params = ABCSearchCV(Probe(), {}).get_params(deep=False)
    assert {name: params[name] for name in options} == options


def test_n_iter_is_the_number_of_distinct_candidates() -> None:
    space = {"a": np.linspace(0, 1, 6), "c": np.linspace(0, 1, 6), "d": randint(0, 9)}
    for n_iter in (6, 23, 60):
        search = _search(space, n_iter=n_iter).fit(X, y)
        tried = {tuple(params.values()) for params in search.cv_results_["params"]}
        assert len(tried) == len(search.cv_results_["params"]) == n_iter


def test_known_scores_are_reused(told: list[list[float]]) -> None:
    values = np.linspace(0, 1, 5).tolist()
    search = _search({"a": values, "c": values}, n_iter=25).fit(X, y)
    n_scored = len(search.cv_results_["params"])
    assert n_scored > 20
    assert sum(map(len, told)) > 2 * n_scored
    scores = set(search.cv_results_["mean_test_score"])
    assert {score for batch in told for score in batch} <= scores


def test_small_grids_are_covered() -> None:
    """``RandomizedSearchCV`` finds the best combination of a grid of this size."""
    values = [0.1, 0.4, 0.7, 1.0]
    for seed in range(5):
        search = _search(dict.fromkeys("acd", values), n_iter=64, random_state=seed)
        assert search.fit(X, y).best_params_ == {"a": 0.7, "c": 0.7, "d": 0.7}
        assert len(_tried(search)) > 45  # it ends early if repeats pile up


def test_search_ends_when_nothing_is_left() -> None:
    grid = _search({"a": [0.1, 0.2, 0.3], "b": ["x", "y"]}, n_iter=500).fit(X, y)
    assert len(_tried(grid)) == 6
    integers = _search({"a": randint(0, 4)}, n_iter=500).fit(X, y)
    assert sorted(_tried(integers)) == [0, 1, 2, 3]


def test_best_result_is_the_highest_score_tried() -> None:
    search = _search({"a": uniform(0, 1)}, n_iter=60).fit(X, y)
    tried = np.array(_tried(search))
    scores = -((tried - 0.7) ** 2)
    np.testing.assert_allclose(search.cv_results_["mean_test_score"], scores)
    assert search.best_index_ == np.argmax(scores)
    assert search.best_params_ == {"a": tried[np.argmax(scores)]}
    assert search.best_score_ == pytest.approx(scores.max())
    assert search.best_estimator_.a == search.best_params_["a"]


def test_search_beats_random_search() -> None:
    def gap(search: Any) -> float:
        return -float(search.fit(X, y).best_score_)

    space = dict.fromkeys("acde", uniform(0, 1))
    abc = [gap(_search(space, n_iter=200, random_state=s)) for s in range(5)]
    random = [
        gap(RandomizedSearchCV(Probe(), space, n_iter=200, cv=2, random_state=s))
        for s in range(5)
    ]
    assert np.median(abc) < np.median(random) / 5


@pytest.mark.parametrize(
    ("distribution", "low", "high"),
    [
        (uniform(2, 8), 2.0, 10.0),
        (uniform(loc=2, scale=8), 2.0, 10.0),
        (loguniform(1e-4, 1e2), 1e-4, 1e2),
    ],
)
def test_continuous_distributions_cover_their_support(
    distribution: Any, low: float, high: float
) -> None:
    search = _search({"b": distribution}, n_iter=101, pop_size=100).fit(X, y)
    tried = np.array(_tried(search, "b"))
    assert low <= tried.min()
    assert tried.max() <= high
    np.testing.assert_allclose(np.median(distribution.cdf(tried)), 0.5, atol=0.25)


def test_ends_of_distributions() -> None:
    def ends(distribution: Any) -> list[float]:
        quantiles = sklearn_module._Quantiles.of("a", distribution)
        return [quantiles.decode(u)[0] for u in (0.0, 1.0)]

    np.testing.assert_allclose(ends(uniform(0, 1)), [0.0, 1.0], atol=1e-9)
    # Only the unbounded side is cut off, at the 99.9% quantile.
    low, high = ends(halfcauchy())
    assert 0.0 <= low < 1e-9
    assert high == pytest.approx(halfcauchy.ppf(0.999))
    np.testing.assert_allclose(ends(norm()), norm.ppf([0.001, 0.999]))


def test_sequences_are_covered_evenly() -> None:
    choices = sklearn_module._Choices(["a", "b", "c", "d"])
    drawn = [choices.decode(u)[0] for u in np.linspace(0.0, 1.0, 401).tolist()]
    assert [drawn.count(value) for value in "abcd"] == [100, 100, 100, 101]


def test_types_of_decoded_values() -> None:
    class Custom:
        def ppf(self, q: float) -> int:
            return int(q * 10)

    for distribution, kind in (
        (Custom(), int),
        (randint(0, 9), int),
        (randint(0, 9, loc=0.5), float),
        (uniform(1e9, 1e-9), float),  # every value is a whole number
    ):
        quantiles = sklearn_module._Quantiles.of("a", distribution)
        assert {type(v) for v in quantiles.decode(0.5)} == {kind}


def test_unbounded_and_discrete_distributions() -> None:
    space = {"a": norm(5, 2), "b": randint(1, 5)}
    search = _search(space, n_iter=60, pop_size=40).fit(X, y)
    assert np.all(np.isfinite(_tried(search)))
    assert {type(value) for value in _tried(search, "b")} == {int}
    assert set(_tried(search, "b")) == {1, 2, 3, 4}


def test_unbounded_tails_are_cut_off() -> None:
    high = _best_over_seeds(halfcauchy(), scoring=lambda est, X, y: est.a)
    assert high.max() == pytest.approx(halfcauchy.ppf(0.999))
    low = _best_over_seeds(norm(), scoring=lambda est, X, y: -est.a)
    assert low.min() == pytest.approx(norm.ppf(0.001))


@pytest.mark.parametrize("values", [[0.25, 0.5, 1.0], [1, 2, 4], [1.0, 2.0, 4.0]])
@pytest.mark.parametrize("frozen", [True, False])
def test_discrete_distributions_keep_the_type_of_their_values(
    values: list[Any], frozen: bool
) -> None:
    """For scikit-learn, ``max_samples=1.0`` means all samples, and 1 a single one."""
    distribution = rv_discrete(values=(values, [0.3, 0.4, 0.3]))
    distribution = distribution() if frozen else distribution
    search = _search({"b": distribution}, n_iter=40, pop_size=30).fit(X, y)
    tried = _tried(search, "b")
    assert sorted(tried) == values
    assert {type(value) for value in tried} == {type(values[0])}


def test_infinite_scores_do_not_end_the_search(told: list[list[float]]) -> None:
    def scorer(est: Any, X: Any, y: Any) -> float:
        return np.inf if est.a > 0.5 else est.a

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search = _search({"a": uniform(0, 1)}, scoring=scorer).fit(X, y)
    assert len(_tried(search)) > search.pop_size
    assert search.best_params_["a"] > 0.5
    assert max(told[0]) == sys.float_info.max  # the highest score, not a failure


def test_sequences_are_searched_without_repeating_work() -> None:
    values = ["x", None, ("t", 1)]
    search = _search({"b": values, "a": np.array([0.5, 0.7])}, n_iter=200).fit(X, y)
    tried = [repr(params) for params in search.cv_results_["params"]]
    assert len(set(tried)) == len(tried) == 6
    assert {repr(value) for value in _tried(search, "b")} <= set(map(repr, values))
    assert search.best_params_["a"] == 0.7


def test_parameters_with_one_value_use_no_budget() -> None:
    space = {"b": ["x"], "a": uniform(0, 1), "fail_above": randint(2, 3)}
    search = _search(space, n_iter=60).fit(X, y)
    alone = _search({"a": uniform(0, 1)}, n_iter=60).fit(X, y)
    assert _tried(search) == _tried(alone)
    assert all(list(params) == list(space) for params in search.cv_results_["params"])
    assert set(_tried(search, "b")) == {"x"}
    assert set(_tried(search, "fail_above")) == {2}


def test_search_with_nothing_to_vary() -> None:
    search = _search({"a": [0.4], "b": ["x"]}).fit(X, y)
    assert search.cv_results_["params"] == [{"a": 0.4, "b": "x"}]
    assert search.best_estimator_.a == 0.4


def test_failing_fits_do_not_end_the_search(told: list[list[float]]) -> None:
    estimator = Probe(fail_above=0.6)
    space = {"a": uniform(0, 1)}
    options = {"n_iter": 80, "pop_size": 10}  # the first batch is surely mixed
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # non-finite scores
        with pytest.warns(FitFailedWarning):
            search = _search(space, estimator, **options).fit(X, y)
    assert search.best_params_["a"] <= 0.6
    scores = search.cv_results_["mean_test_score"]
    assert np.isnan(scores).any()
    assert search.best_score_ == np.nanmax(scores)
    # Real scores are negative, so a failure never looks better than one of them.
    assert all(score < 0.0 for batch in told for score in batch)
    assert any(-np.inf in batch and max(batch) > -np.inf for batch in told)
    with pytest.raises(ValueError, match="cannot fit"):
        _search(space, estimator, error_score="raise", **options).fit(X, y)


def test_batches_of_failures_are_skipped(told: list[list[float]]) -> None:
    n_fits = 0

    class FailsAfterFirstBatch(Probe):
        def fit(self, X: Any, y: Any) -> Any:
            nonlocal n_fits
            n_fits += 1
            if n_fits > 8:  # 4 candidates times 2 folds
                raise ValueError("cannot fit: all inner fits failed")
            return super().fit(X, y)

    space = dict.fromkeys("acde", uniform(0, 1))
    options = {"n_iter": 20, "pop_size": 4, "refit": False}
    with pytest.warns(RuntimeWarning, match="All fits failed for") as record:
        search = _search(space, FailsAfterFirstBatch(), **options).fit(X, y)
    assert len(search.cv_results_["params"]) == 4
    assert n_fits > 8 + 2 * 8  # the search went on for several batches
    assert np.isfinite(told[0]).all()
    assert all(score == -np.inf for scores in told[1:] for score in scores)
    assert {warning.filename for warning in record} == {__file__}
    n_fits = 0
    with pytest.raises(ValueError, match="all inner fits failed"):
        _search(space, FailsAfterFirstBatch(), error_score="raise", **options).fit(X, y)


def test_other_errors_in_later_batches_end_the_search() -> None:
    n_scored = 0

    def scorer(est: Any, X: Any, y: Any) -> Any:
        nonlocal n_scored
        n_scored += 1
        return est.a if n_scored <= 10 else "bad"  # 5 candidates times 2 folds

    with pytest.raises(ValueError, match="scoring must return a number"):
        _search({"a": uniform(0, 1)}, scoring=scorer).fit(X, y)
    assert n_scored > 10


def test_failure_of_the_first_batch_does_not_end_the_search() -> None:
    n_fits = 0

    class FailsAtFirst(Probe):
        def fit(self, X: Any, y: Any) -> Any:
            nonlocal n_fits
            n_fits += 1
            if n_fits <= 10:  # 5 candidates times 2 folds
                raise ValueError("cannot fit")
            return super().fit(X, y)

    with pytest.warns(RuntimeWarning, match="All fits failed for 5"):
        search = _search({"a": uniform(0, 1)}, FailsAtFirst(), n_iter=30).fit(X, y)
    assert len(_tried(search)) == 25


def test_search_without_any_success_is_an_error() -> None:
    with (
        pytest.warns(RuntimeWarning, match="All fits failed"),
        pytest.raises(ValueError, match="fits failed"),
    ):
        _search({"a": uniform(0, 1)}, Probe(fail_above=-1.0)).fit(X, y)


def test_discrete_searches_wait_for_scouts() -> None:
    values = np.linspace(0.0, 1.0, 4).tolist()
    space = dict.fromkeys("acde", values)
    search = _search(space, n_iter=200, limit=200).fit(X, y)
    assert len(_tried(search)) > 100


def test_candidates_share_the_same_folds() -> None:
    folds = set()

    class Recording(ShuffleSplit):
        def split(self, *args: Any, **kwargs: Any) -> Any:
            for train, test in super().split(*args, **kwargs):
                folds.add(tuple(test))
                yield train, test

    _search({"a": uniform(0, 1)}, cv=Recording(n_splits=2), n_iter=30).fit(X, y)
    assert len(folds) == 2


def test_a_search_can_be_fitted_again_on_other_data() -> None:
    cv = KFold(2, shuffle=True, random_state=0)
    search = _search({"C": loguniform(0.1, 10)}, SVC(), cv=cv, n_iter=8)
    search.fit(X, y).fit(X[::5], y[::5])  # the old folds would be out of range
    assert search.n_splits_ == 2


def test_the_colony_learns_from_the_mean_over_all_folds(
    told: list[list[float]],
) -> None:
    def scoring(probe: Probe, data: Any, labels: Any) -> float:
        return probe.score(data, labels) * float(data.mean())

    results = _search({"a": uniform(0, 1)}, scoring=scoring).fit(X, y).cv_results_
    assert not np.allclose(results["split0_test_score"], results["split1_test_score"])
    assert set(np.concatenate(told)) <= set(results["mean_test_score"])


@pytest.mark.parametrize(
    "cv", [None, 3, KFold(3), StratifiedKFold(3, shuffle=True), "splits"]
)
def test_cv_options(cv: Any) -> None:
    cv = KFold(3).split(X) if cv == "splits" else cv
    search = _search({"a": uniform(0, 1)}, cv=cv, n_iter=10).fit(X, y)
    assert search.n_splits_ == (5 if cv is None else 3)


def test_groups_and_fit_parameters_are_forwarded() -> None:
    search = _search({"C": loguniform(0.1, 10)}, SVC(), n_iter=6, cv=GroupKFold(3))
    search.fit(X, y, groups=np.arange(150) % 5, sample_weight=np.ones(150))
    assert search.score(X, y) > 0.9


def test_works_as_a_nested_estimator_in_a_pipeline_search() -> None:
    pipeline = make_pipeline(StandardScaler(), SVC())
    space = {"svc__C": loguniform(0.1, 10), "svc__kernel": ["linear", "rbf"]}
    search = _search(space, pipeline, n_iter=8)
    assert cross_val_score(clone(search), X, y, cv=2).mean() > 0.85


def test_sequences_can_be_ranges_or_hold_tuples_of_equal_length() -> None:
    pairs = [(1, 1), (1, 2), (2, 2)]
    search = _search({"b": pairs, "a": range(3)}, n_iter=40).fit(X, y)
    assert set(_tried(search, "b")) == set(pairs)
    assert set(_tried(search, "a")) == {0, 1, 2}


def test_values_may_be_unhashable() -> None:
    values = [{0: 1.0}, {0: 2.0}, None]
    search = _search({"b": values, "a": uniform(0, 1)}, n_iter=20).fit(X, y)
    assert len(_tried(search)) == 20
    assert all(value in values for value in _tried(search, "b"))


def test_estimators_given_as_values_are_not_modified() -> None:
    inner = SVC()
    pipeline = make_pipeline(StandardScaler(), SVC())
    _search({"svc": [inner], "svc__C": uniform(5, 5)}, pipeline, n_iter=6).fit(X, y)
    assert inner.C == 1.0
    assert not hasattr(inner, "support_")


@pytest.mark.parametrize(
    "options",
    [
        {"scoring": "accuracy"},
        {"scoring": ["f1_macro", "accuracy"], "refit": "accuracy"},
    ],
)
def test_scoring_by_name(options: dict[str, Any]) -> None:
    search = _search({"C": loguniform(0.01, 100)}, SVC(), n_iter=15, **options)
    search.fit(X, y)
    name = "accuracy" if "refit" in options else "score"
    scores = search.cv_results_[f"mean_test_{name}"]
    assert search.best_score_ == scores.max() > 0.9


def _nan_above(probe: Probe, data: Any, labels: Any) -> float:
    return np.nan if probe.a > 0.6 else probe.score(data, labels)


@pytest.mark.parametrize("distribution", [uniform(0, 1), [0.9]])
def test_non_finite_scores_are_reported_once(distribution: Any) -> None:
    """scikit-learn would warn about all scores so far after every batch."""
    options = {"scoring": _nan_above, "return_train_score": True}
    search = _search({"a": distribution}, **options)
    with pytest.warns(UserWarning, match="scores are non-finite") as record:
        search.fit(X, y)
    for warning, kind in zip(record, ("test", "train"), strict=True):
        assert f"the {kind} scores" in str(warning.message)
    n_failed = np.isnan(search.cv_results_["mean_test_score"]).sum()
    assert str(record[0].message).count("nan") == n_failed > 0


def test_warnings_of_a_nested_search_are_kept() -> None:
    inner = GridSearchCV(Probe(), {"a": [0.5, 0.9]}, cv=2, scoring=_nan_above)
    search = _search({"estimator__c": uniform(0, 1)}, inner, n_iter=6)
    with pytest.warns(UserWarning, match="scores are non-finite") as record:
        search.fit(X, y)
    assert len(record) == 6 * 2 + 1  # one per fold, and one for the final fit


@pytest.mark.parametrize(
    "scoring",
    [
        _nan_above,
        {"score": _nan_above, "a": lambda est, X, y: est.a},
        lambda est, X, y: {"score": _nan_above(est, X, y), "a": est.a},
    ],
)
def test_results_match_a_grid_search_over_the_same_candidates(scoring: Any) -> None:
    options = {"scoring": scoring, "refit": "score", "return_train_score": True}
    space = {"a": uniform(0, 1), "b": ["x", None], "c": randint(0, 3), "d": [0.7]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # non-finite scores
        ours = _search(space, n_iter=23, **options).fit(X, y)
        candidates = [
            {name: [value] for name, value in params.items()}
            for params in ours.cv_results_["params"]
        ]
        theirs = GridSearchCV(Probe(), candidates, cv=2, **options).fit(X, y)
    assert type(ours.cv_results_) is dict
    assert list(ours.cv_results_) == list(theirs.cv_results_)
    for name, expected in theirs.cv_results_.items():
        if "_time" not in name:
            np.testing.assert_array_equal(ours.cv_results_[name], expected)
    assert ours.best_index_ == theirs.best_index_
    assert ours.best_score_ == theirs.best_score_


def test_multimetric_scoring_is_guided_by_refit() -> None:
    # A metric may be called "score", like the only metric of a normal search.
    scoring = {"score": lambda est, X, y: -est.a, "up": lambda est, X, y: est.a}
    space = {"a": uniform(0, 1)}

    def late_candidates(**options: Any) -> float:
        """Return where the search ends up, as a median over seeds."""
        ends = []
        for seed in range(7):
            search = _search(space, n_iter=100, random_state=seed, **options)
            ends.append(np.mean(_tried(search.fit(X, y))[-20:]))
        return float(np.median(ends))

    assert late_candidates(scoring=scoring, refit="up") > 0.6
    assert late_candidates(scoring=scoring, refit="score") < 0.4
    assert late_candidates(scoring={"up": scoring["up"]}, refit=False) > 0.6
    # With a single metric, any true value means the same.
    assert late_candidates(scoring=scoring["up"], refit="up") > 0.6
    # Raised before anything is fitted; the estimator would fail with another error.
    broken = Probe(fail_above=-1.0)
    with pytest.raises(ParameterError, match="refit must be the name of the metric"):
        _search(space, broken, scoring=scoring, refit=False).fit(X, y)


def test_metrics_of_a_callable_need_a_refit_name() -> None:
    def scorer(est: Any, X: Any, y: Any) -> dict[str, float]:
        return {"score": -est.a, "up": est.a}

    space = {"a": uniform(0, 1)}
    with pytest.raises(ParameterError, match="refit must be the name of the metric"):
        _search(space, scoring=scorer, refit=False).fit(X, y)
    assert _search(space, scoring=scorer, refit="up").fit(X, y).best_params_["a"] > 0.6


def test_callbacks_see_the_search() -> None:
    callback = pytest.importorskip("sklearn.callback", reason="needs 1.9")
    events: list[str] = []

    class Recorder(callback.FitCallback):
        def on_fit_task_begin(self, estimator: Any, context: Any, **_: Any) -> None:
            events.append(f"begin {context.task_name}")

        def on_fit_task_end(self, estimator: Any, context: Any, **_: Any) -> None:
            events.append(f"end {context.task_name}")

    search = _search({"a": uniform(0, 1)}, Probe(fail_above=0.9), n_iter=12)
    search.set_callbacks(Recorder())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y)
    assert events.count("begin candidate-split-evaluation") == 24
    for task in ("search", "batch"):
        n = events.count(f"begin {task}")
        assert n == events.count(f"end {task}") == (1 if task == "search" else 3)

    events.clear()
    search.set_params(estimator__fail_above=-1.0)
    with warnings.catch_warnings(), pytest.raises(ValueError, match="fits failed"):
        warnings.simplefilter("ignore")
        search.fit(X, y)
    # Batches in which every fit fails end as well, because the search goes on.
    assert events.count("begin batch") == events.count("end batch") > 1


def test_random_state_can_be_a_numpy_random_state() -> None:
    space = {"a": uniform(0, 1)}
    first, second, other = (
        _tried(_search(space, random_state=np.random.RandomState(s)).fit(X, y))
        for s in (3, 3, 4)
    )
    assert first == second != other


def test_unseeded_searches_differ() -> None:
    first, second = (
        _tried(_search({"a": uniform(0, 1)}, n_iter=6, random_state=None).fit(X, y))
        for _ in range(2)
    )
    assert first != second


def test_train_scores_and_a_callable_refit() -> None:
    def second_best(results: dict[str, Any]) -> int:
        return int(np.argsort(results["mean_test_score"])[-2])

    search = _search(
        {"a": uniform(0, 1)}, n_iter=20, refit=second_best, return_train_score=True
    ).fit(X, y)
    assert len(search.cv_results_["mean_train_score"]) == 20
    assert search.best_index_ == second_best(search.cv_results_)
    assert search.best_estimator_.a == _tried(search)[search.best_index_]


def test_parallel_search_gives_the_same_result() -> None:
    space = {"C": loguniform(0.01, 100)}
    serial, parallel = (
        _tried(_search(space, SVC(), n_iter=15, n_jobs=n_jobs).fit(X, y), "C")
        for n_jobs in (None, 2)
    )
    assert serial == parallel


@pytest.mark.parametrize(
    "option",
    [
        {"random_state": 1},
        {"pop_size": 6},
        {"limit": 1},
        {"variant": "original"},
        {"variant_params": {"C": 4.0}},
    ],
)
def test_options_reach_the_colony(option: dict[str, Any]) -> None:
    space = {"a": uniform(0, 1)}
    default, again, changed = (
        _tried(_search(space, **kwargs).fit(X, y)) for kwargs in ({}, {}, option)
    )
    assert default == again
    assert default != changed


@pytest.mark.parametrize("wrong", ["c", "pop_size", "stall_evals"])
def test_unknown_variant_parameters(wrong: str) -> None:
    with pytest.raises(ParameterError, match=f"Unknown parameter.*'{wrong}'"):
        _search({"a": uniform(0, 1)}, variant_params={wrong: 4}).fit(X, y)


def test_default_settings_go_beyond_the_random_population() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        search = _search({"a": uniform(0, 1)}).fit(X, y)
        _search({"a": uniform(0, 1)}, n_iter=9, pop_size=8).fit(X, y)
    assert search.n_iter == 50
    assert len(_tried(search)) == 50
    with pytest.warns(UserWarning, match="every candidate is random") as record:
        _search({"a": uniform(0, 1)}, n_iter=8, pop_size=8).fit(X, y)
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    ("distributions", "match"),
    [
        ({}, "non-empty dict"),
        ([{"a": [1]}], "non-empty dict"),
        ({"a": []}, "must not be empty"),
        ({"a": "abc"}, "scipy.stats distribution"),
        ({"a": 3.0}, "scipy.stats distribution"),
        ({"a": np.array(3.0)}, "scipy.stats distribution"),
        ({"a": uniform(5, 0)}, "no finite median"),
    ],
)
def test_invalid_distributions(distributions: Any, match: str) -> None:
    with pytest.raises(ParameterError, match=match):
        _search(distributions).fit(X, y)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"n_iter": 1}, "n_iter must be at least pop_size"),
        ({"n_iter": 5, "pop_size": 6}, "n_iter must be at least pop_size"),
        ({"n_iter": None}, "n_iter must be an integer"),
        ({"pop_size": 1}, "pop_size must be >= 2"),
        ({"limit": 0}, "limit must be >= 1"),
        ({"variant": "cabc"}, "only searches permutations"),
        ({"variant_params": [1]}, "variant_params must be a dict"),
    ],
)
def test_invalid_options(options: dict[str, Any], match: str) -> None:
    with pytest.raises(ParameterError, match=match):
        _search({"a": uniform(0, 1)}, **options).fit(X, y)
