"""scikit-learn hyperparameter search driven by Artificial Bee Colony.

Requires the ``swarm-seek[sklearn]`` extra.
"""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

try:
    from sklearn.model_selection._search import BaseSearchCV
    from sklearn.utils import check_random_state
except ImportError as exc:
    _MSG = (
        "ABCSearchCV requires the optional dependency 'scikit-learn'. "
        'Install with: pip install "swarm-seek[sklearn]".'
    )
    raise ImportError(_MSG) from exc

from swarm_seek._validation import require_int
from swarm_seek.colony import Colony
from swarm_seek.errors import ParameterError
from swarm_seek.integrations._unit_cube import max_idle_batches, unit_cube_colony

# Quantile functions may leave the support at exactly 0 or 1 (``randint(1, 5).ppf(0)``
# is ``0``), so probabilities stay strictly inside. The colony visits the ends of a
# range often, so unbounded tails are cut off much earlier.
_MARGIN = 1e-12
_TAIL = 1e-3

_COLLECT = "collect"  # key of a function in unfinished results; see ``_finish``


class _FrozenSplits:
    """CV splitter that draws its splits once and then repeats them.

    ``BaseSearchCV`` calls ``split`` for every batch of candidates. A shuffling
    splitter without a fixed ``random_state`` would score each batch on different
    folds, and the colony would then select for lucky splits.
    """

    def __init__(self, cv: Any) -> None:
        self._cv = cv
        self._splits: list[Any] | None = None

    def split(self, *args: Any, **kwargs: Any) -> Any:
        if self._splits is None:
            self._splits = list(self._cv.split(*args, **kwargs))
        return iter(self._splits)


@dataclass(frozen=True)
class _Quantiles:
    """Decodes ``u`` in ``[0, 1]`` through a distribution's quantile function."""

    ppf: Callable[[float], Any]
    low: float
    high: float
    is_integral: bool

    @classmethod
    def of(cls, name: str, dist: Any) -> _Quantiles:
        if not math.isfinite(dist.ppf(0.5)):
            msg = f"param_distributions[{name!r}] has no finite median: {dist!r}."
            raise ParameterError(msg)
        # A frozen distribution wraps the original.
        original = getattr(dist, "dist", dist)
        # ``ppf`` always returns floats. Discrete values are integers, except in
        # ``rv_discrete(values=...)``, where they keep their type as in ``rvs``: next to
        # 0.5, a value of 1.0 is a fraction as well.
        given = getattr(original, "xk", None)
        is_integral = hasattr(original, "pmf")
        if given is not None:
            is_integral = np.issubdtype(np.asarray(given).dtype, np.integer)
        return cls(
            ppf=dist.ppf,
            low=_MARGIN if math.isfinite(dist.ppf(0.0)) else _TAIL,
            high=1.0 - (_MARGIN if math.isfinite(dist.ppf(1.0)) else _TAIL),
            is_integral=is_integral,
        )

    def decode(self, u: float) -> tuple[Any, Any]:
        """Return ``(value, hashable key)``."""
        value = self.ppf(self.low + u * (self.high - self.low))
        if isinstance(value, int | np.integer) or (
            self.is_integral and float(value).is_integer()
        ):
            return int(value), int(value)
        return float(value), float(value)


@dataclass(frozen=True)
class _Choices:
    """Decodes ``u`` in ``[0, 1]`` to an element of a sequence."""

    values: Sequence[Any] | NDArray[Any]

    def decode(self, u: float) -> tuple[Any, Any]:
        """Return ``(value, hashable key)``; values themselves may be unhashable."""
        index = min(int(u * len(self.values)), len(self.values) - 1)
        return self.values[index], index


def _finish(results: dict[str, Any]) -> None:
    """Complete ``results``, which scikit-learn already holds, in place."""
    collect = results.pop(_COLLECT)
    results.clear()
    results.update(collect())


def _is_constant(decoder: _Quantiles | _Choices) -> bool:
    return bool(decoder.decode(0.0)[1] == decoder.decode(1.0)[1])


def _decoders(param_distributions: Any) -> dict[str, _Quantiles | _Choices]:
    if not isinstance(param_distributions, Mapping) or not param_distributions:
        msg = (
            "param_distributions must be a non-empty dict of parameter names to "
            f"scipy.stats distributions or lists; got {param_distributions!r}."
        )
        raise ParameterError(msg)
    decoders: dict[str, _Quantiles | _Choices] = {}
    for name, dist in param_distributions.items():
        if hasattr(dist, "ppf"):
            decoders[name] = _Quantiles.of(name, dist)
            continue
        if (
            isinstance(dist, str)
            or not isinstance(dist, Sequence | np.ndarray)
            or (isinstance(dist, np.ndarray) and dist.ndim == 0)
        ):
            msg = (
                f"param_distributions[{name!r}] must be a scipy.stats distribution "
                f"(with a 'ppf' method) or a sequence of values; got {dist!r}."
            )
            raise ParameterError(msg)
        if len(dist) == 0:
            msg = f"param_distributions[{name!r}] must not be empty."
            raise ParameterError(msg)
        decoders[name] = _Choices(dist)
    return decoders


class ABCSearchCV(BaseSearchCV):
    """Hyperparameter search with cross-validation, guided by a bee colony.

    Works like :class:`~sklearn.model_selection.RandomizedSearchCV`, except that a
    colony chooses which parameters to try next. scikit-learn runs the cross-validation
    and provides the attributes and methods of a fitted search (``best_params_``,
    ``cv_results_``, ``predict``, ...). :doc:`/integrations` lists the differences.

    Parameters
    ----------
    estimator
        Estimator to tune.
    param_distributions
        Dict of parameter names to ``scipy.stats`` distributions or sequences of
        values. Distributions are searched through their quantile function, so a
        ``loguniform`` parameter is explored on a log scale. Unbounded tails are cut
        off at the 0.1% and 99.9% quantiles. Sequences are treated as ordered; list
        numeric values in order.
    n_iter
        Number of candidates to score, at least ``pop_size``. The search ends early once
        the colony finds nothing new for a long time. In spaces with few combinations
        that can happen before all of them are scored.
    pop_size
        Number of food sources. The first ``pop_size`` candidates are random. Keep
        it small, usually between 5 and 10.
    limit
        Abandonment limit; see :class:`~swarm_seek.ABC`.
    variant
        ``"original"``, ``"gabc"``, ``"qabc"``, ``"mabc"``, or the name of a continuous
        variant that you registered. The default, gbest-guided ABC, makes better use of
        small budgets than ``"original"``.
    variant_params
        Dict of parameters of the variant, such as ``{"C": 2.0}``.
    scoring, cv, verbose, pre_dispatch, error_score, return_train_score
        As in :class:`~sklearn.model_selection.RandomizedSearchCV`.
    n_jobs
        Number of parallel jobs. Only the candidates of one batch run in parallel.
    refit
        As in :class:`~sklearn.model_selection.RandomizedSearchCV`. With multimetric
        scoring it must name the metric that guides the search.
    random_state
        Seed for the colony. It does not affect the estimator or the splitter.

    Notes
    -----
    The colony needs a few cycles of ``2 * pop_size`` candidates to learn anything. With
    about 5 candidates per parameter or fewer, random search does about as well or
    better. This is for smooth test functions; real models can need more.

    Candidates with a NaN score count as the worst possible result. If every fit
    in a batch fails, the search goes on; the batch counts toward ``n_iter`` but is
    missing from ``cv_results_``. An error is raised only if no fit succeeds at all, or
    with ``error_score="raise"``.

    Examples
    --------
    >>> from scipy.stats import loguniform
    >>> from sklearn.datasets import load_diabetes
    >>> from sklearn.linear_model import Ridge
    >>> from swarm_seek.integrations import ABCSearchCV
    >>> X, y = load_diabetes(return_X_y=True)
    >>> search = ABCSearchCV(
    ...     Ridge(), {"alpha": loguniform(1e-4, 1e2)}, n_iter=30, random_state=0
    ... )
    >>> bool(search.fit(X, y).best_score_ > 0.4)
    True
    """

    # Read by the estimator checks of older scikit-learn releases.
    _required_parameters = ("estimator", "param_distributions")

    def __init__(
        self,
        estimator: Any,
        param_distributions: Mapping[str, Any],
        *,
        n_iter: int = 50,
        pop_size: int = 5,
        limit: int | None = None,
        variant: str = "gabc",
        variant_params: Mapping[str, Any] | None = None,
        scoring: Any = None,
        n_jobs: int | None = None,
        refit: bool | str | Callable[..., int] = True,
        cv: Any = None,
        verbose: int = 0,
        pre_dispatch: int | str = "2*n_jobs",
        random_state: int | np.random.RandomState | None = None,
        error_score: float | str = np.nan,
        return_train_score: bool = False,
    ) -> None:
        super().__init__(
            estimator=estimator,
            scoring=scoring,
            n_jobs=n_jobs,
            refit=refit,
            cv=cv,
            verbose=verbose,
            pre_dispatch=pre_dispatch,
            error_score=error_score,
            return_train_score=return_train_score,
        )
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.pop_size = pop_size
        self.limit = limit
        self.variant = variant
        self.variant_params = variant_params
        self.random_state = random_state

    def _run_search(
        self,
        evaluate_candidates: Callable[..., dict[str, Any]],
        *,
        callback_ctx: Any = None,
    ) -> None:
        """Run the search, and report it to callbacks from scikit-learn 1.9 on."""
        if callback_ctx is None:
            self._search(evaluate_candidates)
            return
        search = callback_ctx.subcontext(task_name="search", max_subtasks=None)
        search.call_on_fit_task_begin(estimator=self)

        def evaluate(candidates: list[dict[str, Any]], cv: Any = None) -> Any:
            batch = search.subcontext(
                task_name="batch",
                max_subtasks=len(candidates) * self.n_splits_,
                sequential_subtasks=False,
            )
            batch.call_on_fit_task_begin(estimator=self)
            try:
                return evaluate_candidates(candidates, cv=cv, callback_ctx=batch)
            finally:  # the search may go on after a batch that failed
                batch.call_on_fit_task_end(estimator=self)

        self._search(evaluate)
        search.call_on_fit_task_end(estimator=self)

    def _search(self, evaluate_candidates: Callable[..., dict[str, Any]]) -> None:
        """Let the colony propose candidates until ``n_iter`` of them are scored."""
        if isinstance(self.scoring, Collection) and not isinstance(self.scoring, str):
            # Raise for an unusable ``refit`` before anything is fitted.
            self._score_key([f"mean_test_{name}" for name in self.scoring])
        decoders = _decoders(self.param_distributions)
        # Moves along a parameter with a single value would only repeat candidates.
        varying = {name: d for name, d in decoders.items() if not _is_constant(d)}
        template = {name: d.decode(0.0)[0] for name, d in decoders.items()}
        colony = self._make_colony(max(len(varying), 1))
        if not varying:
            _finish(evaluate_candidates([template]))
            return
        # Splitter objects may reshuffle on every call. Integers and None give
        # deterministic folds, and iterables are stored by scikit-learn.
        cv = _FrozenSplits(self.cv) if hasattr(self.cv, "split") else None
        n_iter = int(self.n_iter)
        failure: ValueError | None = None
        results: dict[str, Any] = {}  # of all batches so far
        known: dict[tuple[Any, ...], float] = {}
        n_idle, max_idle = 0, max_idle_batches(colony)

        while len(known) < n_iter and n_idle < max_idle:
            keys = []
            new: dict[tuple[Any, ...], dict[str, Any]] = {}
            for row in colony.ask():
                decoded = [
                    decoder.decode(float(u))
                    for u, decoder in zip(row, varying.values(), strict=True)
                ]
                key = tuple(item[1] for item in decoded)
                keys.append(key)
                if key not in known and len(known) + len(new) < n_iter:
                    values = (item[0] for item in decoded)
                    new[key] = template | dict(zip(varying, values, strict=True))
            n_idle = 0 if new else n_idle + 1
            if new:
                scores, batch_results, failure = self._score(
                    evaluate_candidates, list(new.values()), cv
                )
                results = batch_results or results
                known.update(zip(new, scores, strict=True))
            if len(known) < n_iter:
                colony.tell([known[key] for key in keys])
        if failure is not None and not results:
            raise failure
        _finish(results)

    def _make_colony(self, n_params: int) -> Colony:
        pop_size = require_int("pop_size", self.pop_size, minimum=2)
        n_iter = require_int("n_iter", self.n_iter, minimum=1)
        if n_iter < pop_size:
            msg = f"n_iter must be at least pop_size ({pop_size}); got {n_iter}."
            raise ParameterError(msg)
        if n_iter == pop_size:
            warnings.warn(
                "n_iter equals pop_size, so every candidate is random. Increase "
                "n_iter or lower pop_size to let the colony search.",
                UserWarning,
                stacklevel=6,  # the caller of fit(), past scikit-learn's wrapper
            )
        seed = check_random_state(self.random_state).randint(np.iinfo(np.int32).max)
        return unit_cube_colony(
            n_params,
            variant=self.variant,
            variant_params=self.variant_params,
            pop_size=pop_size,
            limit=self.limit,
            sense="maximize",
            max_evals=sys.maxsize,  # ``_search`` keeps count instead
            seed=int(seed),
        )

    def _score(
        self,
        evaluate_candidates: Callable[..., dict[str, Any]],
        candidates: list[dict[str, Any]],
        cv: _FrozenSplits | None,
    ) -> tuple[list[float], dict[str, Any], ValueError | None]:
        """Return scores for the colony, all results, and the error if every fit failed.

        In that case, there are no results.
        """
        try:
            results = evaluate_candidates(candidates, cv=cv)
        except ValueError as exc:
            # scikit-learn raises when all fits of one call fail. A batch is small, so
            # that must not end the whole search.
            if self.error_score == "raise" or "fits failed" not in str(exc):
                raise
            warnings.warn(
                f"All fits failed for {len(candidates)} candidate(s), which are left "
                f"out of cv_results_:\n{exc}",
                RuntimeWarning,
                stacklevel=6,
            )
            return [-math.inf] * len(candidates), {}, exc
        scores = np.asarray(results[self._score_key(results)], dtype=np.float64)
        latest = [
            -math.inf if math.isnan(score) else min(score, sys.float_info.max)
            for score in scores[-len(candidates) :].tolist()
        ]
        return latest, results, None

    def _format_results(
        self,
        candidate_params: list[dict[str, Any]],
        n_splits: int,
        out: list[dict[str, Any]],
        more_results: Any = None,
    ) -> dict[str, Any]:
        """Return the mean test scores, and a function that collects all results.

        scikit-learn calls this method after every batch, with all fits so far. It would
        also repeat its warning about non-finite scores after every batch.
        """
        scores = [fit["test_scores"] for fit in out]
        if not isinstance(scores[0], dict):
            scores = [{"score": score} for score in scores]
        results: dict[str, Any] = {
            f"mean_test_{name}": np.reshape(
                [fold[name] for fold in scores], (len(candidate_params), n_splits)
            ).mean(axis=1)
            for name in scores[0]
        }
        results[_COLLECT] = partial(
            super()._format_results, candidate_params, n_splits, out, more_results
        )
        return results

    def _score_key(self, results: Collection[str]) -> str:
        """Return the result that guides the search."""
        metrics = [key for key in results if key.startswith("mean_test_")]
        if f"mean_test_{self.refit}" in metrics:
            return f"mean_test_{self.refit}"
        if len(metrics) == 1:
            return metrics[0]
        msg = (
            "With multimetric scoring, refit must be the name of the metric that "
            f"guides the search; got refit={self.refit!r}."
        )
        raise ParameterError(msg)
