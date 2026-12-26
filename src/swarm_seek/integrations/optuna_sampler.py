"""Optuna sampler driven by Artificial Bee Colony.

Requires the ``swarm-seek[optuna]`` extra.
"""

from __future__ import annotations

import math
import os
import statistics
import sys
import threading
import weakref
import zlib
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    from optuna.distributions import (
        BaseDistribution,
        CategoricalDistribution,
        FloatDistribution,
        IntDistribution,
    )
    from optuna.samplers import BaseSampler, RandomSampler
    from optuna.search_space import IntersectionSearchSpace
    from optuna.trial import FrozenTrial, TrialState
except ImportError as exc:
    _MSG = (
        "ABCSampler requires the optional dependency 'optuna' (3.2 or newer). "
        'Install with: pip install "swarm-seek[optuna]".'
    )
    raise ImportError(_MSG) from exc

from swarm_seek._validation import require_int
from swarm_seek.colony import Colony
from swarm_seek.integrations._unit_cube import max_idle_batches, unit_cube_colony

if TYPE_CHECKING:
    from optuna.study import Study

    from swarm_seek.types import FloatArray


def _decode(u: float, dist: BaseDistribution) -> Any:
    """Map ``u`` in ``[0, 1]`` to a value of ``dist``.

    Distributions with ``log=True`` are linear in the logarithm. In the others, every
    grid point, if there is a grid, covers an equally wide share of ``[0, 1]``.
    """
    if isinstance(dist, CategoricalDistribution):
        return dist.choices[min(int(u * len(dist.choices)), len(dist.choices) - 1)]
    if not isinstance(dist, FloatDistribution | IntDistribution):
        msg = f"ABCSampler does not support {type(dist).__name__}."
        raise NotImplementedError(msg)
    is_int = isinstance(dist, IntDistribution)
    value: float
    if dist.log:
        pad = 0.5 if is_int else 0.0
        low, high = math.log(dist.low - pad), math.log(dist.high + pad)
        value = math.exp(low + u * (high - low))
        value = round(value) if is_int else value
    elif dist.step is not None:
        n_points = round((dist.high - dist.low) / dist.step) + 1
        value = dist.low + min(int(u * n_points), n_points - 1) * dist.step
    else:
        value = dist.low + u * (dist.high - dist.low)
    return min(max(value, dist.low), dist.high)


# Trials that have to finish before missing scores are given up, for each trial that ran
# at the same time. One trial may thus take about five times as long as the others. More
# patience costs guided trials when some never finish; less would give up more good
# trials that only look slow next to pruned ones.
_PATIENCE = 5


@dataclass
class _Run:
    """One colony, tied to one search space of the current study."""

    search_space: dict[str, BaseDistribution]
    colony: Colony
    minimize: bool
    known: dict[tuple[Any, ...], float] = field(default_factory=dict)
    has_others: bool = False  # whether trials have parameters outside the search space
    batch: int = 0
    proposals: list[dict[str, Any]] = field(default_factory=list)
    keys: list[tuple[Any, ...]] = field(default_factory=list)
    scores: list[float | None] = field(default_factory=list)
    unassigned: deque[int] = field(default_factory=deque)
    running: list[int] = field(default_factory=list)  # trials, at the last check
    n_finished: int = 0  # of those trials, while the colony waited
    n_started: int = 0  # trials that started while those ran, in total
    used_up: bool = False

    @property
    def is_waiting(self) -> bool:
        """Whether all proposals are assigned, but not all of them have a score."""
        return None in self.scores and not self.unassigned

    def next_slot(self, trials: list[FrozenTrial]) -> int | None:
        """Return the slot for the next trial, or ``None`` to sample it at random.

        That is the case while the colony waits for scores, and for good once it finds
        nothing new. ``trials`` are all trials of the study. They only matter while
        waiting.
        """
        if self.is_waiting:
            self._give_up_lost_trials(trials)
        if None not in self.scores and not self.used_up:
            self._start_batch()
        return self.unassigned.popleft() if self.unassigned else None

    def _give_up_lost_trials(self, trials: list[FrozenTrial]) -> None:
        """Count proposals as infeasible if their trials seem to never finish.

        That happens when a process stops, or after ``study.ask`` without
        ``study.tell``. Such trials look as if they were running, so the number of
        parallel trials has to be estimated: while a trial runs, about as many others
        start as run at the same time.

        This runs whenever a trial of this process needs a proposal. The estimate is too
        high if many trials come and go in between, such as queued ones or those of
        faster processes. Then it only takes longer.
        """
        for number in self.running:
            if trials[number].state.is_finished():
                self.n_finished += 1
                self.n_started += len(trials) - 1 - number
        self.running = [t.number for t in trials if t.state == TrialState.RUNNING]
        # That is, n_finished < _PATIENCE * (n_started / n_finished).
        if self.n_finished**2 < _PATIENCE * max(self.n_started, 1):
            return
        for slot in self._missing(self.scores):
            # Not remembered, because it may still be a good one.
            self.record(self.keys[slot], math.inf if self.minimize else -math.inf)

    def record(self, key: tuple[Any, ...], score: float) -> None:
        """Store the score of a proposal in the current batch.

        Once all scores are there, the colony gets them.
        """
        score = self.known.get(key, score)  # another trial may have been better
        # In one statement, so that an interrupt leaves a consistent batch.
        self.scores, self.unassigned = (
            [
                score if k == key else s
                for k, s in zip(self.keys, self.scores, strict=True)
            ],
            deque(slot for slot in self.unassigned if self.keys[slot] != key),
        )
        self._tell_if_complete()

    def remember(self, key: tuple[Any, ...], score: float) -> None:
        """Keep the best score of a proposal, of which several trials may finish."""
        best = min if self.minimize else max
        self.known[key] = best(score, self.known.get(key, score))

    def _start_batch(self) -> None:
        """Ask the colony for proposals until there is one without a known score."""
        for _ in range(max_idle_batches(self.colony)):
            # An interrupt may have left a batch that the colony still waits for.
            rows = self.colony.pending
            rows = self.colony.ask() if rows is None else rows
            self.proposals = [self._to_params(row) for row in rows]
            self.keys = [self._key(proposal) for proposal in self.proposals]
            scores = [self.known.get(key) for key in self.keys]
            unassigned = deque(self._missing(scores))
            self.running, self.n_finished, self.n_started = [], 0, 0
            # In one statement, so that an interrupt leaves a consistent batch.
            self.scores, self.unassigned, self.batch = (
                scores,
                unassigned,
                self.batch + 1,
            )
            if not self._tell_if_complete():
                return
        self.used_up = True  # or mostly so; random trials may find the rest

    def _tell_if_complete(self) -> bool:
        scores = [s for s in self.scores if s is not None]
        complete = len(scores) == len(self.scores)
        if complete:
            self.colony.tell(scores)
        return complete

    def _missing(self, scores: list[float | None]) -> list[int]:
        """Return one slot for every distinct proposal without a score."""
        slots = {
            key: slot
            for slot, (key, score) in enumerate(zip(self.keys, scores, strict=True))
            if score is None
        }
        return list(slots.values())

    def _to_params(self, row: FloatArray) -> dict[str, Any]:
        return {
            name: _decode(float(u), dist)
            for u, (name, dist) in zip(row, self.search_space.items(), strict=True)
        }

    def _key(self, params: Mapping[str, Any]) -> tuple[Any, ...]:
        """Return a hashable form of ``params``, whose values may be unhashable."""
        return tuple(
            dist.to_internal_repr(params[name])
            for name, dist in self.search_space.items()
        )


@dataclass(frozen=True)
class _Assignment:
    """The proposal that a trial got from the current run."""

    batch: int
    key: tuple[Any, ...]


def _is_feasible(trial: FrozenTrial) -> bool:
    # ``Trial.set_constraint`` is new in Optuna 5. Positive values are violations.
    constraints: dict[str, float] = getattr(trial, "constraints", {})
    return all(value <= 0.0 for value in constraints.values())


def _final_values(study: Study) -> list[float]:
    """Return the finite values of all completed, feasible trials."""
    trials = _whole_study(study).get_trials(
        deepcopy=False, states=(TrialState.COMPLETE,)
    )
    values = [trial.values[0] for trial in trials if _is_feasible(trial)]
    return [value for value in values if math.isfinite(value)]


def _median(values: list[float]) -> float:
    """Return the median. For an even number, adding two values could overflow."""
    return 2.0 * statistics.median(value / 2.0 for value in values)


def _whole_study(study: Study) -> Study:
    """Return the study itself, not the view that ``HyperbandPruner`` gives a sampler.

    That view hides the trials of other brackets.
    """
    whole: Study = getattr(study, "_study", study)
    return whole


class ABCSampler(BaseSampler):
    """Optuna sampler that proposes trials with an Artificial Bee Colony.

    Supports float, integer (both with ``step`` and ``log``), and categorical
    parameters of single-objective studies. Categories are treated as ordered, so
    list them in a meaningful order where there is one.

    Parameters
    ----------
    pop_size
        Number of food sources. The first ``pop_size`` proposals are random. Keep it
        small, usually between 5 and 10.
    limit
        Abandonment limit; see :class:`~swarm_seek.ABC`.
    variant
        ``"original"``, ``"gabc"``, ``"qabc"``, ``"mabc"``, or the name of a continuous
        variant that you registered. The default, gbest-guided ABC, makes better use of
        small budgets than ``"original"``.
    variant_params
        Dict of parameters of the variant, such as ``{"C": 2.0}``.
    seed
        Seed for reproducible sequential studies. Every study starts from the same seed,
        so for independent repeats of an experiment, use one sampler per study, each
        with its own seed.

    Notes
    -----
    * **Budget.** With about 5 trials per parameter or fewer, random search does about
      as well or better. This is for smooth test functions; real models can need more.
    * **Start.** Trials are sampled at random until the first one has completed, because
      the search space is only known then. Parameters that are missing from some
      completed trials, or whose range differs between them, are always sampled at
      random.
    * **Parallel trials.** The colony needs the scores of a whole batch of ``pop_size``
      proposals before it continues. With ``n_jobs > 1``, trials that start in the
      meantime are sampled at random: about one in six trials with ``n_jobs=2`` and
      nearly half with ``n_jobs=5``, for the default ``pop_size``, continuous
      parameters, and trials of similar duration. With integer or categorical parameters
      it is more, and also with a pruner, because good trials take longer than pruned
      ones. With many jobs, or with a few and a pruner, little of the advantage over
      random search may be left. The colony does not learn from random trials, so it may
      repeat one of them. If a trial never finishes, or takes far longer than the
      others, its proposal eventually counts as infeasible.
    * **Batches with ask/tell.** If you ask for several trials before you tell the first
      result, set ``pop_size`` to a multiple of that number. Otherwise many trials are
      sampled at random. With integer or categorical parameters, many are random even
      then, but fewer with a larger multiple. Do not go below 4, because such small
      colonies search poorly.
    * **Several processes.** In a study that several processes share, each process has a
      colony of its own, which only learns from its own trials.
    * **Worker processes.** Do not send ``Trial`` objects to worker processes. Each
      comes with a new colony, so all parameters would be random. Call ``study.ask``
      with the distributions of all parameters instead, send ``trial.params``, and tell
      the results yourself.
    * **Reproducibility.** Seeded runs are only reproducible with ``n_jobs=1`` in a
      single process. With ``n_jobs > 1``, the sampler forgets its seed for good.
    * **Restarts.** The colony restarts when the search space changes, when the sampler
      is used for another study, and whenever a study is unpickled or loaded from a
      database again. Many short sessions are therefore not much better than random
      search; keep the ``Study`` object if you can. Earlier trials still count toward
      ``study.best_trial``.
    * **Pruned trials.** A pruned trial counts with its last reported value, but never
      as better than the median of the completed, feasible trials of the study. Without
      a reported value, or as long as there is no such trial, it counts as infeasible.
    * **Failed and infeasible trials.** Failed trials, including interrupted ones, count
      as infeasible, and so do trials that violate a constraint set with
      ``trial.set_constraint`` (Optuna 5 or newer). The same holds for proposals that
      Optuna replaces because a value lies outside the range that the trial uses.
    * **Enqueued trials.** Trials that start with given parameters, such as those from
      ``study.enqueue_trial``, are ignored by the colony. Their other parameters are
      sampled at random.
    * **Fixed parameters.** Use a new sampler when you change the values that
      ``PartialFixedSampler`` fixes. The colony would otherwise compare new trials with
      scores for the old values.
    * **Few combinations.** Small steps in integer, stepped, or categorical parameters
      often lead back to parameters that the colony has already tried. It then uses the
      known value instead of a new trial, unless trials also have parameters that the
      colony does not propose, because they are sampled at random or fixed by
      ``PartialFixedSampler``. Once the colony finds nothing new, all parameters are
      sampled at random. In spaces with few combinations that can happen before all of
      them are tried.

    Examples
    --------
    >>> import optuna
    >>> from swarm_seek.integrations import ABCSampler
    >>> optuna.logging.set_verbosity(optuna.logging.WARNING)
    >>> study = optuna.create_study(sampler=ABCSampler(seed=0))
    >>> study.optimize(lambda trial: trial.suggest_float("x", -5, 5) ** 2, n_trials=50)
    >>> study.best_value < 0.01
    True
    """

    def __init__(
        self,
        *,
        pop_size: int = 5,
        limit: int | None = None,
        variant: str = "gabc",
        variant_params: Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        self._colony_options = {
            "pop_size": pop_size,
            "limit": limit,
            "variant": variant,
            "variant_params": variant_params,
        }
        self._make_colony(1, "minimize", np.random.default_rng())  # validate early
        self._colony_options["variant_params"] = dict(variant_params or {})
        self._seed = None if seed is None else require_int("seed", seed, minimum=0)
        self._rng = np.random.default_rng()  # replaced for every colony
        self._process_id = os.getpid()
        self._study: tuple[weakref.ref[Any], int, str] | None = None
        self._n_trials = 0  # that the current study had at the last trial
        self._intersection = IntersectionSearchSpace()
        self._run: _Run | None = None
        self._assignments: dict[int, _Assignment] = {}
        self._lock = threading.RLock()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["_lock"]
        # A copy works on its own, so it starts with a colony of its own. The process id
        # would not tell: it can be the same in two containers.
        state |= {"_study": None, "_run": None, "_assignments": {}}
        state["_intersection"] = IntersectionSearchSpace()
        # Replaced before its first use, but ``reseed_rng`` may come even earlier. It
        # must not change the generator of the original.
        state["_rng"] = np.random.default_rng()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def reseed_rng(self) -> None:
        """Draw fresh entropy; Optuna calls this for parallel trials."""
        with self._lock:
            self._seed = None
            # The current colony uses this generator, so change it in place.
            fresh = np.random.default_rng()
            self._rng.bit_generator.state = fresh.bit_generator.state

    def infer_relative_search_space(
        self, study: Study, trial: FrozenTrial
    ) -> dict[str, BaseDistribution]:
        """Return the parameters shared by all completed trials.

        Parameters with only one possible value are left out.
        """
        if len(study.directions) > 1:
            msg = "ABCSampler does not support multi-objective studies."
            raise ValueError(msg)
        with self._lock:
            self._check_process()
            whole = _whole_study(study)
            n_trials = len(whole.get_trials(deepcopy=False))
            # A new study can have the name and, with SQLite, the id of a deleted one.
            # Then it usually has fewer trials.
            if not self._is_current(study) or n_trials < self._n_trials:
                self._intersection = IntersectionSearchSpace()
                self._run = None
                # Last, so that an interrupt cannot leave the old state in place. Weak,
                # so that the sampler does not keep an old study in memory.
                self._study = (
                    weakref.ref(study._storage),
                    study._study_id,
                    study.study_name,
                )
            self._n_trials = n_trials
            search_space = self._intersection.calculate(whole)
        # Old versions of Optuna keep the order of the storage, which can vary.
        return {name: d for name, d in sorted(search_space.items()) if not d.single()}

    def sample_relative(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        """Return the colony's next proposal, or ``{}`` to sample at random."""
        # Optuna may already have set parameters that have only one possible value.
        has_given_params = bool(trial.system_attrs.get("fixed_params")) or any(
            not dist.single() for dist in trial.distributions.values()
        )
        if not search_space or has_given_params:
            return {}
        with self._lock:
            self._check_process()
            # Another study may have taken over the sampler.
            if not self._is_current(study):
                return {}
            run = self._current_run(study, trial, search_space)
            trials: list[FrozenTrial] = []
            if run.is_waiting:
                trials = _whole_study(study).get_trials(deepcopy=False)
                self._record_finished(study, trials)
            slot = run.next_slot(trials)
            if slot is None:
                return {}
            self._assignments[trial.number] = _Assignment(run.batch, run.keys[slot])
            return dict(run.proposals[slot])

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        """Sample one parameter at random, as ``RandomSampler`` does."""
        seed = self._seed
        if seed is not None:
            # Samplers with the same seed must not repeat each other's values if they
            # share a study, whatever they did before. So the value depends on nothing
            # but the seed, the trial number, and the name of the parameter (not on its
            # ``hash``, which differs between processes).
            name = zlib.crc32(param_name.encode())
            rng = np.random.default_rng([seed, trial.number, name])
            seed = int(rng.integers(2**32))  # Optuna only takes 32-bit seeds
        return RandomSampler(seed).sample_independent(
            study, trial, param_name, param_distribution
        )

    def after_trial(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        """Report the trial's value for the proposal it evaluated."""
        with self._lock:
            if self._is_current(study):
                self._record(study, trial, state, values)
                self._assignments.pop(trial.number, None)

    def _record_finished(self, study: Study, trials: list[FrozenTrial]) -> None:
        """Record trials that were told through another ``Study`` object."""
        for number in list(self._assignments):
            trial = trials[number]
            if trial.state.is_finished():
                self._record(study, trial, trial.state, trial.values)
                del self._assignments[number]

    def _record(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        run = self._run
        assignment = self._assignments.get(trial.number)
        if run is None or assignment is None:
            return
        worst = math.inf if run.minimize else -math.inf
        score = worst
        if (
            values
            and _is_feasible(trial)
            and not self._used_other_values(trial, run, assignment)
        ):
            # Optuna accepts infinitely good values; the colony needs finite ones.
            best = -math.copysign(sys.float_info.max, worst)
            value = values[0] if values[0] != -worst else best
            if state == TrialState.COMPLETE:
                score = value
            elif state == TrialState.PRUNED:
                # The last reported value. It may look better than the final one would
                # have been, although the pruner found the trial worse than others.
                typical = _median(_final_values(study) or [worst])
                score = max(value, typical) if run.minimize else min(value, typical)
        # Other parameters may have other values next time, which can change the score.
        others = any(
            name not in run.search_space and not dist.single()
            for name, dist in trial.distributions.items()
        )
        if others and not run.has_others:
            run.known.clear()
            run.has_others = True
        # A failed or pruned trial may have ended before it suggested other parameters,
        # or even before it used its proposal.
        if state == TrialState.COMPLETE:
            remember = not others
        else:
            tried = any(name in run.search_space for name in trial.distributions)
            remember = tried and not run.has_others
        if remember:
            run.remember(assignment.key, score)
        # The proposal of a late trial may have come again in the current batch. If the
        # late trial failed or was pruned, another one may do better there.
        is_late = assignment.batch != run.batch
        is_final = remember and state == TrialState.COMPLETE
        if None in run.scores and (is_final or not is_late):
            run.record(assignment.key, score)

    def _check_process(self) -> None:
        """Start a new colony in a forked process, which has a copy of the original's.

        ``Trial`` calls the methods of a sampler lazily, so a trial may be asked for in
        one process and run in another.
        """
        if self._process_id != os.getpid():
            self._study = None  # starts a new colony
            self._process_id = os.getpid()

    def _is_current(self, study: Study) -> bool:
        """Whether ``study`` is the one the colony works for."""
        if self._study is None:
            return False
        storage, *identity = self._study
        return storage() is study._storage and identity == [
            study._study_id,
            study.study_name,
        ]

    def _current_run(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> _Run:
        if self._run is None or self._run.search_space != search_space:
            # In one study, every colony starts differently, also in other processes.
            seed = None if self._seed is None else [self._seed, trial.number]
            self._rng = np.random.default_rng(seed)
            self._assignments.clear()  # first, in case of an interrupt
            sense = study.direction.name.lower()
            self._run = _Run(
                search_space=dict(search_space),
                colony=self._make_colony(len(search_space), sense, self._rng),
                minimize=sense == "minimize",
            )
        return self._run

    def _make_colony(
        self, n_params: int, sense: str, rng: np.random.Generator
    ) -> Colony:
        options: dict[str, Any] = {**self._colony_options, "sense": sense}
        return unit_cube_colony(n_params, max_evals=sys.maxsize, seed=rng, **options)

    @staticmethod
    def _used_other_values(
        trial: FrozenTrial, run: _Run, assignment: _Assignment
    ) -> bool:
        """Whether the trial has a parameter with another value than proposed."""
        proposal = zip(run.search_space.items(), assignment.key, strict=True)
        try:
            return any(
                dist.to_internal_repr(trial.params[name]) != value
                for (name, dist), value in proposal
                if name in trial.params
            )
        except ValueError:  # not a value of ``dist`` at all
            return True
