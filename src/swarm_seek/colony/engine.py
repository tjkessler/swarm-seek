"""Ask/tell colony engine for Artificial Bee Colony variants.

Phase accounting
----------------
Each ``ask`` / ``tell`` pair completes one phase:

1. **INIT** samples and scores the initial population of ``SN = pop_size`` food
   sources.
2. **EMPLOYED** scores one candidate per food source.
3. **ONLOOKER** scores one candidate per onlooker bee (``SN`` of them). Several
   may compete with the same food source.
4. **SCOUT** scores the replacement of an abandoned food source. The phase is
   skipped when no source is exhausted, so ``ask`` never returns an empty batch.

A cycle (EMPLOYED to SCOUT) therefore costs ``2 * SN`` evaluations, plus one when a
scout is sent out. ``n_iters`` counts completed cycles.

In the employed and onlooker phases each candidate competes with its food source
in batch order: a strict improvement replaces the source and resets its trial
counter, anything else increments the counter. Comparisons use the raw objective.
The ABC papers compare the transformed fitness ``1 / (1 + f)``, which cannot
distinguish objective values below about ``1e-16``.

Small moves from an infeasible food source mostly lead to infeasible points again. A
bee at such a source therefore proposes a random point, whatever the strategy says.

Stopping
--------
``converged`` turns true when ``max_evals`` evaluations are used, ``max_iters``
cycles are complete, or the last ``stall_evals`` evaluations brought no
improvement. ``max_evals`` is a hard limit: the final batch is cut short to meet it.
The other two are checked between batches.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from swarm_seek._validation import require_choice, require_int, to_floats, to_indices
from swarm_seek.backends import BackendProtocol, get_backend
from swarm_seek.errors import (
    BoundsError,
    FitnessError,
    ParameterError,
    SwarmSeekError,
    TellShapeError,
)
from swarm_seek.space import Space
from swarm_seek.types import (
    BackendName,
    FloatArray,
    IntArray,
    Sense,
    Solution,
    VariantName,
)
from swarm_seek.variants import VariantStrategy, get_variant


class _Phase(Enum):
    INIT = "init"
    EMPLOYED = "employed"
    ONLOOKER = "onlooker"
    SCOUT = "scout"


@dataclass(frozen=True, slots=True)
class _Batch:
    """Candidates and the food sources they compete with."""

    sources: IntArray
    candidates: FloatArray


class Colony:
    """Population state and ask/tell orchestration for one ABC run.

    Parameters
    ----------
    space
        Search space, for example :class:`~swarm_seek.ContinuousSpace`.
    variant
        Registered variant name. Ignored when ``strategy`` is given.
    strategy
        Strategy instance to use instead of a registered ``variant``.
    backend
        Backend name or instance. The default, ``"numpy"``, is the right choice for
        almost everyone.
    pop_size
        Number of food sources ``SN``, at least 2. Papers often quote the colony
        size instead, which is ``2 * SN``.
    limit
        A food source is abandoned once it has failed to improve more than
        ``limit`` times in a row. Defaults to ``pop_size * space.n_dim``.
    sense
        ``"minimize"`` or ``"maximize"``.
    max_evals
        Maximum number of objective evaluations, at least ``pop_size``.
    max_iters
        Maximum number of employed/onlooker/scout cycles.
    stall_evals
        Stop after this many consecutive evaluations without a new best, checked after
        each batch.
    seed
        Seed or :class:`numpy.random.Generator` for reproducible runs.
    **variant_params
        Parameters of the variant, e.g. ``C`` for ``"gabc"``. Unknown names raise
        :class:`~swarm_seek.errors.ParameterError`.

    Notes
    -----
    ``max_evals`` or ``max_iters`` must be set before the first :meth:`ask`, either
    here or through :meth:`configure_budgets`.
    """

    def __init__(
        self,
        space: Space,
        *,
        variant: VariantName | str = "original",
        strategy: VariantStrategy | None = None,
        backend: BackendProtocol | BackendName | str = "numpy",
        pop_size: int = 20,
        limit: int | None = None,
        sense: Sense = "minimize",
        max_evals: int | None = None,
        max_iters: int | None = None,
        stall_evals: int | None = None,
        seed: int | np.random.Generator | None = None,
        **variant_params: Any,
    ) -> None:
        if strategy is None:
            if not isinstance(variant, str):
                msg = (
                    f"variant must be a name such as 'gabc'; got {variant!r}. Pass "
                    "strategy instances as strategy=."
                )
                raise ParameterError(msg)
            strategy = get_variant(variant)
        if isinstance(backend, str):
            backend = get_backend(backend)
        _require_protocol("space", space, Space, example="ContinuousSpace")
        _require_protocol("strategy", strategy, VariantStrategy, example="OriginalABC")
        _require_protocol("backend", backend, BackendProtocol, example="NumpyBackend")
        if strategy.space_kind != space.kind:
            msg = (
                f"Variant {strategy.name!r} needs a {strategy.space_kind} space; "
                f"got a {space.kind} space ({type(space).__name__})."
            )
            if space.kind == "permutation":
                msg += " Use variant='cabc' for permutations."
            raise ParameterError(msg)

        self._space = space
        self._strategy = strategy
        self._backend = backend
        self._pop_size = require_int("pop_size", pop_size, minimum=2)
        if limit is None:
            limit = self._pop_size * space.n_dim
        self._minimize = (
            require_choice("sense", sense, ("minimize", "maximize")) == "minimize"
        )
        self._params: dict[str, Any] = {
            **strategy.validate_params(variant_params),
            "limit": require_int("limit", limit, minimum=1),
            "sense": sense,
        }
        try:
            self._rng = np.random.default_rng(seed)
        except (TypeError, ValueError) as exc:
            msg = f"seed must be a non-negative integer or a Generator; got {seed!r}."
            raise ParameterError(msg) from exc

        self._max_evals: int | None = None
        self._max_iters: int | None = None
        self._stall_evals: int | None = None

        self._phase = _Phase.INIT
        self._pending: _Batch | None = None
        self._scouts: _Batch | None = None
        self._population: FloatArray = np.empty((0, space.n_dim))
        self._fitness: FloatArray = np.empty(0)
        self._trials: IntArray = np.zeros(self._pop_size, dtype=np.int64)
        self._best: Solution | None = None
        self._truncated = False
        self._n_evals = 0
        self._n_iters = 0
        self._evals_since_best = 0

        self.configure_budgets(
            max_evals=max_evals, max_iters=max_iters, stall_evals=stall_evals
        )

    def __repr__(self) -> str:
        return (
            f"<Colony: variant {self._strategy.name!r}, {self._space!r}, "
            f"{self._n_evals} evaluations>"
        )

    @property
    def n_evals(self) -> int:
        """Number of objective evaluations consumed via ``tell``."""
        return self._n_evals

    @property
    def n_iters(self) -> int:
        """Number of completed employed/onlooker/scout cycles."""
        return self._n_iters

    @property
    def phase(self) -> str:
        """Phase of the pending or next batch.

        One of ``"init"``, ``"employed"``, ``"onlooker"``, or ``"scout"``.
        """
        return self._phase.value

    @property
    def pending(self) -> FloatArray | None:
        """Copy of the candidates still waiting for ``tell``, or ``None``."""
        return None if self._pending is None else self._pending.candidates.copy()

    @property
    def best(self) -> Solution:
        """Best solution evaluated so far, including abandoned food sources.

        Raises
        ------
        SwarmSeekError
            If no finite fitness has been told yet.
        """
        if self._best is None:
            msg = "No solution available: no finite fitness has been told yet."
            raise SwarmSeekError(msg)
        return self._best

    @property
    def limit(self) -> int:
        """Failed attempts in a row a food source survives before it is abandoned."""
        return int(self._params["limit"])

    @property
    def converged(self) -> bool:
        """Whether any configured stopping criterion has been met."""
        return any(
            budget is not None and used >= budget
            for used, budget in (
                (self._n_evals, self._max_evals),
                (self._n_iters, self._max_iters),
                (self._evals_since_best, self._stall_evals),
            )
        )

    def configure_budgets(
        self,
        *,
        max_evals: int | None = None,
        max_iters: int | None = None,
        stall_evals: int | None = None,
    ) -> None:
        """Set stopping criteria before the first ``ask``.

        Arguments left as ``None`` keep their current value. Later calls may only
        repeat the current values.

        Raises
        ------
        SwarmSeekError
            If the run has started and a value would change.
        ParameterError
            If a budget is invalid or ``max_evals < pop_size``.
        """
        if max_evals is not None:
            max_evals = require_int("max_evals", max_evals, minimum=1)
            if max_evals < self._pop_size:
                msg = (
                    f"max_evals must be at least pop_size ({self._pop_size}) to "
                    f"score the initial population; got {max_evals}."
                )
                raise ParameterError(msg)
        if max_iters is not None:
            max_iters = require_int("max_iters", max_iters, minimum=1)
        if stall_evals is not None:
            stall_evals = require_int("stall_evals", stall_evals, minimum=1)
        current = (self._max_evals, self._max_iters, self._stall_evals)
        requested = tuple(
            old if new is None else new
            for old, new in zip(
                current, (max_evals, max_iters, stall_evals), strict=True
            )
        )
        started = self._phase is not _Phase.INIT or self._pending is not None
        if started and requested != current:
            msg = "Budgets can only be changed before the first ask()."
            raise SwarmSeekError(msg)
        self._max_evals, self._max_iters, self._stall_evals = requested

    def ask(self) -> FloatArray:
        """Return the next candidates to evaluate.

        Returns
        -------
        FloatArray
            New array of shape ``(n_ask, n_dim)`` with ``n_ask >= 1``.

        Raises
        ------
        SwarmSeekError
            If the previous batch has not been told, no budget is set, the colony has
            converged, or a custom strategy or space produced invalid candidates.
        """
        if self._pending is not None:
            msg = "tell() must be called before the next ask(); see `Colony.pending`."
            raise SwarmSeekError(msg)
        if self._max_evals is None and self._max_iters is None:
            msg = "Set max_evals or max_iters before the first ask()."
            raise SwarmSeekError(msg)
        if self.converged:
            msg = "The colony has converged; it proposes no further candidates."
            raise SwarmSeekError(msg)
        batch = self._check_batch(self._propose())
        if self._phase in (_Phase.EMPLOYED, _Phase.ONLOOKER):
            batch = self._leave_infeasible(batch)
        remaining = (self._max_evals or sys.maxsize) - self._n_evals
        self._truncated = batch.sources.size > remaining
        self._pending = _Batch(batch.sources[:remaining], batch.candidates[:remaining])
        return self._pending.candidates.copy()

    def tell(self, fitnesses: ArrayLike) -> None:
        """Report objective values for the last ``ask`` batch.

        Parameters
        ----------
        fitnesses
            One value per candidate, in ``ask`` order; a scalar will do for a single
            candidate. An infinitely bad value (``inf`` when minimizing, ``-inf`` when
            maximizing) marks a candidate as infeasible.

        Raises
        ------
        TellShapeError
            If the number of values does not match the pending batch.
        FitnessError
            If a value is not a number, or is NaN or infinitely good.
        SwarmSeekError
            If there is no pending batch, or a custom strategy's ``scout_step`` does not
            return ``(sources, candidates)``.

        Notes
        -----
        A rejected ``tell`` leaves the colony unchanged, so it can be repeated.
        """
        if self._pending is None:
            msg = "ask() must be called before tell()."
            raise SwarmSeekError(msg)
        batch = self._pending
        fit = self._check_fitnesses(fitnesses, batch.sources.size)

        # Work on copies, so that an error in a custom strategy changes nothing.
        population, trials = self._population.copy(), self._trials.copy()
        fitness = self._fitness.copy()
        if self._phase is _Phase.INIT:
            population, fitness = batch.candidates, fit
        elif self._phase is _Phase.SCOUT:
            population[batch.sources] = batch.candidates
            fitness[batch.sources] = fit
            trials[batch.sources] = 0
        else:
            self._select_greedily(batch, fit, population, fitness, trials)
        phase, scouts = self._next_phase(trials)

        best, evals_since_best = self._updated_best(batch.candidates, fit)
        ends_cycle = phase is _Phase.EMPLOYED and self._phase is not _Phase.INIT
        if self._truncated:  # the budget is used up in the middle of the phase
            phase, scouts, ends_cycle = self._phase, self._scouts, False

        n_evals, n_iters = self._n_evals + fit.size, self._n_iters + ends_cycle
        # No function is called from here on, so an interrupt changes all or nothing.
        self._population, self._fitness, self._trials = population, fitness, trials
        self._best, self._evals_since_best = best, evals_since_best
        self._n_evals, self._n_iters = n_evals, n_iters
        self._phase, self._scouts, self._pending = phase, scouts, None

    def _propose(self) -> _Batch:
        """Generate the batch for the current phase."""
        if self._phase is _Phase.INIT:
            return _Batch(
                np.arange(self._pop_size, dtype=np.int64),
                self._space.sample(self._pop_size, self._rng),
            )
        if self._phase is _Phase.SCOUT:
            assert self._scouts is not None
            return self._scouts
        population, fitness = self._population.view(), self._fitness.view()
        population.flags.writeable = fitness.flags.writeable = False
        context: dict[str, Any] = {
            "best": population[0] if self._best is None else self._best.x,
            "backend": self._backend,
            "space": self._space,
            "params": MappingProxyType(self._params),
        }
        if self._phase is _Phase.EMPLOYED:
            candidates = self._strategy.employed_step(
                population, fitness, self._rng, **context
            )
            return _Batch(np.arange(self._pop_size, dtype=np.int64), candidates)
        return self._as_batch(
            self._strategy.onlooker_step(population, fitness, self._rng, **context)
        )

    def _as_batch(self, returned: Any) -> _Batch:
        """Unpack what a strategy's ``onlooker_step`` or ``scout_step`` returned."""
        try:
            sources, candidates = returned
            # Copy: scouts wait until the next ``ask``, and a space may reuse its
            # arrays. ``subok`` keeps masks, so that masked values are rejected.
            sources, candidates = np.array(sources), np.array(candidates, subok=True)
        except (TypeError, ValueError) as exc:
            msg = (
                f"Strategy {self._strategy.name!r} must return (sources, candidates) "
                f"for onlookers and scouts: {exc}"
            )
            raise SwarmSeekError(msg) from exc
        return _Batch(sources, candidates)

    def _check_batch(self, batch: _Batch) -> _Batch:
        """Return a private ``float64`` copy of ``batch``, or raise if it is invalid."""
        origin = (
            f"Invalid {self._phase.value} batch from strategy {self._strategy.name!r} "
            f"on {type(self._space).__name__}"
        )
        try:
            sources = to_indices(batch.sources)
            candidates = to_floats(batch.candidates)
        except ValueError as exc:
            msg = f"{origin}: {exc}"
            raise SwarmSeekError(msg) from exc
        expected = (sources.size, self._space.n_dim)
        if sources.ndim != 1 or sources.size == 0 or candidates.shape != expected:
            msg = (
                f"{origin}: expected one candidate of length {self._space.n_dim} per "
                f"food source; got shapes {sources.shape} and {candidates.shape}."
            )
            raise SwarmSeekError(msg)
        if sources.min() < 0 or sources.max() >= self._pop_size:
            msg = f"{origin}: food sources must lie in [0, {self._pop_size - 1}]."
            raise SwarmSeekError(msg)
        if not np.all(np.isfinite(candidates)):
            msg = f"{origin}: candidates must be finite."
            raise SwarmSeekError(msg)
        try:
            self._space.validate(candidates)
        except BoundsError as exc:
            msg = f"{origin}: {exc}"
            raise SwarmSeekError(msg) from exc
        return _Batch(sources, candidates)

    def _leave_infeasible(self, batch: _Batch) -> _Batch:
        """Replace the candidates of infeasible food sources with random points."""
        infeasible = ~np.isfinite(self._fitness[batch.sources])
        if not np.any(infeasible):
            return batch
        sources = batch.sources[infeasible]
        points = self._space.sample(sources.size, self._rng)
        batch.candidates[infeasible] = self._check_batch(
            _Batch(sources, points)
        ).candidates
        return batch

    def _next_phase(self, trials: IntArray) -> tuple[_Phase, _Batch | None]:
        """Return the next phase that has candidates, and any scouts for it."""
        if self._phase is _Phase.EMPLOYED:
            return _Phase.ONLOOKER, None
        if self._phase is _Phase.ONLOOKER:
            counts = trials.view()
            counts.flags.writeable = False
            scouts = self._as_batch(
                self._strategy.scout_step(
                    counts,
                    self._rng,
                    space=self._space,
                    params=MappingProxyType(self._params),
                )
            )
            if scouts.sources.size:
                return _Phase.SCOUT, scouts
        return _Phase.EMPLOYED, None

    def _check_fitnesses(self, fitnesses: ArrayLike, n_ask: int) -> FloatArray:
        try:
            fit = to_floats(fitnesses)
        except ValueError as exc:
            msg = f"tell() expected {n_ask} real numbers: {exc}"
            raise FitnessError(msg) from exc
        if fit.ndim == 0 and n_ask == 1:  # e.g. an objective that squeezes
            fit = fit.reshape(1)
        if fit.shape != (n_ask,):
            msg = (
                f"tell() expected {n_ask} values, one per candidate; got shape "
                f"{fit.shape}."
            )
            raise TellShapeError(msg)
        infeasible = np.inf if self._minimize else -np.inf
        rejected = ~np.isfinite(fit) & (fit != infeasible)
        if np.any(rejected):
            msg = (
                f"tell() fitnesses must be finite, or {infeasible} for infeasible "
                f"candidates; got {np.unique(fit[rejected]).tolist()}."
            )
            raise FitnessError(msg)
        return fit

    def _is_better(self, new: float, old: float) -> bool:
        return new < old if self._minimize else new > old

    def _select_greedily(
        self,
        batch: _Batch,
        values: FloatArray,
        population: FloatArray,
        fitness: FloatArray,
        trials: IntArray,
    ) -> None:
        """Let each candidate compete with its food source, updating the arrays."""
        for source, candidate, value in zip(
            batch.sources.tolist(), batch.candidates, values.tolist(), strict=True
        ):
            if self._is_better(value, float(fitness[source])):
                population[source] = candidate
                fitness[source] = value
                trials[source] = 0
            else:
                trials[source] += 1

    def _updated_best(
        self, candidates: FloatArray, fitnesses: FloatArray
    ) -> tuple[Solution | None, int]:
        """Return the best solution so far and the number of evaluations since."""
        row = int(np.argmin(fitnesses) if self._minimize else np.argmax(fitnesses))
        fitness = float(fitnesses[row])
        if np.isfinite(fitness) and (
            self._best is None or self._is_better(fitness, self._best.fitness)
        ):
            best = Solution(x=candidates[row], fitness=fitness)
            return best, fitnesses.size - 1 - row
        return self._best, self._evals_since_best + fitnesses.size


def _require_protocol(
    name: str, value: object, protocol: type, *, example: str
) -> None:
    if isinstance(value, type):
        msg = f"{name} must be an instance; got the class {value.__name__}."
        raise ParameterError(msg)
    missing = [m for m in vars(protocol) if m[0] != "_" and not hasattr(value, m)]
    if missing:
        msg = (
            f"{name} must implement {protocol.__name__}, like {example}; {value!r} "
            f"lacks {', '.join(missing)}."
        )
        raise ParameterError(msg)
