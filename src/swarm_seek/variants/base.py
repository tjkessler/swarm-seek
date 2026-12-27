"""Shared Artificial Bee Colony phase logic.

The employed, onlooker, and scout phases below follow the basic ABC pseudo-code
as restated in Akay & Karaboga (2012), Section 4 (steps 6-23) and Eqs. (1)-(4).
Variants differ in the search equation, which subclasses supply through
:meth:`BaseStrategy.propose`.

Three conventions apply to every variant:

* **Batch updates.** The paper evaluates bees one at a time, so a later bee sees
  the improvements of an earlier one. Ask/tell needs whole batches, so all bees of
  a phase propose from the same population snapshot. Every proposal is still
  evaluated and competes with its food source in order.
* **Onlookers** each draw a food source with the probabilities of Eq. (4). The
  pseudo-code instead cycles through the sources and accepts each with that
  probability until all onlookers are placed.
* **Maximization** mirrors minimization of the negated objective, so
  ``maximize(f)`` and ``minimize(-f)`` follow identical trajectories.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from swarm_seek.errors import BoundsError, ParameterError
from swarm_seek.types import FloatArray, IntArray, SpaceKind

if TYPE_CHECKING:
    from swarm_seek.backends import BackendProtocol
    from swarm_seek.space import Space


@dataclass(frozen=True, slots=True)
class Parameter:
    """A parameter of a variant.

    Parameters
    ----------
    default
        Value used when none is given. It is checked like any other value.
    check
        Function of ``(name, value)`` that returns the value to use, converted if
        necessary, or raises :class:`~swarm_seek.errors.ParameterError`.
    """

    default: Any
    check: Callable[[str, Any], Any]


def nectar(fitness: FloatArray, *, sense: str) -> FloatArray:
    """Convert objective values to non-negative nectar amounts.

    Uses Eq. (3) of Akay & Karaboga (2012) on the minimized objective ``f``:
    ``1 / (1 + f)`` for ``f >= 0`` and ``1 + |f|`` otherwise. Infeasible sources
    (infinitely bad fitness) get zero nectar.
    """
    cost = np.asarray(fitness, dtype=np.float64)
    if sense == "maximize":
        cost = -cost
    amounts = 1.0 + np.abs(cost)
    return np.where(cost >= 0.0, 1.0 / amounts, amounts)


def selection_probabilities(fitness: FloatArray, *, sense: str) -> FloatArray:
    """Return roulette-wheel probabilities, Eq. (4) of Akay & Karaboga (2012)."""
    amounts = nectar(fitness, sense=sense)
    peak = float(np.max(amounts))
    if peak <= 0.0:  # every source is infeasible
        return np.full(amounts.shape, 1.0 / amounts.size, dtype=np.float64)
    amounts = amounts / peak  # keeps the sum finite for huge objective values
    return amounts / np.sum(amounts)


def partner_indices(
    sources: IntArray, n_pop: int, rng: np.random.Generator
) -> IntArray:
    """Sample a partner ``k != i`` uniformly for each food source ``i``."""
    partners = rng.integers(0, n_pop - 1, size=sources.size, dtype=np.int64)
    return partners + (partners >= sources)


def one_dimension_weights(
    n_moves: int,
    n_dim: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, IntArray]:
    """Draw ``phi`` in ``[-1, 1]`` on one random dimension per move.

    Returns the ``(n_moves, n_dim)`` weights and the chosen dimensions.
    """
    dims = rng.integers(0, n_dim, size=n_moves, dtype=np.int64)
    phi = np.zeros((n_moves, n_dim), dtype=np.float64)
    phi[np.arange(n_moves), dims] = rng.uniform(-1.0, 1.0, size=n_moves)
    return phi, dims


class BaseStrategy(abc.ABC):
    """Basic ABC phases around a variant-specific search equation.

    Subclasses implement :meth:`propose` and set the attributes below.

    Attributes
    ----------
    name
        Short name, used in error messages.
    citation
        Source of the search equation.
    space_kind
        ``"continuous"`` (default) or ``"permutation"``.
    parameters
        Accepted keyword arguments as a mapping of names to :class:`Parameter`;
        empty by default. The names must differ from the arguments of
        :class:`~swarm_seek.colony.Colony`, such as ``limit``.
    """

    name: str
    citation: str
    space_kind: SpaceKind = "continuous"
    parameters: ClassVar[Mapping[str, Parameter]] = {}

    @abc.abstractmethod
    def propose(
        self,
        population: FloatArray,
        sources: IntArray,
        rng: np.random.Generator,
        *,
        best: FloatArray,
        backend: BackendProtocol,
        space: Space,
        params: Mapping[str, Any],
    ) -> FloatArray:
        """Return one feasible candidate per entry of ``sources``.

        Parameters
        ----------
        population
            Read-only food sources, shape ``(n_pop, n_dim)``.
        sources
            Food source of each bee; entries may repeat.
        rng
            The colony's random generator. Use no other source of randomness.
        best
            Best point evaluated so far, shape ``(n_dim,)``. As long as every value was
            infeasible, some food source.
        backend
            Array kernels, see :class:`~swarm_seek.backends.BackendProtocol`.
        space
            Search space; pass candidates through ``space.repair``.
        params
            ``"limit"``, ``"sense"``, and the parameters of the variant.
        """

    def validate_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Return variant parameters with defaults filled in.

        Raises
        ------
        ParameterError
            If a name is not a parameter of this variant or a value is invalid.
        """
        unknown = [repr(name) for name in params if name not in self.parameters]
        if unknown:
            names = ", ".join(unknown)
            accepted = ", ".join(repr(name) for name in self.parameters) or "(none)"
            msg = (
                f"Unknown parameter(s) for variant {self.name!r}: {names}. "
                f"Accepted variant parameters: {accepted}. Options such as "
                "'pop_size' are arguments of their own; check their spelling."
            )
            raise ParameterError(msg)
        return {
            name: spec.check(name, params.get(name, spec.default))
            for name, spec in self.parameters.items()
        }

    def select_sources(
        self, fitness: FloatArray, rng: np.random.Generator, *, sense: str
    ) -> IntArray:
        """Roulette-select one food source for each of ``n_pop`` onlookers."""
        probabilities = selection_probabilities(fitness, sense=sense)
        n_pop = probabilities.size
        return rng.choice(n_pop, size=n_pop, replace=True, p=probabilities)

    def employed_step(
        self,
        population: FloatArray,
        fitness: FloatArray,
        rng: np.random.Generator,
        *,
        best: FloatArray,
        backend: BackendProtocol,
        space: Space,
        params: Mapping[str, Any],
    ) -> FloatArray:
        """Propose one candidate per food source."""
        require_colony_arrays(population, fitness)
        sources = np.arange(population.shape[0], dtype=np.int64)
        return self.propose(
            population,
            sources,
            rng,
            best=best,
            backend=backend,
            space=space,
            params=params,
        )

    def onlooker_step(
        self,
        population: FloatArray,
        fitness: FloatArray,
        rng: np.random.Generator,
        *,
        best: FloatArray,
        backend: BackendProtocol,
        space: Space,
        params: Mapping[str, Any],
    ) -> tuple[IntArray, FloatArray]:
        """Propose one candidate per onlooker around roulette-selected sources."""
        require_colony_arrays(population, fitness)
        sources = self.select_sources(fitness, rng, sense=params["sense"])
        candidates = self.propose(
            population,
            sources,
            rng,
            best=best,
            backend=backend,
            space=space,
            params=params,
        )
        return sources, candidates

    def scout_step(
        self,
        trials: IntArray,
        rng: np.random.Generator,
        *,
        space: Space,
        params: Mapping[str, Any],
    ) -> tuple[IntArray, FloatArray]:
        """Replace the most exhausted source once its trials exceed ``limit``.

        Basic ABC sends out at most one scout per cycle (Akay & Karaboga, 2012,
        Section 2.5); ties go to the lowest index.
        """
        worst = int(np.argmax(trials))
        if trials[worst] <= params["limit"]:
            return np.empty(0, dtype=np.int64), np.empty((0, space.n_dim))
        return np.array([worst], dtype=np.int64), space.sample(1, rng)


def require_colony_arrays(population: FloatArray, fitness: FloatArray) -> None:
    """Check the arrays that a strategy receives."""
    if population.ndim != 2 or population.shape[0] < 2:
        msg = f"population must have shape (n >= 2, d); got {population.shape}."
        raise BoundsError(msg)
    if fitness.shape != (population.shape[0],):
        msg = f"fitness must have shape ({population.shape[0]},); got {fitness.shape}."
        raise BoundsError(msg)
