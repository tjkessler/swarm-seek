"""Public Artificial Bee Colony façade."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from swarm_seek.backends import BackendProtocol
from swarm_seek.colony import Colony
from swarm_seek.errors import SwarmSeekError
from swarm_seek.space import Space
from swarm_seek.types import BackendName, FloatArray, Sense, Solution, VariantName
from swarm_seek.variants import VariantStrategy

Objective = Callable[[FloatArray], ArrayLike]


class ABC:
    """Artificial Bee Colony optimizer with an ask/tell interface.

    Parameters
    ----------
    space
        Search space, for example :class:`~swarm_seek.ContinuousSpace`.
    variant
        ``"original"``, ``"gabc"``, ``"qabc"``, or ``"mabc"`` for continuous
        spaces; ``"cabc"`` for :class:`~swarm_seek.PermutationSpace`. Ignored when
        ``strategy`` is given.
    strategy
        Custom strategy instance to use instead of a registered ``variant``.
    backend
        ``"numpy"`` (default), ``"numba"``, ``"jax"``, ``"auto"``, or a backend
        instance.
    pop_size
        Number of food sources ``SN``, at least 2. For budgets of up to a few thousand
        evaluations, 5 to 10 are often better than the default.
    limit
        A food source is abandoned once it has failed to improve more than
        ``limit`` times in a row. Defaults to ``pop_size * space.n_dim``.
    sense
        ``"minimize"`` or ``"maximize"``.
    max_evals
        Maximum number of evaluations, at least ``pop_size``. It is never exceeded.
        Set this or ``max_iters``, either here or in :meth:`minimize`.
    max_iters
        Maximum number of cycles.
    stall_evals
        Stop after this many consecutive evaluations without a new best, checked after
        each batch.
    seed
        Seed or :class:`numpy.random.Generator` for reproducible runs.
    **variant_params
        Parameters of the variant: ``C`` (``"gabc"``), ``r`` (``"qabc"``), ``MR``
        and ``SF`` (``"mabc"``), or ``operator`` (``"cabc"``). Unknown names raise
        :class:`~swarm_seek.errors.ParameterError`.

    See Also
    --------
    swarm_seek.colony.Colony : The underlying engine, with phase introspection.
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
        self._colony = Colony(
            space,
            variant=variant,
            strategy=strategy,
            backend=backend,
            pop_size=pop_size,
            limit=limit,
            sense=sense,
            max_evals=max_evals,
            max_iters=max_iters,
            stall_evals=stall_evals,
            seed=seed,
            **variant_params,
        )

    def __repr__(self) -> str:
        return repr(self._colony).replace("Colony", "ABC", 1)

    @property
    def colony(self) -> Colony:
        """Underlying :class:`~swarm_seek.colony.Colony` engine."""
        return self._colony

    @property
    def converged(self) -> bool:
        """Whether any configured stopping criterion has been met."""
        return self._colony.converged

    @property
    def best(self) -> Solution:
        """Best solution evaluated so far.

        Raises
        ------
        SwarmSeekError
            If no finite fitness has been told yet.
        """
        return self._colony.best

    @property
    def n_evals(self) -> int:
        """Number of objective evaluations consumed."""
        return self._colony.n_evals

    @property
    def n_iters(self) -> int:
        """Number of completed employed/onlooker/scout cycles."""
        return self._colony.n_iters

    def ask(self) -> FloatArray:
        """Return the next candidates.

        See :meth:`swarm_seek.colony.Colony.ask`.
        """
        return self._colony.ask()

    def tell(self, fitnesses: ArrayLike) -> None:
        """Report values for the last ``ask`` batch.

        See :meth:`swarm_seek.colony.Colony.tell`.
        """
        self._colony.tell(fitnesses)

    def minimize(
        self,
        objective: Objective,
        *,
        max_evals: int | None = None,
        max_iters: int | None = None,
        stall_evals: int | None = None,
    ) -> Solution:
        """Run ask/tell until convergence and return the best solution.

        With ``sense="maximize"`` the objective is maximized.

        Parameters
        ----------
        objective
            Callable mapping candidates of shape ``(n, d)`` to ``n`` values.
        max_evals, max_iters, stall_evals
            Budgets that replace the constructor's. They cannot change once the run
            has started.

        Returns
        -------
        Solution
            Best solution at termination.

        Raises
        ------
        SwarmSeekError
            If every candidate was infeasible, a budget is missing or changed after the
            start, or the run was already finished.
        ParameterError
            If a budget is invalid.
        TellShapeError, FitnessError
            If ``objective`` returns values that :meth:`tell` rejects.

        Notes
        -----
        If ``objective`` raises, calling ``minimize`` again resumes the run with
        the batch that failed.
        """
        self._colony.configure_budgets(
            max_evals=max_evals, max_iters=max_iters, stall_evals=stall_evals
        )
        if self.converged:
            msg = "This run is finished; see `best`, or create a new optimizer."
            raise SwarmSeekError(msg)
        while not self.converged:
            pending = self._colony.pending
            candidates = self.ask() if pending is None else pending
            self.tell(objective(candidates))
        return self.best
