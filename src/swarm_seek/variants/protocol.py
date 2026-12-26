"""Variant strategy protocol."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from swarm_seek.types import FloatArray, IntArray, SpaceKind

if TYPE_CHECKING:
    from swarm_seek.backends import BackendProtocol
    from swarm_seek.space import Space


@runtime_checkable
class VariantStrategy(Protocol):
    """Update rules for the employed, onlooker, and scout phases.

    The colony engine owns evaluation, greedy selection, trial counters, and the
    best-so-far record; a strategy only proposes candidates. Most strategies
    should subclass :class:`~swarm_seek.variants.BaseStrategy`, which implements
    everything here except the search equation.

    ``params`` always holds ``"limit"``, ``"sense"``, and the mapping returned by
    :meth:`validate_params`.
    """

    @property
    def name(self) -> str:
        """Short name, used in error messages."""
        ...

    @property
    def citation(self) -> str:
        """Source of the update rules."""
        ...

    @property
    def space_kind(self) -> SpaceKind:
        """``"continuous"`` or ``"permutation"``; must match ``Space.kind``."""
        ...

    def validate_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Return variant parameters with defaults filled in, or raise."""
        ...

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
        """Return one candidate per food source, shape ``(n_pop, n_dim)``."""
        ...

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
        """Return ``(sources, candidates)`` with one entry per onlooker bee.

        ``sources[m]`` is the food source that ``candidates[m]`` competes with. A
        source chosen by several onlookers appears several times.
        """
        ...

    def scout_step(
        self,
        trials: IntArray,
        rng: np.random.Generator,
        *,
        space: Space,
        params: Mapping[str, Any],
    ) -> tuple[IntArray, FloatArray]:
        """Return ``(sources, candidates)`` for abandoned food sources.

        Both arrays are empty when no source is abandoned.
        """
        ...
