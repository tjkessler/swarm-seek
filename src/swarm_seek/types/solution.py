"""Candidate solution type."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from swarm_seek._validation import to_floats
from swarm_seek.errors import SolutionValidationError
from swarm_seek.types._aliases import FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class Solution:
    """A single candidate in the search space.

    Instances are immutable: ``x`` is stored as a read-only copy. Two solutions
    are equal when their coordinates and fitness are equal.

    Parameters
    ----------
    x : FloatArray
        Decision-variable vector with shape ``(n_dim,)``.
    fitness
        Objective value associated with ``x``.
    """

    x: FloatArray
    fitness: float

    def __post_init__(self) -> None:
        try:
            array = to_floats(self.x)
        except ValueError as exc:
            msg = f"Solution.x must be a vector of real numbers: {exc}"
            raise SolutionValidationError(msg) from exc
        if array.ndim != 1:
            msg = f"Solution.x must be 1-D; got shape {array.shape}."
            raise SolutionValidationError(msg)
        if array.size == 0:
            msg = "Solution.x must be non-empty."
            raise SolutionValidationError(msg)
        if not np.all(np.isfinite(array)):
            msg = "Solution.x must contain only finite values."
            raise SolutionValidationError(msg)
        try:
            fitness = to_floats(self.fitness).item()
        except ValueError as exc:
            msg = "Solution.fitness must be a real number."
            raise SolutionValidationError(msg) from exc
        if not np.isfinite(fitness):
            msg = "Solution.fitness must be finite."
            raise SolutionValidationError(msg)
        array.setflags(write=False)
        object.__setattr__(self, "x", array)
        object.__setattr__(self, "fitness", fitness)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Solution):
            return NotImplemented
        return self.fitness == other.fitness and np.array_equal(self.x, other.x)

    def __reduce__(self) -> tuple[type[Solution], tuple[FloatArray, float]]:
        # Copies and unpickled instances must be read-only as well.
        return Solution, (self.x, self.fitness)

    def __hash__(self) -> int:
        return hash((tuple(self.x.tolist()), self.fitness))
