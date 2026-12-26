"""Search-space protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from swarm_seek.types import FloatArray, SpaceKind


@runtime_checkable
class Space(Protocol):
    """Contract for candidate representation and bound handling.

    Points are ``float64`` arrays with one row per candidate. The colony copies what
    ``sample`` returns and passes every proposed batch to ``validate``.
    """

    @property
    def n_dim(self) -> int:
        """Number of decision variables."""
        ...

    @property
    def kind(self) -> SpaceKind:
        """Representation, matched against ``VariantStrategy.space_kind``."""
        ...

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        """Draw ``n`` candidates using ``rng``."""
        ...

    def repair(self, x: FloatArray) -> FloatArray:
        """Project candidates into the feasible region."""
        ...

    def validate(self, x: FloatArray) -> None:
        """Raise ``BoundsError`` if candidates are infeasible or wrongly shaped."""
        ...
