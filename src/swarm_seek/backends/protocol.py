"""Execution-backend protocol."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from swarm_seek.types import FloatArray


@runtime_checkable
class BackendProtocol(Protocol):
    """Array kernels used by the continuous variant strategies."""

    @property
    def name(self) -> str:
        """Short name of the backend."""
        ...

    def generate_candidates(
        self,
        population: FloatArray,
        source_indices: NDArray[np.integer[Any]],
        partner_indices: NDArray[np.integer[Any]],
        phi: FloatArray,
    ) -> FloatArray:
        """Return one neighbor move per requested food source.

        Implements the arithmetic shared by the continuous variants,
        ``v[m] = x[s] + phi[m] * (x[s] - x[k])`` with ``s = source_indices[m]``
        and ``k = partner_indices[m]``. Results are *not* repaired: strategies
        may add their own terms before calling ``space.repair``.

        Parameters
        ----------
        population
            Food sources, shape ``(n_pop, n_dim)``.
        source_indices, partner_indices
            Rows of ``population`` to combine, each of shape ``(m,)``.
        phi
            Per-coordinate weights, shape ``(m, n_dim)``.

        Returns
        -------
        FloatArray
            New, writable ``float64`` host array of shape ``(m, n_dim)``.
        """
        ...
