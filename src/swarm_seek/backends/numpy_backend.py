"""NumPy execution backend."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from swarm_seek.backends._inputs import validate_generate_inputs
from swarm_seek.types import FloatArray


class NumpyBackend:
    """Vectorized NumPy reference implementation (default)."""

    name = "numpy"

    def generate_candidates(
        self,
        population: FloatArray,
        source_indices: NDArray[np.integer[Any]],
        partner_indices: NDArray[np.integer[Any]],
        phi: FloatArray,
    ) -> FloatArray:
        """Return unrepaired moves; see :class:`BackendProtocol`."""
        pop, sources, partners, weights = validate_generate_inputs(
            population, source_indices, partner_indices, phi
        )
        base = pop[sources]
        return base + weights * (base - pop[partners])
