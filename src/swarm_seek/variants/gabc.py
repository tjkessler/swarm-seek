"""Gbest-guided Artificial Bee Colony (GABC).

Adds a pull toward the best solution found so far, ``y``, to the Original ABC
search equation:

``v_ij = x_ij + phi_ij (x_ij - x_kj) + psi_ij (y_j - x_ij)``

with one random dimension ``j``, a random partner ``k != i``, ``phi_ij`` uniform
in ``[-1, 1]``, and ``psi_ij`` uniform in ``[0, C]`` (Zhu & Kwong, 2010, GABC
solution search equation). Candidates are clipped to the box after both terms are
added.

Parameters
----------
C
    Upper bound of ``psi``; positive, default ``1.5``.

References
----------
Zhu, G., & Kwong, S. (2010). Gbest-guided artificial bee colony algorithm for
numerical function optimization. *Applied Mathematics and Computation*,
217(7), 3166–3173. https://doi.org/10.1016/j.amc.2010.08.049
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from swarm_seek._validation import require_float
from swarm_seek.types import FloatArray, IntArray
from swarm_seek.variants.base import (
    BaseStrategy,
    Parameter,
    one_dimension_weights,
    partner_indices,
)
from swarm_seek.variants.registry import register_variant

if TYPE_CHECKING:
    from swarm_seek.backends import BackendProtocol
    from swarm_seek.space import Space


class GbestABC(BaseStrategy):
    """Gbest-guided ABC strategy (``variant="gabc"``)."""

    name = "gabc"
    citation = (
        "Zhu & Kwong (2010) Appl. Math. Comput. 217:3166–3173, "
        "doi:10.1016/j.amc.2010.08.049"
    )
    parameters: ClassVar[Mapping[str, Parameter]] = {
        "C": Parameter(1.5, partial(require_float, low=0.0, low_open=True)),
    }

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
        """Move each source along one dimension, pulled toward ``best``."""
        n_pop, n_dim = population.shape
        partners = partner_indices(sources, n_pop, rng)
        phi, dims = one_dimension_weights(sources.size, n_dim, rng)
        psi = rng.uniform(0.0, params["C"], size=sources.size)
        moves = backend.generate_candidates(population, sources, partners, phi)
        pull = psi * (best[dims] - population[sources, dims])
        moves[np.arange(sources.size), dims] += pull
        return space.repair(moves)


register_variant("gabc", GbestABC, replace=True)
