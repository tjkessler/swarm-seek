"""Original Artificial Bee Colony (ABC).

Search equation, used by employed and onlooker bees:

``v_ij = x_ij + phi_ij (x_ij - x_kj)``

with one random dimension ``j``, a random partner ``k != i``, and ``phi_ij``
uniform in ``[-1, 1]`` (Eq. (2) as restated in Akay & Karaboga, 2012). Candidates
that leave the box are clipped to it.

References
----------
Karaboga, D. (2005). *An Idea Based on Honey Bee Swarm for Numerical
Optimization.* Technical Report TR06, Erciyes University.

Karaboga, D., & Basturk, B. (2007). A powerful and efficient algorithm for
numerical function optimization: artificial bee colony (ABC) algorithm.
*Journal of Global Optimization*, 39(3), 459–471.
https://doi.org/10.1007/s10898-007-9149-x
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from swarm_seek.types import FloatArray, IntArray
from swarm_seek.variants.base import (
    BaseStrategy,
    one_dimension_weights,
    partner_indices,
)
from swarm_seek.variants.registry import register_variant

if TYPE_CHECKING:
    from swarm_seek.backends import BackendProtocol
    from swarm_seek.space import Space


class OriginalABC(BaseStrategy):
    """Original ABC strategy (``variant="original"``)."""

    name = "original"
    citation = (
        "Karaboga (2005) TR06; Karaboga & Basturk (2007) "
        "J. Glob. Optim. 39:459–471, doi:10.1007/s10898-007-9149-x"
    )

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
        """Move each source along one dimension relative to a partner."""
        del best, params
        n_pop, n_dim = population.shape
        partners = partner_indices(sources, n_pop, rng)
        phi, _ = one_dimension_weights(sources.size, n_dim, rng)
        moves = backend.generate_candidates(population, sources, partners, phi)
        return space.repair(moves)


register_variant("original", OriginalABC, replace=True)
