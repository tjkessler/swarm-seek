"""Quick Artificial Bee Colony (qABC).

Employed and scout bees behave as in Original ABC. An onlooker first
roulette-selects a food source ``m``, then searches from the best source in the
neighborhood of ``m``:

``v_j = x_best,j + phi_j (x_best,j - x_kj)``

with one random dimension ``j``, a random partner ``k != best``, and ``phi_j``
uniform in ``[-1, 1]``. The candidate competes with that neighborhood-best source.

The neighborhood of ``m`` is ``{i : d(m, i) <= r * md_m}``, where ``d`` is the
Euclidean distance and ``md_m`` its mean from ``x_m`` to the other ``SN - 1``
sources (Karaboga & Gorkemli, 2014, Eqs. (6)-(8)). It always contains ``m``, so
``r = 0`` reduces to Original ABC as long as no two sources coincide.

Finding the neighborhoods costs ``O(SN^2 * D)`` per cycle in the worst case.

Parameters
----------
r
    Neighborhood radius factor; non-negative, default ``1.0``.

References
----------
Karaboga, D., & Gorkemli, B. (2014). A quick artificial bee colony (qABC)
algorithm and its performance on optimization problems. *Applied Soft
Computing*, 23, 227–238. https://doi.org/10.1016/j.asoc.2014.06.035
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any, ClassVar

import numpy as np

from swarm_seek._validation import require_float
from swarm_seek.types import FloatArray, IntArray
from swarm_seek.variants.base import Parameter, require_colony_arrays
from swarm_seek.variants.original import OriginalABC
from swarm_seek.variants.registry import register_variant


def neighborhood_indices(population: FloatArray, source: int, *, r: float) -> IntArray:
    """Return the food sources in the neighborhood of ``source``."""
    distances = np.linalg.norm(population - population[source], axis=1)
    mean_distance = np.sum(distances) / (population.shape[0] - 1)
    members: IntArray = np.nonzero(distances <= r * mean_distance)[0]
    return members


def neighborhood_best(
    population: FloatArray, fitness: FloatArray, source: int, *, r: float, sense: str
) -> int:
    """Return the best food source in the neighborhood of ``source``."""
    members = neighborhood_indices(population, source, r=r)
    cost = fitness[members] if sense == "minimize" else -fitness[members]
    return int(members[np.argmin(cost)])


class QuickABC(OriginalABC):
    """Quick ABC strategy (``variant="qabc"``)."""

    name = "qabc"
    citation = (
        "Karaboga & Gorkemli (2014) Appl. Soft Comput. 23:227–238, "
        "doi:10.1016/j.asoc.2014.06.035"
    )
    parameters: ClassVar[Mapping[str, Parameter]] = {
        "r": Parameter(1.0, partial(require_float, low=0.0)),
    }

    def onlooker_step(
        self,
        population: FloatArray,
        fitness: FloatArray,
        rng: np.random.Generator,
        *,
        params: Mapping[str, Any],
        **context: Any,
    ) -> tuple[IntArray, FloatArray]:
        """Propose candidates around each selected source's neighborhood best."""
        require_colony_arrays(population, fitness)
        sense = params["sense"]
        regions = self.select_sources(fitness, rng, sense=sense)
        selected, positions = np.unique(regions, return_inverse=True)
        bests = [
            neighborhood_best(population, fitness, int(m), r=params["r"], sense=sense)
            for m in selected
        ]
        sources = np.array(bests, dtype=np.int64)[positions]
        candidates = self.propose(population, sources, rng, params=params, **context)
        return sources, candidates


register_variant("qabc", QuickABC, replace=True)
