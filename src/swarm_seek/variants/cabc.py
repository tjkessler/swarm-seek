"""Combinatorial Artificial Bee Colony for permutation spaces (CABC).

Keeps the employed / onlooker / scout phases of basic ABC and replaces the
continuous search equation with a random edit of the tour, following the idea of
Karaboga & Gorkemli (2011).

.. note::

   This is **not** a reproduction of the published CABC. According to Gorkemli &
   Karaboga (2013), it uses the greedy sub-tour mutation (GSTM) operator. Swarm Seek
   uses two generic operators instead, and its results have not been compared with
   published tables.

Operators
---------
swap
    Exchange the cities at two distinct positions.
insertion
    Remove the city at one position and re-insert it at another.

Parameters
----------
operator
    ``"swap"``, ``"insertion"``, or ``"random"`` (default), which picks one of the
    two with equal probability for every candidate.

References
----------
Karaboga, D., & Gorkemli, B. (2011). A combinatorial Artificial Bee Colony
algorithm for traveling salesman problem. *INISTA 2011*, pp. 50–53.
https://doi.org/10.1109/INISTA.2011.5946125

Gorkemli, B., & Karaboga, D. (2013). Quick combinatorial artificial bee colony (qCABC)
optimization algorithm for TSP. *ISCIM 2013*, pp. 97–101.
https://dspace.epoka.edu.al/handle/1/849
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from swarm_seek._validation import require_choice
from swarm_seek.types import FloatArray, IntArray, SpaceKind
from swarm_seek.variants.base import BaseStrategy, Parameter
from swarm_seek.variants.registry import register_variant

if TYPE_CHECKING:
    from swarm_seek.backends import BackendProtocol
    from swarm_seek.space import Space


def swap(tour: FloatArray, i: int, j: int) -> FloatArray:
    """Return ``tour`` with the cities at positions ``i`` and ``j`` exchanged."""
    out = tour.copy()
    out[i], out[j] = tour[j], tour[i]
    return out


def insertion(tour: FloatArray, i: int, j: int) -> FloatArray:
    """Return ``tour`` with the city at position ``i`` moved to position ``j``."""
    return np.insert(np.delete(tour, i), j, tour[i])


_OPERATORS = {"swap": swap, "insertion": insertion}


class CombinatorialABC(BaseStrategy):
    """Combinatorial ABC strategy (``variant="cabc"``)."""

    name = "cabc"
    citation = (
        "After Karaboga & Gorkemli (2011) INISTA, pp. 50–53, "
        "doi:10.1109/INISTA.2011.5946125 (generic swap/insertion operators)"
    )
    space_kind: SpaceKind = "permutation"
    parameters: ClassVar[Mapping[str, Parameter]] = {
        "operator": Parameter(
            "random", partial(require_choice, choices=(*_OPERATORS, "random"))
        ),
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
        """Edit each selected tour once."""
        del best, backend
        names = [params["operator"]] * sources.size
        if params["operator"] == "random":
            names = rng.choice(list(_OPERATORS), size=sources.size).tolist()
        candidates = np.empty((sources.size, space.n_dim), dtype=np.float64)
        for row, (source, name) in enumerate(zip(sources, names, strict=True)):
            i, j = rng.choice(space.n_dim, size=2, replace=False)
            candidates[row] = _OPERATORS[name](population[source], int(i), int(j))
        return space.repair(candidates)


register_variant("cabc", CombinatorialABC, replace=True)
