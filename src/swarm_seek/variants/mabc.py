"""Modified Artificial Bee Colony (MABC).

Perturbs each dimension ``j`` independently with probability ``MR`` instead of
always perturbing exactly one:

``v_ij = x_ij + phi_ij (x_ij - x_kj)  if R_ij < MR,  else x_ij``

with ``R_ij`` uniform in ``[0, 1]``, ``phi_ij`` uniform in ``[-SF, SF]``, and one
random partner ``k != i`` per candidate (Akay & Karaboga, 2012, Eq. (5)).
Candidates that leave the box are clipped to it.

If no dimension is selected, one is chosen at random. The paper does not spell
this rule out, but its ``MR = 0`` setting is described as basic ABC with "just one
parameter" changed (Section 5.1), which this rule reproduces.

The paper's adaptive scaling factor (Eq. (6), Rechenberg's 1/5 rule) is not
implemented; ``SF`` stays fixed during a run.

Parameters
----------
MR
    Modification rate in ``[0, 1]``; default ``0.4``.
SF
    Scaling factor for ``phi``; positive, default ``1.0``.

References
----------
Akay, B., & Karaboga, D. (2012). A modified artificial bee colony algorithm
for real-parameter optimization. *Information Sciences*, 192, 120–142.
https://doi.org/10.1016/j.ins.2010.07.015
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from swarm_seek._validation import require_float
from swarm_seek.types import FloatArray, IntArray
from swarm_seek.variants.base import BaseStrategy, Parameter, partner_indices
from swarm_seek.variants.registry import register_variant

if TYPE_CHECKING:
    from swarm_seek.backends import BackendProtocol
    from swarm_seek.space import Space


def modification_mask(
    n_moves: int,
    n_dim: int,
    rng: np.random.Generator,
    *,
    mr: float,
) -> NDArray[np.bool_]:
    """Return an ``(n_moves, n_dim)`` mask with at least one ``True`` per row."""
    mask = rng.random((n_moves, n_dim)) < mr
    empty = np.nonzero(~np.any(mask, axis=1))[0]
    mask[empty, rng.integers(0, n_dim, size=empty.size)] = True
    return mask


class ModifiedABC(BaseStrategy):
    """Modified ABC strategy (``variant="mabc"``)."""

    name = "mabc"
    citation = (
        "Akay & Karaboga (2012) Inf. Sci. 192:120–142, doi:10.1016/j.ins.2010.07.015"
    )
    parameters: ClassVar[Mapping[str, Parameter]] = {
        "MR": Parameter(0.4, partial(require_float, low=0.0, high=1.0)),
        "SF": Parameter(1.0, partial(require_float, low=0.0, low_open=True)),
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
        """Move each source along a random subset of dimensions."""
        del best
        n_pop, n_dim = population.shape
        partners = partner_indices(sources, n_pop, rng)
        mask = modification_mask(sources.size, n_dim, rng, mr=params["MR"])
        phi = np.zeros(mask.shape, dtype=np.float64)
        phi[mask] = rng.uniform(
            -params["SF"], params["SF"], size=np.count_nonzero(mask)
        )
        moves = backend.generate_candidates(population, sources, partners, phi)
        return space.repair(moves)


register_variant("mabc", ModifiedABC, replace=True)
