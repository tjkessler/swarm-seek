"""Numba execution backend (optional ``swarm-seek[numba]`` extra)."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from swarm_seek.backends._inputs import validate_generate_inputs
from swarm_seek.types import FloatArray

Kernel = Callable[[FloatArray, Any, Any, FloatArray], FloatArray]


def _moves(  # pragma: no cover - runs compiled, out of coverage's sight
    pop: FloatArray, sources: Any, partners: Any, weights: FloatArray
) -> FloatArray:
    n_moves, n_dim = weights.shape
    out = np.empty((n_moves, n_dim), dtype=np.float64)
    for m in range(n_moves):
        s = sources[m]
        k = partners[m]
        for j in range(n_dim):
            out[m, j] = pop[s, j] + weights[m, j] * (pop[s, j] - pop[k, j])
    return out


def _read_only(array: FloatArray) -> FloatArray:
    """Return a contiguous read-only view (a type of its own to Numba)."""
    view = np.ascontiguousarray(array).view()
    view.flags.writeable = False
    return view


@lru_cache(maxsize=1)
def _compiled_moves() -> Kernel:
    """Return the JIT kernel, compiling it (or loading it from cache) once."""
    try:
        from numba import njit
    except ImportError as exc:
        msg = (
            "The Numba backend requires the optional dependency 'numba'. "
            'Install with: pip install "swarm-seek[numba]".'
        )
        raise ImportError(msg) from exc
    try:
        kernel: Kernel = njit(cache=True)(_moves)
    except RuntimeError:
        # Numba refuses to cache when no cache directory is writable, for example
        # in a read-only container. Compile for this process only.
        kernel = njit(_moves)
    # Compile for the argument types that ``generate_candidates`` passes.
    index = np.zeros(1, dtype=np.int64)
    kernel(_read_only(np.zeros((1, 1))), index, index, np.zeros((1, 1)))
    return kernel


class NumbaBackend:
    """Numba-JIT implementation of :class:`BackendProtocol`.

    Constructing the first instance in a process compiles the kernel (or loads
    it from Numba's cache), so any Numba failure surfaces here rather than in the
    middle of a run. Requires ``pip install "swarm-seek[numba]"``.
    """

    name = "numba"

    def __init__(self) -> None:
        _compiled_moves()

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
        return _compiled_moves()(_read_only(pop), sources, partners, weights)
