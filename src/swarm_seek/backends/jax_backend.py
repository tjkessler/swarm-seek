"""JAX execution backend (optional ``swarm-seek[jax]`` extra)."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from typing import Any

import numpy as np
from numpy.typing import NDArray

from swarm_seek.backends._inputs import validate_generate_inputs
from swarm_seek.types import FloatArray


def _moves(pop: Any, sources: Any, partners: Any, weights: Any) -> Any:
    base = pop[sources]
    return base + weights * (base - pop[partners])


@lru_cache(maxsize=1)
def _load() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Return ``(jitted kernel, x64 context manager factory)``."""
    try:
        import jax
    except ImportError as exc:
        msg = (
            "The JAX backend requires the optional dependency 'jax' (with a matching "
            "'jaxlib'). "
            'Install with: pip install "swarm-seek[jax]".'
        )
        raise ImportError(msg) from exc
    # Older JAX releases only have the experimental context manager.
    module = jax if hasattr(jax, "enable_x64") else import_module("jax.experimental")
    return jax.jit(_moves), module.enable_x64


class JaxBackend:
    """JAX implementation of :class:`BackendProtocol`.

    Arrays cross the host/device boundary on every call, so this backend is
    meant for checking parity and for experiments, not for speeding up small
    colonies. Double precision is enabled only around the computation; the
    process-wide JAX configuration is left alone. Requires
    ``pip install "swarm-seek[jax]"`` and is never selected by ``"auto"``.
    """

    name = "jax"

    def __init__(self) -> None:
        _load()

    def generate_candidates(
        self,
        population: FloatArray,
        source_indices: NDArray[np.integer[Any]],
        partner_indices: NDArray[np.integer[Any]],
        phi: FloatArray,
    ) -> FloatArray:
        """Return unrepaired moves; see :class:`BackendProtocol`."""
        arrays = validate_generate_inputs(
            population, source_indices, partner_indices, phi
        )
        kernel, enable_x64 = _load()
        with enable_x64(True):
            # ``np.array`` copies: JAX buffers are exposed as read-only views.
            return np.array(kernel(*arrays), dtype=np.float64)
