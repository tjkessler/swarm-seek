"""Execution backends for population array operations.

Numba and JAX are imported when their backend is first created, not here.
"""

from swarm_seek.backends.jax_backend import JaxBackend
from swarm_seek.backends.numba_backend import NumbaBackend
from swarm_seek.backends.numpy_backend import NumpyBackend
from swarm_seek.backends.protocol import BackendProtocol
from swarm_seek.backends.registry import get_backend

__all__ = [
    "BackendProtocol",
    "JaxBackend",
    "NumbaBackend",
    "NumpyBackend",
    "get_backend",
]
