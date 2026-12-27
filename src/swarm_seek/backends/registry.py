"""Backend lookup by name."""

from __future__ import annotations

import sys
import warnings
from importlib.util import find_spec
from typing import get_args

from swarm_seek.backends.jax_backend import JaxBackend
from swarm_seek.backends.numba_backend import NumbaBackend
from swarm_seek.backends.numpy_backend import NumpyBackend
from swarm_seek.backends.protocol import BackendProtocol
from swarm_seek.errors import UnknownBackendError
from swarm_seek.types import BackendName


def _auto_backend() -> BackendProtocol:
    if find_spec("numba") is None:
        return NumpyBackend()
    try:
        return NumbaBackend()
    except Exception as exc:  # a broken optional extra must not break "auto"
        level, frame = 1, sys._getframe()
        while frame.f_back and frame.f_globals.get("__name__", "").startswith(
            "swarm_seek."
        ):
            level, frame = level + 1, frame.f_back
        warnings.warn(
            f"backend='auto' is using NumPy because Numba failed to load: "
            f"{exc.__cause__ or exc!r}",
            RuntimeWarning,
            stacklevel=level,  # the first caller outside this package
        )
        return NumpyBackend()


def get_backend(name: BackendName | str = "numpy") -> BackendProtocol:
    """Return a backend instance by name.

    Parameters
    ----------
    name
        ``"numpy"`` (default), ``"numba"``, ``"jax"``, or ``"auto"``.

        ``"auto"`` uses Numba when it is installed and loads correctly,
        otherwise NumPy. JAX is never selected by ``"auto"``.

    Returns
    -------
    BackendProtocol
        Backend instance.

    Raises
    ------
    UnknownBackendError
        If ``name`` is not a known backend.
    ImportError
        If ``"numba"`` / ``"jax"`` is requested but the extra is missing.
    """
    if name == "auto":
        return _auto_backend()
    if name == "numpy":
        return NumpyBackend()
    if name == "numba":
        return NumbaBackend()
    if name == "jax":
        return JaxBackend()
    available = ", ".join(repr(a) for a in get_args(BackendName))
    msg = f"Unknown backend {name!r}; available: {available}."
    raise UnknownBackendError(msg)
