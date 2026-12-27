"""Argument checks shared by the whole package."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from swarm_seek.errors import BoundsError, ParameterError

if TYPE_CHECKING:  # ``types`` uses this module, so a normal import would be circular
    from swarm_seek.types import FloatArray, IntArray

# Squared distances between points, and steps of any allowed size, have to stay finite.
MAX_MAGNITUDE = 1e150

# Types that NumPy would convert to a float.
_NOT_REAL = (str, bytes, np.complexfloating, np.datetime64, np.timedelta64)


def require_int(name: str, value: Any, *, minimum: int) -> int:
    """Return ``value`` as an ``int`` that is ``>= minimum``.

    Integral floats such as ``1e5`` are accepted; booleans and fractional values
    are rejected rather than silently truncated.
    """
    number: int | None = None
    if not isinstance(value, bool | np.bool_):
        try:
            if int(value) == value:
                number = int(value)
        except (TypeError, ValueError, OverflowError):
            number = None
    if number is None:
        msg = f"{name} must be an integer; got {value!r}."
        raise ParameterError(msg)
    if number < minimum:
        msg = f"{name} must be >= {minimum}; got {number}."
        raise ParameterError(msg)
    return number


def require_float(
    name: str,
    value: Any,
    *,
    low: float,
    high: float = MAX_MAGNITUDE,
    low_open: bool = False,
) -> float:
    """Return ``value`` as a float inside ``[low, high]``.

    ``low_open`` makes the lower bound exclusive.
    """
    interval = f"{'(' if low_open else '['}{low:g}, {high:g}]"
    try:
        invalid = isinstance(value, (bool, np.bool_, *_NOT_REAL))
        number = math.nan if invalid else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    above_low = number > low if low_open else number >= low
    if not (math.isfinite(number) and above_low and number <= high):
        msg = f"{name} must be a finite number in {interval}; got {value!r}."
        raise ParameterError(msg)
    return number


def require_choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    """Return ``value`` if it is one of ``choices``."""
    if not isinstance(value, str) or value not in choices:
        options = ", ".join(repr(choice) for choice in choices)
        msg = f"{name} must be one of {options}; got {value!r}."
        raise ParameterError(msg)
    return value


def to_floats(values: Any) -> FloatArray:
    """Return ``values`` as a new ``float64`` array.

    Raises ``ValueError`` for anything but real numbers, including ``None``, text, and
    complex values, which NumPy would convert.
    """
    try:
        if isinstance(values, np.ma.MaskedArray) and np.any(values.mask):
            raise TypeError("got masked values")
        array = np.asarray(values)
        if array.dtype.kind in "SUT":
            raise TypeError("got text")
        if array.dtype.kind in "cmM":  # complex numbers and dates
            raise TypeError(f"got values of type {array.dtype}")
        if array.dtype == object:
            for value in array.flat:
                if value is None or isinstance(value, _NOT_REAL):
                    raise TypeError(f"got {value!r}")
        return array.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(str(exc)) from exc


def to_indices(values: Any) -> IntArray:
    """Return ``values`` as a new ``int64`` array, or raise ``ValueError``.

    Fractions are rejected rather than silently truncated.
    """
    array = np.asarray(values)
    if array.size and array.dtype.kind not in "iu":
        raise ValueError(f"expected integers; got an array of {array.dtype}")
    return array.astype(np.int64)


def check_sample_arguments(n: int, rng: Any) -> None:
    """Check the arguments of ``Space.sample``."""
    if not isinstance(rng, np.random.Generator):
        msg = "rng must be a numpy.random.Generator."
        raise TypeError(msg)
    if n < 1:
        msg = f"n must be >= 1; got {n}."
        raise BoundsError(msg)


def require_points(x: FloatArray, n_dim: int) -> FloatArray:
    """Return ``x`` as floats of shape ``(n_dim,)`` or ``(n >= 1, n_dim)``."""
    try:
        points = to_floats(x)
    except ValueError as exc:
        msg = f"points must be real numbers: {exc}"
        raise BoundsError(msg) from exc
    if points.ndim not in (1, 2) or points.shape[-1] != n_dim or points.shape[0] == 0:
        msg = f"expected shape ({n_dim},) or (n >= 1, {n_dim}); got {points.shape}."
        raise BoundsError(msg)
    return points
