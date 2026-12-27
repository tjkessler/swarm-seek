"""Box-bounded continuous search space."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from swarm_seek._validation import (
    MAX_MAGNITUDE,
    check_sample_arguments,
    require_points,
    to_floats,
)
from swarm_seek.errors import BoundsError
from swarm_seek.types import FloatArray, SpaceKind


class ContinuousSpace:
    """Axis-aligned continuous box bounds.

    Parameters
    ----------
    bounds
        Per-dimension ``(lower, upper)`` pairs, either as a sequence of length
        ``n_dim`` or as an array of shape ``(n_dim, 2)``.

    Raises
    ------
    BoundsError
        If bounds are empty, non-finite, or larger than ``1e150`` in magnitude, or
        if any ``lower >= upper``.
    """

    kind: SpaceKind = "continuous"

    def __init__(self, bounds: Sequence[Sequence[float]] | FloatArray) -> None:
        try:
            array = to_floats(bounds)
        except ValueError as exc:
            msg = f"bounds must be numeric (lower, upper) pairs: {exc}"
            raise BoundsError(msg) from exc
        if array.ndim != 2 or array.shape[1] != 2:
            msg = (
                "bounds must be a sequence of (lower, upper) pairs or an array "
                f"of shape (n_dim, 2); got shape {array.shape}."
            )
            raise BoundsError(msg)
        if array.shape[0] == 0:
            msg = "bounds must contain at least one dimension."
            raise BoundsError(msg)
        if not np.all(np.isfinite(array)):
            msg = "bounds must contain only finite values."
            raise BoundsError(msg)
        lower = array[:, 0]
        upper = array[:, 1]
        if np.any(lower >= upper):
            bad = np.nonzero(lower >= upper)[0]
            msg = (
                "each lower bound must be strictly less than its upper bound; "
                f"invalid dimensions: {bad.tolist()}."
            )
            raise BoundsError(msg)
        if np.any(np.abs(array) > MAX_MAGNITUDE):
            msg = f"bounds must not exceed {MAX_MAGNITUDE:g} in magnitude."
            raise BoundsError(msg)
        self._lower = lower
        self._upper = upper

    def __repr__(self) -> str:
        pairs = list(zip(self._lower.tolist(), self._upper.tolist(), strict=True))
        if len(pairs) > 5:
            return f"<ContinuousSpace: {len(pairs)} dimensions>"
        return f"ContinuousSpace({pairs})"

    @property
    def n_dim(self) -> int:
        """Number of decision variables."""
        return int(self._lower.size)

    @property
    def lower(self) -> FloatArray:
        """Lower bounds, shape ``(n_dim,)``."""
        return self._lower.copy()

    @property
    def upper(self) -> FloatArray:
        """Upper bounds, shape ``(n_dim,)``."""
        return self._upper.copy()

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        """Draw ``n`` uniform samples inside the box.

        Parameters
        ----------
        n
            Number of candidates (must be ``>= 1``).
        rng
            NumPy Generator used for sampling.

        Returns
        -------
        FloatArray
            Array of shape ``(n, n_dim)``.

        Raises
        ------
        BoundsError
            If ``n < 1``.
        TypeError
            If ``rng`` is not a :class:`numpy.random.Generator`.
        """
        check_sample_arguments(n, rng)
        return rng.uniform(low=self._lower, high=self._upper, size=(n, self.n_dim))

    def repair(self, x: FloatArray) -> FloatArray:
        """Clip candidates to the box.

        Parameters
        ----------
        x
            Points with shape ``(n_dim,)`` or ``(n, n_dim)``.

        Returns
        -------
        FloatArray
            Clipped copy with the same shape as ``x`` (as ``float64``).

        Raises
        ------
        BoundsError
            If shape is wrong or any coordinate is NaN.
        """
        array = require_points(x, self.n_dim)
        if np.any(np.isnan(array)):
            msg = "cannot repair NaN coordinates."
            raise BoundsError(msg)
        return np.clip(array, self._lower, self._upper)

    def validate(self, x: FloatArray) -> None:
        """Require points to already lie inside the box.

        Parameters
        ----------
        x
            Points with shape ``(n_dim,)`` or ``(n, n_dim)``.

        Raises
        ------
        BoundsError
            If shape is wrong or any coordinate is NaN or outside the box.
        """
        array = require_points(x, self.n_dim)
        inside = (array >= self._lower) & (array <= self._upper)
        if not np.all(inside):
            msg = "one or more coordinates lie outside the box bounds."
            raise BoundsError(msg)
