"""Permutation search space for combinatorial ABC."""

from __future__ import annotations

import numpy as np

from swarm_seek._validation import check_sample_arguments, require_int, require_points
from swarm_seek.errors import BoundsError
from swarm_seek.types import FloatArray, SpaceKind


class PermutationSpace:
    """Search space of length-``n`` permutations of ``{0, …, n-1}``.

    Candidates are stored as ``float64`` rows whose values are the integer
    city/index codes; cast to ``int`` before indexing with them.
    Sampling draws uniform random permutations; ``repair`` restores a valid
    permutation by ranking codes, breaking ties from left to right.

    Parameters
    ----------
    n
        Permutation length (``n_dim``); must be ``>= 2``.
    """

    kind: SpaceKind = "permutation"

    def __init__(self, n: int) -> None:
        self._n = require_int("PermutationSpace length n", n, minimum=2)

    def __repr__(self) -> str:
        return f"PermutationSpace({self._n})"

    @property
    def n_dim(self) -> int:
        """Permutation length."""
        return self._n

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        """Draw ``n`` independent uniform random permutations.

        Parameters
        ----------
        n
            Number of candidates (must be ``>= 1``).
        rng
            NumPy Generator used for sampling.

        Returns
        -------
        FloatArray
            Array of shape ``(n, n_dim)`` with float64 integer codes.

        Raises
        ------
        BoundsError
            If ``n < 1``.
        TypeError
            If ``rng`` is not a :class:`numpy.random.Generator`.
        """
        check_sample_arguments(n, rng)
        out = np.empty((n, self._n), dtype=np.float64)
        base = np.arange(self._n, dtype=np.float64)
        for i in range(n):
            out[i] = rng.permutation(base)
        return out

    def repair(self, x: FloatArray) -> FloatArray:
        """Project rows to permutations via argsort ranking.

        For each row, ``argsort(argsort(row))`` yields a permutation of
        ``0 … n-1`` that preserves the relative order of codes. Rows that are
        already permutations are returned unchanged.

        Raises
        ------
        BoundsError
            If shape is wrong or any code is NaN.
        """
        array = require_points(x, self.n_dim)
        if np.any(np.isnan(array)):
            msg = "cannot repair NaN codes."
            raise BoundsError(msg)
        order = np.argsort(array, axis=-1, kind="stable")
        return np.argsort(order, axis=-1).astype(np.float64)

    def validate(self, x: FloatArray) -> None:
        """Raise ``BoundsError`` if ``x`` is not a valid permutation batch."""
        array = require_points(x, self.n_dim)
        rows = array.reshape(-1, self._n)
        valid = np.all(np.sort(rows, axis=1) == np.arange(self._n), axis=1)
        if not np.all(valid):
            row = int(np.argmin(valid))
            msg = (
                f"row {row} is not a permutation of 0..{self._n - 1}; "
                f"got {rows[row].tolist()}."
            )
            raise BoundsError(msg)
