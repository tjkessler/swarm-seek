"""Typed exceptions for Swarm Seek."""

from __future__ import annotations


class SwarmSeekError(Exception):
    """Base exception for all Swarm Seek errors."""


class ParameterError(SwarmSeekError, ValueError):
    """Raised for invalid or unknown parameters of colonies, variants, and adapters."""


class SolutionValidationError(SwarmSeekError, ValueError):
    """Raised when a :class:`~swarm_seek.Solution` is invalid."""


class BoundsError(SwarmSeekError, ValueError):
    """Raised for invalid bounds, points outside them, and arrays of the wrong shape."""


class TellShapeError(SwarmSeekError, ValueError):
    """Raised when ``tell`` fitnesses do not match the last ``ask`` batch."""


class FitnessError(SwarmSeekError, ValueError):
    """Raised when ``tell`` receives a value that is infinitely good or not a number."""


class UnknownVariantError(SwarmSeekError, KeyError):
    """Raised when a variant name is not registered."""

    # ``KeyError`` renders its message with ``repr``; show it as plain text.
    __str__ = Exception.__str__


class UnknownBackendError(SwarmSeekError, KeyError):
    """Raised when there is no backend with the given name."""

    __str__ = Exception.__str__
