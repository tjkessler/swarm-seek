"""Tests for typed Swarm Seek exceptions."""

from __future__ import annotations

import pytest

from swarm_seek import errors


@pytest.mark.parametrize("name", errors.__all__)
def test_every_error_is_a_swarm_seek_error(name: str) -> None:
    error = getattr(errors, name)
    assert issubclass(error, errors.SwarmSeekError)
    assert str(error("what went wrong")) == "what went wrong"


@pytest.mark.parametrize(
    ("error", "builtin"),
    [
        (errors.BoundsError, ValueError),
        (errors.FitnessError, ValueError),
        (errors.ParameterError, ValueError),
        (errors.SolutionValidationError, ValueError),
        (errors.TellShapeError, ValueError),
        (errors.UnknownBackendError, KeyError),
        (errors.UnknownVariantError, KeyError),
    ],
)
def test_errors_match_builtin_types(
    error: type[Exception], builtin: type[Exception]
) -> None:
    assert issubclass(error, builtin)
