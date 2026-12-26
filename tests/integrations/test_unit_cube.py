"""Tests for the colony that the adapters share."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import pytest

from swarm_seek import ContinuousSpace
from swarm_seek.colony import Colony
from swarm_seek.integrations._unit_cube import max_idle_batches, unit_cube_colony
from swarm_seek.variants import OriginalABC, Parameter, register_variant


@pytest.mark.parametrize(("limit", "batches"), [(5, 100), (240, 480), (10**9, 2_000)])
def test_idle_batches_leave_time_for_scouts(limit: int, batches: int) -> None:
    colony = Colony(ContinuousSpace([(0.0, 1.0)]), limit=limit)
    assert max_idle_batches(colony) == batches


def test_variant_parameters_are_converted_once() -> None:
    """A custom variant's checker may convert its value, for example from percent."""
    received = []

    class Percent(OriginalABC):
        name = "percent"
        parameters: ClassVar[Mapping[str, Parameter]] = {
            "rate": Parameter(50.0, lambda name, value: value / 100.0)
        }

        def propose(self, *args: Any, **context: Any) -> Any:
            received.append(context["params"]["rate"])
            return super().propose(*args, **context)

    register_variant("percent", Percent)
    options: dict[str, Any] = {"variant": "percent", "max_iters": 1}
    for params in (None, {"rate": 20.0}):
        colony = unit_cube_colony(1, variant_params=params, **options)
        for _ in range(3):  # the initial batch, employed bees, and onlookers
            colony.tell(colony.ask()[:, 0])
    assert received == [0.5, 0.5, 0.2, 0.2]
