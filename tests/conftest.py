"""Shared fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from swarm_seek.variants import registry


@pytest.fixture(autouse=True)
def _restore_variant_registry() -> Iterator[None]:
    """Undo variant registrations made by a test."""
    saved = dict(registry._REGISTRY)
    yield
    registry._REGISTRY.clear()
    registry._REGISTRY.update(saved)
