"""Optional ecosystem adapters (scikit-learn, Optuna).

Each adapter is imported on first use, so importing this package does not require
either library.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from swarm_seek.integrations.optuna_sampler import ABCSampler
    from swarm_seek.integrations.sklearn import ABCSearchCV

__all__ = ["ABCSampler", "ABCSearchCV"]


if not TYPE_CHECKING:  # otherwise type checkers would accept any name

    def __getattr__(name: str) -> Any:
        if name == "ABCSearchCV":
            from swarm_seek.integrations.sklearn import ABCSearchCV

            return ABCSearchCV
        if name == "ABCSampler":
            from swarm_seek.integrations.optuna_sampler import ABCSampler

            return ABCSampler
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)


def __dir__() -> list[str]:
    # An adapter whose library is missing cannot be loaded. Listing it would break
    # ``help`` and ``inspect``.
    libraries = {"ABCSampler": "optuna", "ABCSearchCV": "sklearn"}
    adapters = {name for name, library in libraries.items() if find_spec(library)}
    return sorted({*globals(), *adapters})
