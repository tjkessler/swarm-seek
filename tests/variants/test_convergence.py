"""Compare convergence with an independent bee-by-bee reference.

Every continuous variant is run on two functions, with the library and with the
reference. Its results must be closer to the reference of the same variant than to those
of the other three. The functions and the budget were chosen so that this hardly depends
on the seeds: it held in more than 99.9% of the checks with resampled runs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reference_abc import run_reference
from swarm_seek import ABC, ContinuousSpace
from swarm_seek.benchmarks import ackley, rastrigin

VARIANTS = ("original", "gabc", "qabc", "mabc")
PROBLEMS = ((ackley, 32.768), (rastrigin, 5.12))
N_DIM, MAX_EVALS, N_RUNS = 10, 4_000, 30


def _profile(run: Callable[..., float]) -> np.ndarray:
    """Return the mean order of magnitude of the result on each problem."""
    return np.array(
        [
            np.mean([np.log10(run(f, [(-b, b)] * N_DIM, s)) for s in range(N_RUNS)])
            for f, b in PROBLEMS
        ]
    )


@pytest.fixture(scope="module")
def references() -> dict[str, np.ndarray]:
    def profile(variant: str) -> np.ndarray:
        return _profile(
            lambda objective, bounds, seed: run_reference(
                variant,
                objective,
                bounds,
                n_sources=20,
                limit=200,
                max_evals=MAX_EVALS,
                seed=seed,
            )
        )

    return {variant: profile(variant) for variant in VARIANTS}


@pytest.mark.parametrize("variant", VARIANTS)
def test_library_converges_like_the_same_variant(
    variant: str, references: dict[str, np.ndarray]
) -> None:
    def run(objective: Any, bounds: Any, seed: int) -> float:
        colony = ABC(
            ContinuousSpace(bounds), variant=variant, max_evals=MAX_EVALS, seed=seed
        )
        return colony.minimize(objective).fitness

    library = _profile(run)
    distances = {
        name: float(np.linalg.norm(library - reference))
        for name, reference in references.items()
    }
    assert min(distances, key=distances.__getitem__) == variant, distances
