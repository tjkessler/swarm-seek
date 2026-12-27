"""Published ABC results and the settings that reproduce them.

Each :class:`LiteratureOracle` holds one published mean with its experimental
settings. There are two kinds:

* **Matching oracles** have a published mean far above rounding error. The library
  has to land within a factor of :data:`AGREEMENT_FACTOR` of it, from either side.
  Not every cell tells variants apart: on Rosenbrock, for example, every variant ends
  up close to the published values. See the validation page of the documentation.
* **Floor oracles** have a published mean at the rounding floor of the papers'
  ``1 / (1 + f)`` fitness (about ``1e-16``, or reported as 0). They only show that a
  variant converges on Sphere. Every variant passes them, so they say nothing about
  whether its search equation is right.

The matching oracles are all ABC cells of Tables 2 and 3 of Akay & Karaboga (2012) for
the five functions in :mod:`swarm_seek.benchmarks` whose published mean is above
``1e-3`` and whose standard deviation is below three times the mean (beyond that,
one or two outlying runs out of 30 determine the mean). The adaptive ``SF`` rows are
left out because that rule is not implemented.

Papers do not publish random seeds, so agreement is statistical, never exact. All
papers here count the *colony* (employed plus onlooker bees) as the population, so
``pop_size`` is half the published number.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from swarm_seek.abc import ABC
from swarm_seek.benchmarks.functions import (
    ackley,
    griewank,
    rastrigin,
    rosenbrock,
    sphere,
)
from swarm_seek.space import ContinuousSpace
from swarm_seek.types import FloatArray

AGREEMENT_FACTOR = 3.0
FLOOR_BOUND = 1e-12


@dataclass(frozen=True, slots=True)
class LiteratureOracle:
    """One published mean of the best objective value over independent runs.

    Parameters
    ----------
    id
        Key in :data:`~swarm_seek.benchmarks.ORACLES`.
    citation
        Reference to the paper.
    doi
        DOI of the paper.
    locator
        Table and cell that hold the published mean.
    variant
        Name of the ABC variant.
    objective : callable
        Function to minimize.
    bounds
        Search range, one ``(lower, upper)`` pair per dimension.
    pop_size
        Number of food sources.
    limit
        Abandonment limit.
    max_evals
        Evaluations per run.
    n_runs
        Number of runs that the paper averages.
    published_mean
        Mean of the best value over the paper's runs.
    published_std
        Standard deviation of the best value over the paper's runs, if published.
    variant_params
        Parameters of the variant.
    notes
        Known differences from the paper and other remarks.
    """

    id: str
    citation: str
    doi: str
    locator: str
    variant: str
    objective: Callable[[FloatArray], Any]
    bounds: tuple[tuple[float, float], ...]
    pop_size: int
    limit: int
    max_evals: int
    n_runs: int
    published_mean: float
    published_std: float | None = None
    variant_params: Mapping[str, float] = field(default_factory=dict, hash=False)
    notes: str = ""

    @property
    def is_floor(self) -> bool:
        """Whether the published mean is only a rounding floor."""
        return self.published_mean < FLOOR_BOUND

    def run(
        self,
        n_runs: int | None = None,
        *,
        seed0: int = 0,
        max_evals: int | None = None,
    ) -> FloatArray:
        """Return the best value of each run, using seeds ``seed0, seed0 + 1, ...``.

        ``n_runs`` and ``max_evals`` default to the published protocol.
        """
        space = ContinuousSpace(self.bounds)
        params: dict[str, Any] = dict(self.variant_params)
        bests = [
            ABC(
                space,
                variant=self.variant,
                pop_size=self.pop_size,
                limit=self.limit,
                max_evals=self.max_evals if max_evals is None else max_evals,
                seed=seed0 + i,
                **params,
            )
            .minimize(self.objective)
            .fitness
            for i in range(self.n_runs if n_runs is None else n_runs)
        ]
        return np.array(bests, dtype=np.float64)

    def agrees(self, bests: FloatArray) -> bool:
        """Whether the mean of ``bests`` agrees with the published mean.

        They have to lie within a factor of ``AGREEMENT_FACTOR``. If the published mean
        is a rounding floor, the mean of ``bests`` has to be ``1e-12`` or less.
        """
        mean = float(np.mean(bests))
        if self.is_floor:
            return mean <= FLOOR_BOUND
        ratio = mean / self.published_mean
        return 1.0 / AGREEMENT_FACTOR <= ratio <= AGREEMENT_FACTOR


_FUNCTIONS: dict[str, tuple[Callable[[FloatArray], Any], float]] = {
    "sphere": (sphere, 100.0),
    "rosenbrock": (rosenbrock, 2.048),
    "ackley": (ackley, 32.768),
    "griewank": (griewank, 600.0),
    "rastrigin": (rastrigin, 5.12),
}

# (row, function, published mean, published standard deviation). Rows are the three
# parameter sweeps of Tables 2 (Sphere, Rosenbrock, Ackley, Griewank) and 3
# (Rastrigin): MR with SF=1 and limit=200; SF with MR=0 and limit=200; limit alone.
_AKAY_KARABOGA_2012: tuple[tuple[str, str, float, float], ...] = (
    ("MR=0", "rosenbrock", 2.08, 2.44),
    ("MR=0", "griewank", 1.57e-2, 9.06e-3),
    ("MR=0.1", "rosenbrock", 1.96, 2.22),
    ("MR=0.1", "griewank", 2.17e-2, 1.78e-2),
    ("MR=0.3", "rosenbrock", 3.16, 2.35),
    ("MR=0.3", "griewank", 1.93e-2, 1.30e-2),
    ("MR=0.5", "rosenbrock", 3.20, 1.81),
    ("MR=0.5", "griewank", 2.94e-2, 2.47e-2),
    ("MR=0.5", "rastrigin", 3.38e-1, 6.44e-1),
    ("MR=0.7", "rosenbrock", 5.06, 1.69),
    ("MR=0.7", "griewank", 4.00e-2, 3.52e-2),
    ("MR=0.7", "rastrigin", 7.31e-1, 7.23e-1),
    ("MR=0.9", "rosenbrock", 3.66, 1.97),
    ("MR=0.9", "griewank", 5.65e-2, 3.05e-2),
    ("MR=0.9", "rastrigin", 2.68, 1.95),
    ("MR=1", "rosenbrock", 3.97, 2.24),
    ("MR=1", "griewank", 5.61e-2, 3.26e-2),
    ("MR=1", "rastrigin", 3.71, 1.58),
    ("SF=0.7", "rosenbrock", 2.77, 2.26),
    ("SF=0.7", "griewank", 2.00e-2, 1.59e-2),
    ("SF=0.7", "rastrigin", 1.29, 8.95e-1),
    ("SF=0.5", "rosenbrock", 3.22, 2.05),
    ("SF=0.5", "griewank", 3.87e-2, 2.64e-2),
    ("SF=0.5", "rastrigin", 1.73, 1.18),
    ("SF=0.3", "rosenbrock", 3.79, 1.99),
    ("SF=0.3", "griewank", 7.15e-2, 5.92e-2),
    ("SF=0.3", "rastrigin", 11.7, 4.71),
    ("SF=0.1", "rosenbrock", 3.89, 1.49),
    ("SF=0.1", "ackley", 3.05, 4.29),
    ("SF=0.1", "griewank", 6.81e-1, 8.39e-1),
    ("SF=0.1", "rastrigin", 39.4, 14.1),
    ("limit=10", "sphere", 2.00e-1, 3.24e-1),
    ("limit=10", "rosenbrock", 5.28, 1.49),
    ("limit=10", "ackley", 1.82, 5.62e-1),
    ("limit=10", "griewank", 4.25e-1, 1.43e-1),
    ("limit=10", "rastrigin", 6.97, 1.69),
    ("limit=200", "rosenbrock", 1.61, 1.93),
    ("limit=200", "griewank", 1.52e-2, 1.28e-2),
    ("limit=500", "rosenbrock", 2.38, 2.59),
    ("limit=500", "griewank", 2.10e-2, 1.32e-2),
    ("limit=1000", "rosenbrock", 2.15, 2.46),
    ("limit=1000", "griewank", 2.36e-2, 1.98e-2),
    ("limit=3000", "rosenbrock", 2.60, 2.61),
    ("limit=3000", "griewank", 2.50e-2, 1.46e-2),
    ("limit=5000", "rosenbrock", 2.08, 2.54),
    ("limit=5000", "ackley", 5.87e-1, 1.36),
    ("limit=5000", "griewank", 2.59e-2, 2.01e-2),
    ("limit=5000", "rastrigin", 2.02, 3.35),
)


def _akay_karaboga_oracle(
    row: str, function: str, mean: float, std: float, notes: str = ""
) -> LiteratureOracle:
    objective, bound = _FUNCTIONS[function]
    name, value = row.split("=")
    # The paper calls MR=0 with SF=1 "basic" ABC. It labels the limit rows
    # inconsistently, but their limit=200 values are close to that row's.
    basic = name == "limit" or row == "MR=0"
    params = {} if basic else {"MR": 0.0, "SF": 1.0} | {name: float(value)}
    table = 3 if function == "rastrigin" else 2
    return LiteratureOracle(
        id=f"akay_karaboga_2012_t{table}_{function}_{row}",
        citation=(
            "Akay, B., & Karaboga, D. (2012). A modified artificial bee colony "
            "algorithm for real-parameter optimization. Information Sciences, "
            "192, 120–142."
        ),
        doi="10.1016/j.ins.2010.07.015",
        locator=f"Table {table}, {function.capitalize()}, row {row}",
        variant="original" if basic else "mabc",
        objective=objective,
        bounds=((-bound, bound),) * 10,
        pop_size=5,
        limit=int(value) if name == "limit" else 200,
        max_evals=30_000,
        n_runs=30,
        published_mean=mean,
        published_std=std,
        variant_params=params,
        notes=notes
        or (
            "The paper starts some functions from an asymmetric sub-range; runs "
            "here start from the whole search box."
        ),
    )


_FLOOR_NOTE = (
    "Published mean as recorded in Swarm Seek 0.1.0; not checked again against the "
    "paper since."
)

_FLOOR_ORACLES = (
    _akay_karaboga_oracle(
        "MR=0.5", "sphere", 9.63e-17, 5.01e-17, notes="Rounding floor of the paper."
    ),
    LiteratureOracle(
        id="karaboga_akay_2009_t13_sphere",
        citation=(
            "Karaboga, D., & Akay, B. (2009). A comparative study of artificial "
            "bee colony algorithm. Applied Mathematics and Computation, 214(1), "
            "108–132."
        ),
        doi="10.1016/j.amc.2009.03.090",
        locator="Table 13, function No. 3 (Sphere), ABC Mean column",
        variant="original",
        objective=sphere,
        bounds=((-100.0, 100.0),) * 30,
        pop_size=25,
        limit=25 * 30,
        max_evals=500_000,
        n_runs=30,
        published_mean=0.0,
        notes=(
            "Values below 1e-12 are reported as 0. The published population of 50 is "
            f"read as 25 food sources plus 25 onlookers. {_FLOOR_NOTE}"
        ),
    ),
    LiteratureOracle(
        id="zhu_kwong_2010_t3_sphere",
        citation=(
            "Zhu, G., & Kwong, S. (2010). Gbest-guided artificial bee colony "
            "algorithm for numerical function optimization. Applied Mathematics "
            "and Computation, 217(7), 3166–3173."
        ),
        doi="10.1016/j.amc.2010.08.049",
        locator="Table 3, Sphere (f3), D=30, GABC (C=1.5) Mean column",
        variant="gabc",
        objective=sphere,
        bounds=((-100.0, 100.0),) * 30,
        pop_size=40,
        limit=40 * 30,
        max_evals=400_000,
        n_runs=30,
        published_mean=4.176106e-16,
        variant_params={"C": 1.5},
        notes=f"The paper does not state the limit; SN * D is assumed. {_FLOOR_NOTE}",
    ),
    LiteratureOracle(
        id="karaboga_gorkemli_2014_t10_sphere",
        citation=(
            "Karaboga, D., & Gorkemli, B. (2014). A quick artificial bee colony "
            "(qABC) algorithm and its performance on optimization problems. "
            "Applied Soft Computing, 23, 227–238."
        ),
        doi="10.1016/j.asoc.2014.06.035",
        locator="Table 10, Sphere, qABC Mean column (r=1)",
        variant="qabc",
        objective=sphere,
        bounds=((-100.0, 100.0),) * 30,
        pop_size=25,
        limit=25 * 30,
        max_evals=500_000,
        n_runs=30,
        published_mean=0.0,
        variant_params={"r": 1.0},
        notes=f"Values below 1e-15 are reported as 0. {_FLOOR_NOTE}",
    ),
)

ORACLES: Mapping[str, LiteratureOracle] = {
    oracle.id: oracle
    for oracle in (
        *(_akay_karaboga_oracle(*cell) for cell in _AKAY_KARABOGA_2012),
        *_FLOOR_ORACLES,
    )
}
