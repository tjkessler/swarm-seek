"""Compare the library with published results.

The fast tests use fewer runs than the 30 of the paper and cells with a small relative
spread. ``pytest -m slow`` runs every cell with the full protocol.
"""

from __future__ import annotations

import csv
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from swarm_seek import Solution
from swarm_seek.benchmarks import ORACLES, LiteratureOracle, sphere
from swarm_seek.colony import Colony

MATCHING = [name for name, oracle in ORACLES.items() if not oracle.is_floor]
FLOOR = [name for name, oracle in ORACLES.items() if oracle.is_floor]
T2, T3 = "akay_karaboga_2012_t2_", "akay_karaboga_2012_t3_"
FAST = [
    f"{T2}sphere_limit=10",
    f"{T2}rosenbrock_limit=10",
    f"{T2}ackley_limit=10",
    f"{T2}griewank_limit=10",
    f"{T3}rastrigin_limit=10",
    f"{T2}griewank_MR=1",
    f"{T3}rastrigin_MR=0.9",
    f"{T3}rastrigin_MR=1",
    f"{T3}rastrigin_SF=0.3",
    f"{T3}rastrigin_SF=0.1",
]


# Search ranges in Table 1 of Akay & Karaboga (2012).
BOUNDS = {
    "Sphere": 100.0,
    "Rosenbrock": 2.048,
    "Ackley": 32.768,
    "Griewank": 600.0,
    "Rastrigin": 5.12,
}


def _report(oracle: LiteratureOracle, bests: np.ndarray) -> str:
    return (
        f"{oracle.id}: mean {np.mean(bests):.3g} over {len(bests)} runs, published "
        f"{oracle.published_mean:.3g} ({oracle.locator}, doi:{oracle.doi})"
    )


def test_oracle_metadata() -> None:
    assert len(MATCHING) == 48
    assert len(set(ORACLES.values())) == len(ORACLES)  # hashable and distinct
    assert {ORACLES[name].variant for name in MATCHING} == {"original", "mabc"}
    assert {ORACLES[name].variant for name in FLOOR} == {
        "original",
        "gabc",
        "qabc",
        "mabc",
    }
    for name, oracle in ORACLES.items():
        assert oracle.id == name
        assert oracle.n_runs == 30
        if not oracle.is_floor:
            assert oracle.published_mean > 1e-3
            assert oracle.published_std is not None
            assert oracle.published_std < 3 * oracle.published_mean
            assert (oracle.pop_size, oracle.max_evals) == (5, 30_000)
            _, function, setting = oracle.locator.split(", ")
            assert oracle.bounds == ((-BOUNDS[function], BOUNDS[function]),) * 10
            row, value = setting.removeprefix("row ").split("=")
            if oracle.variant == "mabc":
                expected = {"MR": 0.0, "SF": 1.0, row: float(value)}
                assert oracle.variant_params == expected
            else:
                assert not oracle.variant_params
                assert row == "limit" or (row, value) == ("MR", "0")
            assert oracle.limit == (int(value) if row == "limit" else 200)


def test_results_table_in_the_documentation_matches_the_oracles() -> None:
    path = Path(__file__).parents[2] / "docs" / "source" / "published_results.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(MATCHING)
    for row, name in zip(rows, MATCHING, strict=True):
        oracle = ORACLES[name]
        table, function, setting = oracle.locator.split(", ")
        assert (f"Table {row['Table']}", row["Function"]) == (table, function)
        assert f"row {row['Row']}" == setting
        assert row["Variant"] == oracle.variant
        mean, std = row[f"Published ({oracle.n_runs} runs)"].split(" ± ")
        assert float(mean) == oracle.published_mean
        assert float(std) == oracle.published_std


def test_agreement_is_two_sided() -> None:
    oracle = ORACLES[f"{T3}rastrigin_MR=1"]
    assert oracle.agrees(np.array([oracle.published_mean]))
    assert not oracle.agrees(np.array([oracle.published_mean * 3.1]))
    assert not oracle.agrees(np.array([oracle.published_mean / 3.1]))
    # The mean counts, as in the paper, not the median.
    assert not oracle.agrees(oracle.published_mean * np.array([1.0, 1.0, 10.0]))
    floor = ORACLES[FLOOR[0]]
    assert floor.agrees(np.array([1e-90]))
    assert not floor.agrees(np.array([1e-9]))


def test_run_uses_consecutive_seeds_and_the_given_budget() -> None:
    evaluated = []

    def counting(x: np.ndarray) -> np.ndarray:
        evaluated.append(len(x))
        return sphere(x)

    oracle = dataclasses.replace(ORACLES[FLOOR[0]], objective=counting)
    both = oracle.run(2, seed0=5, max_evals=100)
    assert sum(evaluated) == 200
    assert evaluated[0] == oracle.pop_size == 5
    np.testing.assert_array_equal(
        both, [oracle.run(1, seed0=seed, max_evals=100)[0] for seed in (5, 6)]
    )


@pytest.mark.parametrize("name", FAST)
def test_library_matches_published_mean(name: str) -> None:
    oracle = ORACLES[name]
    # Sphere has the largest relative spread of these cells and needs more runs.
    bests = oracle.run(20 if "sphere" in name else 10)
    assert oracle.agrees(bests), _report(oracle, bests)


@pytest.mark.parametrize("name", FLOOR)
def test_library_converges_on_sphere(name: str) -> None:
    oracle = ORACLES[name]
    bests = oracle.run(1, max_evals=min(oracle.max_evals, 150_000))
    assert oracle.agrees(bests), _report(oracle, bests)


# --- negative controls: these must disagree ----------------------------------


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        (f"{T3}rastrigin_MR=1", {"variant": "original", "variant_params": {}}),
        (f"{T3}rastrigin_MR=1", {"variant": "gabc", "variant_params": {}}),
        (f"{T3}rastrigin_MR=1", {"variant": "qabc", "variant_params": {}}),
        (f"{T3}rastrigin_MR=1", {"variant_params": {"MR": 0.0}}),
        (f"{T3}rastrigin_SF=0.3", {"variant_params": {"MR": 0.0, "SF": 1.0}}),
        (f"{T3}rastrigin_limit=10", {"limit": 100}),
        (f"{T3}rastrigin_limit=10", {"variant": "gabc"}),
    ],
)
def test_wrong_settings_disagree(name: str, changes: dict[str, object]) -> None:
    """These cells discriminate; many others do not (see the validation page)."""
    oracle = dataclasses.replace(ORACLES[name], **changes)
    assert not oracle.agrees(oracle.run(5))


def test_forgetting_the_best_solution_disagrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report the best current food source instead of the best ever evaluated."""

    def best_in_population(self: Colony) -> Solution:
        row = int(np.argmin(self._fitness))
        return Solution(self._population[row], self._fitness[row])

    monkeypatch.setattr(Colony, "best", property(best_in_population))
    oracle = ORACLES[f"{T2}sphere_limit=10"]
    assert not oracle.agrees(oracle.run(5))


# --- full published protocol -------------------------------------------------


def _full_protocol(name: str) -> np.ndarray:
    return ORACLES[name].run()


@pytest.mark.slow
def test_full_protocol_matches_published_means() -> None:
    """Nearly all cells have to agree, and there must be no overall bias.

    Two cells spread so widely that a correct implementation misses each of them in
    more than a quarter of all 30-run repeats. Resampling 1,000 runs per cell gave 45 or
    more agreeing cells in over 99% of repeats, and at most 41 for any wrong variant.
    """
    with ProcessPoolExecutor(4) as pool:
        results = dict(zip(MATCHING, pool.map(_full_protocol, MATCHING), strict=True))
    misses = [
        _report(ORACLES[name], bests)
        for name, bests in results.items()
        if not ORACLES[name].agrees(bests)
    ]
    assert len(misses) <= 3, "\n".join(misses)
    ratios = [np.mean(b) / ORACLES[name].published_mean for name, b in results.items()]
    assert 0.8 < np.exp(np.mean(np.log(ratios))) < 1.25


@pytest.mark.slow
@pytest.mark.parametrize("name", FLOOR)
def test_full_budget_converges_on_sphere(name: str) -> None:
    oracle = ORACLES[name]
    bests = oracle.run()
    assert oracle.agrees(bests), _report(oracle, bests)
