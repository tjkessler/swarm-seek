"""Check every variant's proposals against its published search equation.

The tests of whole steps draw the same random numbers as the strategy from an
identically seeded generator and recompute every candidate with scalar arithmetic.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from swarm_seek import ContinuousSpace, PermutationSpace
from swarm_seek.backends import NumpyBackend
from swarm_seek.variants import get_variant
from swarm_seek.variants.cabc import insertion, swap
from swarm_seek.variants.mabc import modification_mask
from swarm_seek.variants.qabc import neighborhood_best, neighborhood_indices

N_POP, N_DIM, SEED = 7, 4, 123
WIDE = ContinuousSpace([(-1e6, 1e6)] * N_DIM)  # wide enough that nothing is clipped


@pytest.fixture
def colony() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(99)
    return {
        "population": rng.uniform(-5.0, 5.0, size=(N_POP, N_DIM)),
        "fitness": rng.uniform(0.0, 3.0, size=N_POP),  # below and above 1
        "best": rng.uniform(-5.0, 5.0, size=N_DIM),
    }


def _step(
    variant: str,
    phase: str,
    colony: dict[str, np.ndarray],
    *,
    sense: str = "minimize",
    space: Any = WIDE,
    seed: int = SEED,
    **params: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(sources, candidates)`` of one phase."""
    strategy = get_variant(variant)
    out = getattr(strategy, f"{phase}_step")(
        colony["population"],
        colony["fitness"],
        np.random.default_rng(seed),
        best=colony["best"],
        backend=NumpyBackend(),
        space=space,
        params={**strategy.validate_params(params), "sense": sense, "limit": 100},
    )
    return out if phase == "onlooker" else (np.arange(N_POP), out)


def _replay_sources(
    phase: str, fitness: np.ndarray, rng: np.random.Generator, sense: str
) -> list[int]:
    """Repeat the source selection of ``phase`` with scalar arithmetic."""
    if phase == "employed":
        return list(range(N_POP))
    cost = fitness if sense == "minimize" else -fitness
    amounts = [1 / (1 + c) if c >= 0 else 1 + abs(c) for c in cost]
    p = np.array(amounts) / sum(amounts)
    return rng.choice(N_POP, size=N_POP, replace=True, p=p).tolist()


def _replay_partners(sources: list[int], rng: np.random.Generator) -> list[int]:
    draws = rng.integers(0, N_POP - 1, size=N_POP).tolist()
    return [k + 1 if k >= i else k for i, k in zip(sources, draws, strict=True)]


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
@pytest.mark.parametrize("phase", ["employed", "onlooker"])
@pytest.mark.parametrize(
    ("variant", "params"),
    [("original", {}), ("gabc", {"C": 2.0}), ("qabc", {"r": 0.9})],
)
def test_one_dimension_variants(
    variant: str,
    params: dict[str, float],
    phase: str,
    sense: str,
    colony: dict[str, np.ndarray],
) -> None:
    x, fitness, best = colony["population"], colony["fitness"], colony["best"]
    sources, candidates = _step(variant, phase, colony, sense=sense, **params)

    rng = np.random.default_rng(SEED)
    expected_sources = _replay_sources(phase, fitness, rng, sense)
    if variant == "qabc" and phase == "onlooker":
        pick = min if sense == "minimize" else max
        targets = []
        for m in expected_sources:
            distances = [float(np.sqrt(((x[m] - xi) ** 2).sum())) for xi in x]
            radius = params["r"] * sum(distances) / (N_POP - 1)
            members = [i for i in range(N_POP) if distances[i] <= radius]
            targets.append(pick(members, key=lambda i: fitness[i]))
        unsuitable = "choose another SEED: the neighborhoods must matter, and differ"
        assert targets != expected_sources, unsuitable
        assert len(set(targets)) > 1, unsuitable
        expected_sources = targets
    np.testing.assert_array_equal(sources, expected_sources)

    partners = _replay_partners(expected_sources, rng)
    dims = rng.integers(0, N_DIM, size=N_POP).tolist()
    phi = rng.uniform(-1.0, 1.0, size=N_POP).tolist()
    psi = [0.0] * N_POP
    if variant == "gabc":
        psi = rng.uniform(0.0, params["C"], size=N_POP).tolist()
    for m, (i, k, j) in enumerate(zip(expected_sources, partners, dims, strict=True)):
        assert k != i
        expected = x[i].copy()
        expected[j] += phi[m] * (x[i][j] - x[k][j]) + psi[m] * (best[j] - x[i][j])
        np.testing.assert_allclose(candidates[m], expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("phase", ["employed", "onlooker"])
@pytest.mark.parametrize("params", [{}, {"MR": 0.8, "SF": 2.5}, {"MR": 0.0, "SF": 0.3}])
def test_mabc(
    phase: str, params: dict[str, float], colony: dict[str, np.ndarray]
) -> None:
    x = colony["population"]
    sources, candidates = _step("mabc", phase, colony, **params)
    mr, sf = params.get("MR", 0.4), params.get("SF", 1.0)

    rng = np.random.default_rng(SEED)
    expected_sources = _replay_sources(phase, colony["fitness"], rng, "minimize")
    np.testing.assert_array_equal(sources, expected_sources)
    partners = _replay_partners(expected_sources, rng)
    draws = rng.random((N_POP, N_DIM))
    modified = [[j for j in range(N_DIM) if draws[m, j] < mr] for m in range(N_POP)]
    n_empty = sum(not dims for dims in modified)
    forced = iter(rng.integers(0, N_DIM, size=n_empty).tolist())
    modified = [dims or [next(forced)] for dims in modified]
    phi = iter(rng.uniform(-sf, sf, size=sum(map(len, modified))).tolist())
    for m, (i, k) in enumerate(zip(expected_sources, partners, strict=True)):
        expected = x[i].copy()
        for j in modified[m]:
            expected[j] += next(phi) * (x[i][j] - x[k][j])
        np.testing.assert_allclose(candidates[m], expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("phase", ["employed", "onlooker"])
@pytest.mark.parametrize("operator", ["swap", "insertion"])
def test_cabc(phase: str, operator: str) -> None:
    space = PermutationSpace(N_DIM)
    tours = space.sample(N_POP, np.random.default_rng(1))
    colony = {"population": tours, "fitness": np.arange(1.0, 8.0), "best": tours[0]}
    sources, candidates = _step("cabc", phase, colony, space=space, operator=operator)

    rng = np.random.default_rng(SEED)
    expected_sources = _replay_sources(phase, colony["fitness"], rng, "minimize")
    np.testing.assert_array_equal(sources, expected_sources)
    for m, i in enumerate(expected_sources):
        a, b = rng.choice(N_DIM, size=2, replace=False)
        expected = tours[i].tolist()
        if operator == "swap":
            expected[a], expected[b] = expected[b], expected[a]
        else:
            expected.insert(b, expected.pop(a))
        assert candidates[m].tolist() == expected


@pytest.mark.parametrize("variant", ["original", "gabc", "qabc", "mabc"])
@pytest.mark.parametrize("phase", ["employed", "onlooker"])
def test_candidates_are_clipped_to_the_box(
    variant: str, phase: str, colony: dict[str, np.ndarray]
) -> None:
    space = ContinuousSpace([(-1.0, 1.0)] * N_DIM)
    colony["population"] = np.sign(colony["population"])  # start in the corners
    n_outside = 0
    for seed in range(20):
        unclipped = _step(variant, phase, colony, seed=seed)[1]
        clipped = _step(variant, phase, colony, space=space, seed=seed)[1]
        np.testing.assert_array_equal(clipped, np.clip(unclipped, -1.0, 1.0))
        n_outside += np.count_nonzero(np.abs(unclipped) > 1.0)
    assert n_outside > 0


def test_modification_mask_rate() -> None:
    mask = modification_mask(50_000, 4, np.random.default_rng(0), mr=0.3)
    assert np.all(mask.any(axis=1))
    # Forcing one of four dimensions in empty rows adds 0.7**4 / 4 to the rate.
    np.testing.assert_allclose(mask.mean(axis=0), 0.3 + 0.7**4 / 4, atol=0.01)
    assert modification_mask(9, 4, np.random.default_rng(0), mr=1.0).all()
    zero = modification_mask(9, 4, np.random.default_rng(0), mr=0.0)
    np.testing.assert_array_equal(zero.sum(axis=1), 1)


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
@pytest.mark.parametrize("r", [0.0, 0.5, 1.0, 1.5])
def test_neighborhood_best(r: float, sense: str) -> None:
    rng = np.random.default_rng(0)
    pick = min if sense == "minimize" else max
    for _ in range(50):
        x, fitness = rng.uniform(1.0, 9.0, size=(N_POP, N_DIM)), rng.random(N_POP)
        distances = [math.dist(x[0], xi) for xi in x]
        radius = r * sum(distances) / (N_POP - 1)
        members = [i for i in range(N_POP) if distances[i] <= radius]
        expected = pick(members, key=lambda i: fitness[i])
        assert neighborhood_best(x, fitness, 0, r=r, sense=sense) == expected


def test_neighborhood_radius() -> None:
    # Distances from source 0 are 0, 1, and 10; their mean over two others is 5.5.
    line = np.array([[0.0], [1.0], [10.0]])
    np.testing.assert_array_equal(neighborhood_indices(line, 0, r=0.0), [0])
    np.testing.assert_array_equal(neighborhood_indices(line, 0, r=0.2), [0, 1])
    np.testing.assert_array_equal(neighborhood_indices(line, 0, r=2.0), [0, 1, 2])
    same = np.zeros((3, 2))
    np.testing.assert_array_equal(neighborhood_indices(same, 1, r=1.0), [0, 1, 2])


def test_tour_operators() -> None:
    tour = np.arange(5.0)
    assert swap(tour, 1, 4).tolist() == [0, 4, 2, 3, 1]
    assert insertion(tour, 1, 4).tolist() == [0, 2, 3, 4, 1]
    assert insertion(tour, 3, 0).tolist() == [3, 0, 1, 2, 4]
    assert insertion(tour, 2, 3).tolist() == [0, 1, 3, 2, 4]
    assert tour.tolist() == [0, 1, 2, 3, 4]
    for i in range(5):
        for j in range(5):
            if i != j:
                assert insertion(tour, i, j)[j] == i  # every move changes the tour


def test_random_operator_mixes_swap_and_insertion() -> None:
    space = PermutationSpace(8)
    tours = np.tile(np.arange(8.0), (400, 1))
    strategy = get_variant("cabc")
    out = strategy.employed_step(
        tours,
        np.zeros(400),
        np.random.default_rng(0),
        best=tours[0],
        backend=NumpyBackend(),
        space=space,
        params={"operator": "random", "sense": "minimize"},
    )
    space.validate(out)
    # A swap changes exactly two positions; most insertions change more.
    two_changed = np.count_nonzero((out != tours).sum(axis=1) == 2)
    # Half are swaps; of the insertions, 14 of 56 moves are between neighbors.
    assert 0.55 < two_changed / 400 < 0.70
