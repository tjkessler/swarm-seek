"""Tests for the phase logic shared by all variants."""

from __future__ import annotations

import numpy as np
import pytest

from swarm_seek import ContinuousSpace
from swarm_seek.backends import NumpyBackend
from swarm_seek.errors import BoundsError, ParameterError
from swarm_seek.variants import VARIANT_NAMES, OriginalABC, get_variant
from swarm_seek.variants.base import (
    nectar,
    one_dimension_weights,
    partner_indices,
    selection_probabilities,
)


def test_nectar_follows_equation_3() -> None:
    np.testing.assert_allclose(
        nectar(np.array([0.0, 0.25, 1.0, 3.0, -0.5, -2.0]), sense="minimize"),
        [1.0, 0.8, 0.5, 0.25, 1.5, 3.0],
    )


def test_maximization_mirrors_minimization() -> None:
    values = np.array([-1.5, 0.0, 0.8, 7.0])
    np.testing.assert_array_equal(
        nectar(values, sense="maximize"), nectar(-values, sense="minimize")
    )


def test_selection_probabilities_follow_equation_4() -> None:
    probabilities = selection_probabilities(np.array([0.0, 1.0, 3.0]), sense="minimize")
    np.testing.assert_allclose(probabilities, np.array([4.0, 2.0, 1.0]) / 7.0)


def test_infeasible_sources_are_never_selected() -> None:
    probabilities = selection_probabilities(
        np.array([np.inf, 1.0, np.inf]), sense="minimize"
    )
    np.testing.assert_array_equal(probabilities, [0.0, 1.0, 0.0])
    everything = selection_probabilities(np.full(4, -np.inf), sense="maximize")
    np.testing.assert_array_equal(everything, np.full(4, 0.25))


def test_selection_handles_huge_objective_values() -> None:
    probabilities = selection_probabilities(np.full(3, -1.7e308), sense="minimize")
    np.testing.assert_allclose(probabilities, np.full(3, 1.0 / 3.0))


def test_partners_are_uniform_over_the_other_sources() -> None:
    sources = np.full(30_000, 2, dtype=np.int64)
    counts = np.bincount(
        partner_indices(sources, 5, np.random.default_rng(0)), minlength=5
    )
    assert counts[2] == 0
    np.testing.assert_allclose(np.delete(counts, 2) / 30_000, 0.25, atol=0.02)


def test_one_dimension_weights_cover_the_full_range() -> None:
    phi, dims = one_dimension_weights(20_000, 3, np.random.default_rng(0))
    drawn = phi[np.arange(20_000), dims]
    assert np.count_nonzero(phi) == 20_000
    np.testing.assert_allclose(np.bincount(dims) / 20_000, 1 / 3, atol=0.02)
    assert -1.0 <= drawn.min() < -0.99
    assert 0.99 < drawn.max() <= 1.0
    assert abs(drawn.mean()) < 0.02


def test_onlookers_prefer_better_sources() -> None:
    fitness = np.array([0.0, 9.0, 9.0])
    strategy = OriginalABC()
    counts = np.zeros(3)
    rng = np.random.default_rng(0)
    for _ in range(2_000):
        chosen = strategy.select_sources(fitness, rng, sense="minimize")
        assert chosen.shape == (3,)
        counts += np.bincount(chosen, minlength=3)
    np.testing.assert_allclose(counts / 6_000, [10 / 12, 1 / 12, 1 / 12], atol=0.02)


def test_scout_replaces_only_the_most_exhausted_source() -> None:
    space = ContinuousSpace([(2.0, 3.0)] * 2)
    sources, candidates = OriginalABC().scout_step(
        np.array([6, 9, 9, 0]),
        np.random.default_rng(0),
        space=space,
        params={"limit": 5},
    )
    np.testing.assert_array_equal(sources, [1])
    assert candidates.shape == (1, 2)
    space.validate(candidates)


def test_scout_waits_until_trials_exceed_the_limit() -> None:
    sources, candidates = OriginalABC().scout_step(
        np.array([5, 5]),
        np.random.default_rng(0),
        space=ContinuousSpace([(0.0, 1.0)] * 2),
        params={"limit": 5},
    )
    assert sources.shape == (0,)
    assert candidates.shape == (0, 2)


@pytest.mark.parametrize(
    ("variant", "defaults"),
    [
        ("original", {}),
        ("gabc", {"C": 1.5}),
        ("qabc", {"r": 1.0}),
        ("mabc", {"MR": 0.4, "SF": 1.0}),
        ("cabc", {"operator": "random"}),
    ],
)
def test_default_parameters(variant: str, defaults: dict[str, object]) -> None:
    assert get_variant(variant).validate_params({}) == defaults


@pytest.mark.parametrize(
    ("variant", "params"),
    [
        ("gabc", {"C": 0}),
        ("gabc", {"C": -1.0}),
        ("gabc", {"C": float("nan")}),
        ("gabc", {"C": "1.5"}),
        ("gabc", {"C": b"1.5"}),
        ("gabc", {"C": True}),
        ("qabc", {"r": -0.1}),
        ("qabc", {"r": float("inf")}),
        ("mabc", {"MR": 1.01}),
        ("mabc", {"MR": -0.01}),
        ("mabc", {"SF": 0.0}),
        ("mabc", {"SF": 1e300}),
        ("gabc", {"C": 1e300}),
        ("qabc", {"r": 1e300}),
        ("mabc", {"SF": None}),
        ("mabc", {"SF": np.complex128(1 + 2j)}),
        ("cabc", {"operator": "2opt"}),
    ],
)
def test_out_of_range_parameters_raise(variant: str, params: dict[str, object]) -> None:
    with pytest.raises(ParameterError, match=next(iter(params))):
        get_variant(variant).validate_params(params)


def test_messages_state_what_is_accepted() -> None:
    for variant, name, value, accepted in (
        ("mabc", "MR", 2, r"a finite number in \[0, 1\]; got 2"),
        ("mabc", "SF", 0, r"a finite number in \(0, 1e\+150\]; got 0"),
        ("qabc", "r", -1, r"a finite number in \[0, 1e\+150\]; got -1"),
        ("cabc", "operator", "2opt", "one of 'swap', 'insertion', 'random'"),
    ):
        with pytest.raises(ParameterError, match=f"{name} must be {accepted}"):
            get_variant(variant).validate_params({name: value})
    with pytest.raises(ParameterError, match=r"Accepted variant parameters: \(none\)"):
        get_variant("original").validate_params({"C": 1.0})


def test_boundary_parameters_are_accepted() -> None:
    assert get_variant("mabc").validate_params({"MR": 0, "SF": 2})["MR"] == 0.0
    assert get_variant("mabc").validate_params({"MR": 1})["MR"] == 1.0
    assert get_variant("gabc").validate_params({"C": 0.1})["C"] == 0.1
    assert get_variant("qabc").validate_params({"r": 0})["r"] == 0.0


@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_unknown_parameters_raise(variant: str) -> None:
    params = {"typo": 1, 5: 1, "mr": 0.5}
    with pytest.raises(ParameterError, match=f"variant '{variant}': 'typo', 5, 'mr'"):
        get_variant(variant).validate_params(params)


@pytest.mark.parametrize(
    ("population", "fitness", "match"),
    [
        (np.zeros((1, 2)), np.zeros(1), "population"),
        (np.zeros(3), np.zeros(3), "population"),
        (np.zeros((3, 2)), np.zeros(2), "fitness"),
    ],
)
@pytest.mark.parametrize("step", ["employed_step", "onlooker_step"])
@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_steps_reject_inconsistent_arrays(
    variant: str, step: str, population: np.ndarray, fitness: np.ndarray, match: str
) -> None:
    strategy = get_variant(variant)
    with pytest.raises(BoundsError, match=match):
        getattr(strategy, step)(
            population,
            fitness,
            np.random.default_rng(0),
            best=np.zeros(2),
            backend=NumpyBackend(),
            space=ContinuousSpace([(0.0, 1.0)] * 2),
            params={**strategy.validate_params({}), "sense": "minimize"},
        )
