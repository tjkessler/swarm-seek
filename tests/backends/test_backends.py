"""Tests that apply to every execution backend, and backend selection."""

from __future__ import annotations

import builtins
import sys
from importlib.util import find_spec
from typing import Any

import numpy as np
import pytest

from swarm_seek import ABC, ContinuousSpace
from swarm_seek.backends import (
    BackendProtocol,
    NumpyBackend,
    get_backend,
    jax_backend,
    numba_backend,
)
from swarm_seek.benchmarks import rastrigin
from swarm_seek.errors import BoundsError, UnknownBackendError


@pytest.fixture(params=["numpy", "numba", "jax"])
def backend(request: pytest.FixtureRequest) -> BackendProtocol:
    if request.param != "numpy":
        pytest.importorskip(request.param)
    selected = get_backend(request.param)
    assert selected.name == request.param
    return selected


def _hide(monkeypatch: pytest.MonkeyPatch, module: str, error: Exception) -> None:
    """Make ``import module`` raise ``error``."""
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] == module:
            raise error
        return real_import(name, *args, **kwargs)

    for name in [n for n in sys.modules if n.split(".")[0] == module]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_moves_match_hand_calculation(backend: BackendProtocol) -> None:
    population = np.array([[0.0, 0.0], [2.0, 4.0], [1.0, -1.0]])
    before = population.copy()
    got = backend.generate_candidates(
        population,
        source_indices=np.array([1, 1, 2]),
        partner_indices=np.array([2, 0, 0]),
        phi=np.array([[0.0, -0.5], [1.0, 0.25], [0.5, 0.0]]),
    )
    # [2, 4] + [0, -0.5] * ([2, 4] - [1, -1]) = [2, 1.5]
    # [2, 4] + [1, 0.25] * ([2, 4] - [0, 0])  = [4, 5]
    # [1, -1] + [0.5, 0] * ([1, -1] - [0, 0]) = [1.5, -1]
    np.testing.assert_allclose(got, [[2.0, 1.5], [4.0, 5.0], [1.5, -1.0]])
    np.testing.assert_array_equal(population, before)
    assert population.flags.writeable
    assert got.dtype == np.float64
    assert got.flags.writeable


def test_no_moves(backend: BackendProtocol) -> None:
    nothing = np.empty(0, dtype=np.int64)
    got = backend.generate_candidates(
        np.ones((3, 2)), nothing, nothing, np.ones((0, 2))
    )
    assert got.shape == (0, 2)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"population": np.zeros(2)}, "2-D"),
        ({"population": np.zeros((0, 1))}, "2-D"),
        ({"source_indices": np.array([[0]])}, "source_indices must be 1-D"),
        ({"source_indices": np.array([0.5, 1.5])}, "source_indices: expected integers"),
        ({"source_indices": np.array([0, 2])}, r"source_indices must lie in \[0, 1\]"),
        ({"partner_indices": np.array([-1, 0])}, "partner_indices must lie"),
        ({"partner_indices": np.array([0])}, "partner_indices must have shape"),
        ({"phi": np.zeros((2, 2))}, "phi must have shape"),
    ],
)
def test_invalid_inputs_raise(
    backend: BackendProtocol, changes: dict[str, np.ndarray], match: str
) -> None:
    inputs = {
        "population": np.zeros((2, 1)),
        "source_indices": np.array([0, 1]),
        "partner_indices": np.array([1, 0]),
        "phi": np.zeros((2, 1)),
    }
    with pytest.raises(BoundsError, match=match):
        backend.generate_candidates(**{**inputs, **changes})


def test_backends_agree_with_numpy(backend: BackendProtocol) -> None:
    rng = np.random.default_rng(0)
    population = rng.uniform(-5.0, 5.0, size=(30, 7))
    args = (
        population,
        rng.integers(0, 30, size=45),
        rng.integers(0, 30, size=45),
        rng.uniform(-1.0, 1.0, size=(45, 7)),
    )
    np.testing.assert_allclose(
        backend.generate_candidates(*args),
        NumpyBackend().generate_candidates(*args),
        rtol=0.0,
        atol=1e-14,
    )


@pytest.mark.parametrize("variant", ["original", "gabc", "qabc", "mabc"])
def test_every_continuous_variant_uses_the_backend(variant: str) -> None:
    class CountingBackend(NumpyBackend):
        calls = 0

        def generate_candidates(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return super().generate_candidates(*args, **kwargs)

    counting = CountingBackend()
    space = ContinuousSpace([(-5.0, 5.0)] * 3)
    ABC(space, variant=variant, backend=counting, max_iters=4, seed=0).minimize(
        rastrigin
    )
    assert counting.calls == 8  # one employed and one onlooker batch per cycle


def test_get_backend_selects_by_name() -> None:
    assert get_backend().name == "numpy"
    assert get_backend("numpy").name == "numpy"
    with pytest.raises(UnknownBackendError, match="Unknown backend 'fortran'") as info:
        get_backend("fortran")
    assert not str(info.value).startswith('"')


def test_numba_compiles_once_before_the_run() -> None:
    if pytest.importorskip("numba").config.DISABLE_JIT:
        pytest.skip("NUMBA_DISABLE_JIT is set")
    numba_backend._compiled_moves.cache_clear()  # other tests may have compiled it
    get_backend("numba")
    kernel: Any = numba_backend._compiled_moves()
    before = len(kernel.signatures)
    space = ContinuousSpace([(-1.0, 1.0)] * 3)
    for variant in ("original", "gabc", "qabc", "mabc"):
        ABC(space, variant=variant, backend="numba", max_iters=3).minimize(rastrigin)
    assert len(kernel.signatures) == before == 1


def test_auto_prefers_numba() -> None:
    pytest.importorskip("numba")
    assert get_backend("auto").name == "numba"


def test_auto_without_numba_is_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "swarm_seek.backends.registry.find_spec",
        lambda name: None if name == "numba" else find_spec(name),
    )
    assert get_backend("auto").name == "numpy"


@pytest.mark.parametrize("error", [OSError, ImportError, RuntimeError])
def test_auto_survives_a_broken_numba(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numba")
    numba_backend._compiled_moves.cache_clear()
    _hide(monkeypatch, "numba", error("needs NumPy 2.2 or less"))
    reason = "Numba failed to load.*needs NumPy 2.2"
    with pytest.warns(RuntimeWarning, match=reason) as record:
        assert get_backend("auto").name == "numpy"
        ABC(ContinuousSpace([(0.0, 1.0)]), backend="auto")
    assert [warning.filename for warning in record] == [__file__] * 2


def test_numba_works_without_a_writable_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    numba = pytest.importorskip("numba")
    real_njit = numba.njit

    def njit(*args: Any, cache: bool = False, **kwargs: Any) -> Any:
        if cache:
            raise RuntimeError("cannot cache function: no locator available")
        return real_njit(*args, **kwargs)

    monkeypatch.setattr(numba, "njit", njit)
    numba_backend._compiled_moves.cache_clear()
    try:
        moves = get_backend("numba").generate_candidates(
            np.array([[0.0], [2.0]]), np.array([1]), np.array([0]), np.array([[0.5]])
        )
        is_compiled = hasattr(numba_backend._compiled_moves(), "signatures")
        assert is_compiled or numba.config.DISABLE_JIT
    finally:
        numba_backend._compiled_moves.cache_clear()
    np.testing.assert_allclose(moves, [[3.0]])


@pytest.mark.parametrize("name", ["numba", "jax"])
def test_missing_extra_names_the_install_command(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = {"numba": numba_backend._compiled_moves, "jax": jax_backend._load}[name]
    loader.cache_clear()
    _hide(monkeypatch, name, ImportError(f"No module named {name!r}"))
    with pytest.raises(ImportError, match=rf"swarm-seek\[{name}\]"):
        get_backend(name)


def test_jax_backend_leaves_global_precision_alone() -> None:
    jax = pytest.importorskip("jax")
    space = ContinuousSpace([(-1.0, 1.0)] * 2)
    before = jax.config.jax_enable_x64  # may be set through an environment variable
    try:
        for enabled in (False, True):
            jax.config.update("jax_enable_x64", enabled)
            ABC(space, backend="jax", max_iters=2, seed=0).minimize(rastrigin)
            assert jax.config.jax_enable_x64 is enabled
            assert jax.numpy.ones(1).dtype == (np.float64 if enabled else np.float32)
    finally:
        jax.config.update("jax_enable_x64", before)
