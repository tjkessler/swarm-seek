"""Bee-by-bee reference implementation of the continuous ABC variants.

Written separately from ``swarm_seek``, with scalar loops. The phases and the MABC
equation follow Akay & Karaboga (2012), Eq. (5) and the pseudo-code in Section 4. The
GABC equation is that of Zhu & Kwong (2010), and the qABC neighborhood that of Karaboga
& Gorkemli (2014), both as documented in the package. Unlike the library, it updates
the population after every single bee, as the papers do. Tests compare convergence of
the two; no code is shared.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def run_reference(
    variant: str,
    objective: Callable[[np.ndarray], float],
    bounds: Sequence[tuple[float, float]],
    *,
    n_sources: int,
    limit: int,
    max_evals: int,
    seed: int,
    C: float = 1.5,
    r: float = 1.0,
    MR: float = 0.4,
    SF: float = 1.0,
) -> float:
    """Return the best objective value found while minimizing ``objective``."""
    if variant not in ("original", "gabc", "qabc", "mabc"):
        raise ValueError(f"no reference for {variant!r}")
    rng = np.random.default_rng(seed)
    low = np.array([b[0] for b in bounds])
    high = np.array([b[1] for b in bounds])
    n_dim = len(bounds)
    x = [low + rng.random(n_dim) * (high - low) for _ in range(n_sources)]
    f = [float(objective(xi)) for xi in x]
    trial = [0] * n_sources
    n_evals = n_sources
    best = min(f)
    best_x = x[f.index(best)].copy()

    def visit(i: int) -> None:
        nonlocal n_evals, best, best_x
        k = int(rng.integers(n_sources))
        while k == i:
            k = int(rng.integers(n_sources))
        v = x[i].copy()
        if variant == "mabc":
            chosen = [j for j in range(n_dim) if rng.random() < MR]
            for j in chosen or [int(rng.integers(n_dim))]:
                v[j] = x[i][j] + rng.uniform(-SF, SF) * (x[i][j] - x[k][j])
        else:
            j = int(rng.integers(n_dim))
            v[j] = x[i][j] + rng.uniform(-1, 1) * (x[i][j] - x[k][j])
            if variant == "gabc":
                v[j] += rng.uniform(0, C) * (best_x[j] - x[i][j])
        v = np.minimum(np.maximum(v, low), high)
        fv = float(objective(v))
        n_evals += 1
        if fv < f[i]:
            x[i], f[i], trial[i] = v, fv, 0
        else:
            trial[i] += 1
        if fv < best:
            best, best_x = fv, v.copy()

    def quick_target(m: int) -> int:
        distance = [float(np.sqrt(np.sum((x[m] - xi) ** 2))) for xi in x]
        radius = r * sum(distance) / (n_sources - 1)
        members = [i for i in range(n_sources) if distance[i] <= radius]
        return min(members, key=lambda i: f[i])

    while n_evals < max_evals:
        for i in range(n_sources):
            visit(i)
        fitness = [1 / (1 + fi) if fi >= 0 else 1 + abs(fi) for fi in f]
        p = [value / sum(fitness) for value in fitness]
        i = onlookers = 0
        while onlookers < n_sources:
            if rng.random() < p[i]:
                visit(quick_target(i) if variant == "qabc" else i)
                onlookers += 1
            i = (i + 1) % n_sources
        worst = max(range(n_sources), key=lambda i: trial[i])
        if trial[worst] > limit:
            x[worst] = low + rng.random(n_dim) * (high - low)
            f[worst] = float(objective(x[worst]))
            trial[worst] = 0
            n_evals += 1
            if f[worst] < best:
                best, best_x = f[worst], x[worst].copy()
    return best
