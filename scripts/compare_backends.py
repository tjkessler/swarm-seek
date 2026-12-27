"""Time one ABC cycle with each installed backend.

The objective is a cheap Sphere function, so the numbers show the optimizer's own
overhead. Install the optional backends to include them::

    pip install -e ".[numba,jax]"
    python scripts/compare_backends.py
"""

from __future__ import annotations

import argparse
import time

from swarm_seek import ABC, ContinuousSpace
from swarm_seek.benchmarks import sphere

SIZES = ((20, 10), (200, 50), (1000, 200))


def _seconds_per_cycle(backend: str, pop_size: int, n_dim: int, repeats: int) -> float:
    """Return the fastest of ``repeats`` timings, excluding compilation."""
    space = ContinuousSpace([(-5.0, 5.0)] * n_dim)
    n_cycles = 20

    def run(max_iters: int) -> float:
        optimizer = ABC(
            space, backend=backend, pop_size=pop_size, max_iters=max_iters, seed=0
        )
        start = time.perf_counter()
        optimizer.minimize(sphere)
        return time.perf_counter() - start

    run(1)
    return min(run(n_cycles) for _ in range(repeats)) / n_cycles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=5, help="timings per case")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    print(f"{'pop_size':>8} {'n_dim':>6}   milliseconds per cycle")
    for pop_size, n_dim in SIZES:
        timings = []
        for backend in ("numpy", "numba", "jax"):
            try:
                seconds = _seconds_per_cycle(backend, pop_size, n_dim, args.repeats)
            except ImportError:
                timings.append(f"{backend} not installed")
            else:
                timings.append(f"{backend} {seconds * 1e3:.3f}")
        print(f"{pop_size:>8} {n_dim:>6}   {'   '.join(timings)}")


if __name__ == "__main__":
    main()
