"""Compare variants, population sizes, and other optimizers.

These commands repeat the comparisons in the documentation::

    # Variants with the default population size (variants page)
    python scripts/compare_methods.py variants --dims 5 10 20 30 \\
        --budgets 50 100 200 500 1000
    # Numbers of food sources, in total and with 5 for every variant (variants page)
    python scripts/compare_methods.py variants --variants gabc --dims 5 10 20 \\
        --pop-sizes 5 8 10 20 40 --budgets 25 50 100 200 500 1000
    python scripts/compare_methods.py variants --pop-sizes 5 --dims 2 5 10 20 \\
        --budgets 10 25 60 100 200
    # ABCSampler, the default sampler of Optuna, and random sampling (adapters page)
    python scripts/compare_methods.py samplers --dims 2 5 --budgets 10 20 40 80
    # Optimizers of SciPy (FAQ)
    python scripts/compare_methods.py scipy --variants gabc --pop-sizes 5 8 20 \\
        --dims 5 10 20 --budgets 50 200 1000
    # The same with parameters that depend on each other (FAQ)
    python scripts/compare_methods.py scipy --variants gabc --pop-sizes 5 8 20 \\
        --dims 5 10 --budgets 50 200 1000 --functions ackley rastrigin --rotate
    # Variants and samplers with such parameters (variants and adapters pages)
    python scripts/compare_methods.py variants --dims 5 10 --budgets 50 200 1000 \\
        --functions ackley rastrigin --rotate
    python scripts/compare_methods.py samplers --dims 5 --budgets 10 20 40 \\
        --functions ackley rastrigin --rotate
    # Tours through random cities (quickstart)
    python scripts/compare_methods.py variants --functions tour --variants cabc \\
        --dims 25 50 --pop-sizes 5 10 20 --budgets 300 3000

Every number is the median best value of ``--runs`` runs, and ``*`` marks the best of a
row. Budgets are evaluations per dimension. The optimum of each function is at another
random place in every run. ``--quantile 0.9`` shows how the worse runs end.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Any, NamedTuple

import numpy as np

from swarm_seek import ABC, ContinuousSpace, PermutationSpace
from swarm_seek.benchmarks import ackley, griewank, rastrigin, rosenbrock, sphere
from swarm_seek.benchmarks.tsp import random_cities, tour_length
from swarm_seek.types import FloatArray

FUNCTIONS: dict[str, tuple[Callable[[Any], Any], float]] = {
    "sphere": (sphere, 5.0),
    "rosenbrock": (rosenbrock, 5.0),
    "ackley": (ackley, 32.0),
    "griewank": (griewank, 600.0),
    "rastrigin": (rastrigin, 5.12),
}
SAMPLERS = ("ABCSampler", "TPESampler", "RandomSampler")
SCIPY: dict[str, tuple[str, dict[str, Any]]] = {
    "DE": ("differential_evolution", {}),
    "DE popsize=5": ("differential_evolution", {"popsize": 5}),
    "dual_annealing": ("dual_annealing", {}),
}


class Task(NamedTuple):
    function: str
    n_dim: int
    method: str
    pop_size: int
    budgets: tuple[int, ...]
    rotate: bool
    seed: int


def _objective(task: Task) -> Callable[[FloatArray], FloatArray]:
    """Return a function of points in the unit cube, or of tours."""
    rng = np.random.default_rng([task.seed, task.n_dim])
    if task.function == "tour":
        cities = random_cities(task.n_dim, seed=task.seed)
        return lambda tours: np.asarray(tour_length(tours, cities))
    function, half = FUNCTIONS[task.function]
    shift = rng.uniform(-0.4 * half, 0.4 * half, task.n_dim)
    axes = np.eye(task.n_dim)
    if task.rotate:
        axes = np.linalg.qr(rng.normal(size=axes.shape))[0]
    return lambda points: np.asarray(
        function(((2.0 * points - 1.0) * half - shift) @ axes)
    )


def _colony_values(task: Task, n_evals: int) -> list[float]:
    objective = _objective(task)
    tour = task.function == "tour"
    space = (
        PermutationSpace(task.n_dim)
        if tour
        else ContinuousSpace([(0.0, 1.0)] * task.n_dim)
    )
    optimizer = ABC(
        space,
        variant=task.method,
        pop_size=task.pop_size,
        max_evals=n_evals,
        seed=task.seed,
    )
    values: list[float] = []
    while not optimizer.converged:
        fitness = objective(optimizer.ask())
        optimizer.tell(fitness)
        values.extend(fitness)
    return values


def _study_values(task: Task, n_trials: int) -> list[float]:
    import optuna

    from swarm_seek.integrations import ABCSampler

    objective = _objective(task)
    sampler = (
        ABCSampler(pop_size=task.pop_size, seed=task.seed)
        if task.method == "ABCSampler"
        else getattr(optuna.samplers, task.method)(seed=task.seed)
    )

    def evaluate(trial: Any) -> float:
        point = [trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(task.n_dim)]
        return float(objective(np.array([point]))[0])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=sampler)
    study.optimize(evaluate, n_trials=n_trials)
    return [float(trial.value) for trial in study.trials if trial.value is not None]


class _BudgetSpentError(Exception):
    pass


def _scipy_values(task: Task, n_evals: int) -> list[float]:
    from scipy import optimize

    objective = _objective(task)
    values: list[float] = []

    def evaluate(point: FloatArray) -> float:
        if len(values) == n_evals:
            raise _BudgetSpentError
        values.append(float(objective(point[None])[0]))
        return values[-1]

    name, options = SCIPY[task.method]
    method = getattr(optimize, name)
    n_restarts = 0
    while True:  # a method that stops early starts again
        try:
            method(
                evaluate,
                [(0.0, 1.0)] * task.n_dim,
                rng=np.random.default_rng([task.seed, n_restarts]),
                **options,
            )
        except _BudgetSpentError:
            return values
        n_restarts += 1


def _run(task: Task) -> FloatArray:
    """Return the best value after each budget."""
    checkpoints = np.array(task.budgets) * task.n_dim
    run: Callable[[Task, int], list[float]]
    if task.method in SAMPLERS:
        run = _study_values
    elif task.method in SCIPY:
        run = _scipy_values
    else:
        run = _colony_values
    best = np.minimum.accumulate(run(task, int(checkpoints[-1])))
    result: FloatArray = best[checkpoints - 1]
    return result


def _print_table(columns: list[str], rows: Iterable[tuple[str, FloatArray]]) -> None:
    width = max(12, *(len(column) + 2 for column in columns))
    print(f"{'':32}" + "".join(f"{column:>{width}}" for column in columns))
    for name, values in rows:
        cells = [f"{x:.2g}{'*' if x == values.min() else ' '}" for x in values]
        print(f"{name:32}" + "".join(f"{cell:>{width}}" for cell in cells), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=["variants", "samplers", "scipy"])
    parser.add_argument("--functions", nargs="+", default=list(FUNCTIONS))
    parser.add_argument(
        "--variants", nargs="+", default=["original", "gabc", "qabc", "mabc"]
    )
    parser.add_argument("--dims", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--budgets", nargs="+", type=int, default=[50, 200, 1000])
    parser.add_argument("--pop-sizes", nargs="+", type=int)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--quantile", type=float, default=0.5)
    args = parser.parse_args()

    samplers = args.what == "samplers"
    if args.what != "variants" and "tour" in args.functions:
        parser.error("only variants can be compared on tours")
    pop_sizes = args.pop_sizes or [5 if samplers else 20]
    methods = list(product(SAMPLERS if samplers else args.variants, pop_sizes))
    if samplers:  # only ABCSampler has food sources
        methods = [m for m in methods if m[0] == "ABCSampler" or m[1] == pop_sizes[0]]
    if args.what == "scipy":
        methods += [(name, 0) for name in SCIPY]
    columns = [
        f"{name} {size}" if size and len(pop_sizes) > 1 else name
        for name, size in methods
    ]
    budgets = tuple(sorted(args.budgets))
    problems = list(product(args.functions, args.dims))
    with ProcessPoolExecutor(args.jobs) as pool:

        def rows() -> Iterable[tuple[str, FloatArray]]:
            for function, n_dim in problems:
                tasks = [
                    Task(function, n_dim, name, size, budgets, args.rotate, seed)
                    for name, size in methods
                    for seed in range(args.runs)
                ]
                values = np.array(list(pool.map(_run, tasks)))
                results = np.quantile(
                    values.reshape(len(methods), args.runs, len(budgets)),
                    args.quantile,
                    axis=1,
                )
                for budget, row in zip(budgets, results.T, strict=True):
                    yield f"{function}, {n_dim}-D, {budget * n_dim} evaluations", row

        _print_table(columns, rows())


if __name__ == "__main__":
    main()
