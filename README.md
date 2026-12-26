# Swarm Seek

[![PyPI](https://img.shields.io/pypi/v/swarm-seek)](https://pypi.org/project/swarm-seek/)
[![CI](https://github.com/tjkessler/swarm-seek/actions/workflows/ci.yml/badge.svg)](https://github.com/tjkessler/swarm-seek/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/swarm-seek/badge/)](https://swarm-seek.readthedocs.io/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21630532.svg)](https://doi.org/10.5281/zenodo.21630532)

**Artificial Bee Colony (ABC) optimization for Python: the original algorithm and
published variants, with documented validation.**

Swarm Seek minimizes or maximizes black-box functions, which you can evaluate but not
differentiate: a simulation, an experiment, or the validation error of a model. Like honey
bees looking for food, a colony keeps a set of candidate solutions, tries small changes to
them, spends more attempts on the better ones, and abandons those that no longer improve.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tjkessler/swarm-seek/main/docs/source/_static/figures/colony-dark.gif">
  <img src="https://raw.githubusercontent.com/tjkessler/swarm-seek/main/docs/source/_static/figures/colony-light.gif" alt="Animation: 14 food sources, spread at random over a landscape with many local minima, move toward the center. After 700 evaluations, 11 of them are in the lowest valley. The best value falls from 16 to 7e-6.">
</picture>

One run of `variant="gabc"` with two parameters. Orange: food sources, the solutions that
the colony keeps. Gray: tries that were not better. The background fades where the
function is lower.

- **Five variants**: original, gbest-guided (by the global best), quick, modified, and
  combinatorial ABC
- **Ask/tell interface**: you decide how and where candidates are evaluated
- **Adapters**: a hyperparameter search for scikit-learn and a sampler for Optuna
- **Dependable runs**: `max_evals` is never exceeded, runs with a seed are repeatable, and
  a run can be saved and resumed at any point
- **Documented [validation](#validation)**: what was compared with the literature, how
  well it agrees, and what that does and does not show
- **Light**: NumPy is the only required dependency
- **Tested** on Python 3.10 to 3.14, with type information

## Is it for you?

It fits if

- your parameters are real numbers within bounds, or an order such as a route;
- your parameters act mostly independently of each other, even if the function has many
  local minima;
- you can afford about 50 evaluations per parameter or more;
- you need ABC itself, for example as a baseline in a study.

Look elsewhere if

- your parameters depend strongly on each other, so that several have to change together.
  Most variants change one at a time and can then lose most of their lead over random
  search, as "Rastrigin, rotated" shows [below](#variants). Methods such as CMA-ES are
  made for such problems;
- your function is smooth with one or few minima: a gradient-based or local optimizer
  usually needs far fewer evaluations;
- you have several objectives, or integer or categorical parameters outside the
  scikit-learn and Optuna adapters;
- you tune a model with only a few dozen trials. In our tests, Optuna's default sampler
  was better with 10 trials per parameter, and `ABCSampler` with 80.

The documentation has more on the
[limitations](https://swarm-seek.readthedocs.io/page/limitations.html) and a
[comparison with SciPy and
Optuna](https://swarm-seek.readthedocs.io/page/faq.html#how-does-it-compare-with-other-optimizers).

## Install

Requires Python 3.10 or newer.

> [!WARNING]
> This page describes version 0.3, which is not released yet. `pip install swarm-seek`
> still installs 0.2.0, which has serious errors: it can return a worse solution than one
> it has already evaluated, and its Optuna sampler is no better than random search.
> Several examples below do not run with it. Until 0.3 is released, install from GitHub:
>
> ```bash
> pip install git+https://github.com/tjkessler/swarm-seek
> ```
>
> or, with an extra:
>
> ```bash
> pip install "swarm-seek[sklearn] @ git+https://github.com/tjkessler/swarm-seek"
> ```

| Extra | Adds |
| ----- | ---- |
| `sklearn` | `ABCSearchCV`, a scikit-learn hyperparameter search |
| `optuna` | `ABCSampler`, an Optuna sampler |
| `numba`, `jax` | Optional array backends; NumPy is fast enough for almost everyone |

## Quick start

```python
import numpy as np

from swarm_seek import ABC, ContinuousSpace


def rastrigin(x):  # one candidate per row; returns one value per row
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10, axis=1)


space = ContinuousSpace([(-5.12, 5.12)] * 5)
best = ABC(space, variant="gabc", max_evals=5_000, seed=0).minimize(rastrigin)
print(best.fitness)  # about 4e-12
print(best.x)  # five numbers close to 0
```

This function has more than 100,000 local minima. The global one is 0 at the origin.

If your function takes one point at a time, loop over the rows:
`minimize(lambda points: [cost(point) for point in points])`. You can also
[evaluate in parallel](https://swarm-seek.readthedocs.io/page/recipes.html).

To run the evaluations yourself, use ask/tell:

```python
from swarm_seek import ABC, ContinuousSpace
from swarm_seek.benchmarks import rastrigin

space = ContinuousSpace([(-5.12, 5.12)] * 5)
colony = ABC(space, variant="gabc", max_evals=5_000, seed=0)
while not colony.converged:
    candidates = colony.ask()
    colony.tell(rastrigin(candidates))  # evaluate however you like
print(colony.best.fitness)  # about 4e-12, as above
```

Tune a scikit-learn model:

```python
from scipy.stats import loguniform
from sklearn.datasets import load_iris
from sklearn.svm import SVC

from swarm_seek.integrations import ABCSearchCV

X, y = load_iris(return_X_y=True)
search = ABCSearchCV(
    SVC(),
    {"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-4, 1e1)},
    n_iter=60,
    random_state=0,
)
search.fit(X, y)
print(search.best_params_, search.best_score_)  # score 0.987
```

On an easy problem like this one, random search does about as well. For Optuna, pass
`ABCSampler()` to `optuna.create_study`. See
[hyperparameter search](https://swarm-seek.readthedocs.io/page/integrations.html).

### Routes and other orderings

`variant="cabc"` searches permutations. Here it shortens a round trip through 20 cities:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tjkessler/swarm-seek/main/docs/source/_static/figures/tour-dark.gif">
  <img src="https://raw.githubusercontent.com/tjkessler/swarm-seek/main/docs/source/_static/figures/tour-light.gif" width="400" alt="Animation: a round trip through 20 cities with many crossings, 9.18 long, becomes one without crossings, 4.37 long.">
</picture>

The run ends with the shortest possible tour, as 11 of 20 such runs do. For plain
tours, dedicated heuristics such as 2-opt are better; `"cabc"` is meant for orderings with
a cost of their own, such as schedules. The
[quickstart](https://swarm-seek.readthedocs.io/page/quickstart.html#permutations) has an
example with code.

## Variants

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tjkessler/swarm-seek/main/docs/source/_static/figures/convergence-dark.png">
  <img src="https://raw.githubusercontent.com/tjkessler/swarm-seek/main/docs/source/_static/figures/convergence-light.png" alt="Best value against evaluations on five problems, for Original, Gbest-guided, and Quick ABC and random search. All three variants end below random search: far below on Ackley, Rastrigin, Griewank, and Rosenbrock, but only at about 23 to 35 instead of 72 on rotated Rastrigin. Gbest-guided ABC ends lowest on all but Rosenbrock.">
</picture>

The first two functions suit ABC well, because each parameter can be improved on its own.
Rotating a function makes its parameters depend on each other. On Rastrigin, most of the
lead over random search is then gone. How much is lost depends on the function.

Not sure? Use `variant="gabc"` with `pop_size=5` to `8` for up to about 1,000 evaluations
per parameter. On five test functions in 5 to 20 dimensions, this was better than SciPy's
`differential_evolution` in 43 of 45 cases, even when that had a small population too, and
about even with its `dual_annealing`. On rotated functions, it was only about even with
`differential_evolution`. See [which variant to
use](https://swarm-seek.readthedocs.io/page/variants.html#which-one-should-i-use) and the
[comparison](https://swarm-seek.readthedocs.io/page/faq.html#how-does-it-compare-with-other-optimizers).

| `variant` | Algorithm | How it is checked |
| --------- | --------- | ----------------- |
| `"original"` | Original ABC, Karaboga (2005); Karaboga & Basturk (2007) | Equations; separate reference code; 19 published means |
| `"mabc"` | Modified ABC, Akay & Karaboga (2012) | Equations; separate reference code; 29 published means |
| `"gabc"` | Gbest-guided ABC, Zhu & Kwong (2010) | Equations; separate reference code; no usable published means |
| `"qabc"` | Quick ABC, Karaboga & Gorkemli (2014) | Equations; separate reference code; no usable published means |
| `"cabc"` | Permutations, after Karaboga & Gorkemli (2011) | Optimal tour of 12 cities on a circle |

## Validation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tjkessler/swarm-seek/main/docs/source/_static/figures/validation-dark.png">
  <img src="https://raw.githubusercontent.com/tjkessler/swarm-seek/main/docs/source/_static/figures/validation-light.png" alt="Mean of Swarm Seek divided by the published mean for 48 experiments. All lie between one third and three, and 45 between one half and two.">
</picture>

Papers report the mean best value of several runs. Akay & Karaboga (2012) do so for 85
experiments that Swarm Seek can repeat, and 48 of these means are large and stable enough
to compare. Averaged over 1,000 runs each, all 48 published means are reproduced within a
factor of 3, and 45 of them within a factor of 2; the geometric mean ratio is 0.99. Most
of them cannot tell variants apart: with a wrong variant, 28 to 38 still agree. The search
equation of each continuous variant is therefore also tested directly. `"cabc"` uses
generic swap and insertion moves, not the operator of the published algorithm. The
[validation page](https://swarm-seek.readthedocs.io/page/validation.html) has the
full table and explains what these checks can and cannot show.

## Documentation

- [Documentation](https://swarm-seek.readthedocs.io/): quickstart, recipes, variants,
  adapters, validation, and API reference
- [Examples](https://github.com/tjkessler/swarm-seek/tree/main/examples): notebooks that
  run in CI
- [Issues](https://github.com/tjkessler/swarm-seek/issues): bug reports and questions
- [Changelog](https://github.com/tjkessler/swarm-seek/blob/main/CHANGELOG.md) and
  [contributing guide](https://github.com/tjkessler/swarm-seek/blob/main/CONTRIBUTING.md)

Swarm Seek is in beta. Until version 1.0, minor releases may change the API, and the
changelog lists every such change.

## Citation

If you use Swarm Seek in research, please cite it with the metadata in
[`CITATION.cff`](https://github.com/tjkessler/swarm-seek/blob/main/CITATION.cff) (all
versions:
[10.5281/zenodo.21630532](https://doi.org/10.5281/zenodo.21630532)), along with the paper
that introduced the variant you use. Name the version or commit as well, because results
differ between versions even with the same seed.

## License

[Apache License 2.0](https://github.com/tjkessler/swarm-seek/blob/main/LICENSE)
