# Swarm Seek

[![PyPI](https://img.shields.io/pypi/v/swarm-seek)](https://pypi.org/project/swarm-seek/)
[![CI](https://github.com/tjkessler/swarm-seek/actions/workflows/ci.yml/badge.svg)](https://github.com/tjkessler/swarm-seek/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/swarm-seek/badge/)](https://swarm-seek.readthedocs.io/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21630532.svg)](https://doi.org/10.5281/zenodo.21630532)

Artificial Bee Colony (ABC) optimization for Python, with published variants checked
against the literature.

Swarm Seek minimizes or maximizes black-box functions over box-bounded continuous
spaces and permutations. It offers an ask/tell interface, so you decide how and where
candidates are evaluated, plus search adapters for scikit-learn and Optuna. The only
required dependency is NumPy.

## Install

Requires Python 3.10 or newer.

```bash
pip install swarm-seek
```

> [!NOTE]
> This page describes version 0.3, which is still in development and changes parts of the
> API. To try it, run
> `pip install git+https://github.com/tjkessler/swarm-seek`, or with an extra
> `pip install "swarm-seek[sklearn] @ git+https://github.com/tjkessler/swarm-seek"`.

Extras are installed like `pip install "swarm-seek[sklearn]"`:

| Extra | Adds |
| ----- | ---- |
| `swarm-seek[sklearn]` | `ABCSearchCV`, a scikit-learn hyperparameter search |
| `swarm-seek[optuna]` | `ABCSampler`, an Optuna sampler |
| `swarm-seek[numba]`, `swarm-seek[jax]` | Optional array backends |

## Quick start

```python
from swarm_seek import ABC, ContinuousSpace
from swarm_seek.benchmarks import sphere

space = ContinuousSpace([(-5.0, 5.0)] * 5)
best = ABC(space, max_evals=5_000, seed=0).minimize(sphere)
print(best.x, best.fitness)
```

The objective receives an array of shape `(n, n_dim)` and returns `n` values. To
control evaluation yourself, use ask/tell:

```python
from swarm_seek import ABC, ContinuousSpace
from swarm_seek.benchmarks import sphere

space = ContinuousSpace([(-5.0, 5.0)] * 5)
colony = ABC(space, variant="gabc", max_evals=5_000, seed=0)
while not colony.converged:
    candidates = colony.ask()
    colony.tell(sphere(candidates))  # evaluate however you like
print(colony.best.fitness)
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
print(search.best_params_, search.best_score_)
```

## Variants and validation

| `variant` | Algorithm | How it is checked |
| --------- | --------- | ----------------- |
| `"original"` | Original ABC, Karaboga (2005); Karaboga & Basturk (2007) | Equations; separate reference code; 19 published means |
| `"mabc"` | Modified ABC, Akay & Karaboga (2012) | Equations; separate reference code; 29 published means |
| `"gabc"` | Gbest-guided ABC, Zhu & Kwong (2010) | Equations; separate reference code |
| `"qabc"` | Quick ABC, Karaboga & Gorkemli (2014) | Equations; separate reference code |
| `"cabc"` | Permutations, after Karaboga & Gorkemli (2011) | Optimal tour of a 12-city problem |

Averaged over 1,000 runs each, all 48 published means, taken from Akay & Karaboga (2012),
are reproduced within a factor of 3, and 45 of them within a factor of 2; the geometric
mean ratio is 0.99. Not every one of them can tell variants apart, so the equation checks
matter just as much. `"cabc"` uses generic swap and insertion moves, not the operator of
the published algorithm. The
[validation page](https://swarm-seek.readthedocs.io/en/latest/validation.html) has the
full table and explains what these checks can and cannot show.

## Documentation

- [Documentation](https://swarm-seek.readthedocs.io/): quickstart, variants, adapters,
  validation, API reference, and limitations
- [`examples/`](https://github.com/tjkessler/swarm-seek/tree/main/examples):
  notebooks that run in CI
- [Changelog](https://github.com/tjkessler/swarm-seek/blob/main/CHANGELOG.md) and
  [contributing guide](https://github.com/tjkessler/swarm-seek/blob/main/CONTRIBUTING.md)

## Citation

If you use Swarm Seek in research, please cite it with the metadata in
[`CITATION.cff`](https://github.com/tjkessler/swarm-seek/blob/main/CITATION.cff) (all
versions:
[10.5281/zenodo.21630532](https://doi.org/10.5281/zenodo.21630532)), along with the paper
that introduced the variant you use.

## License

[Apache License 2.0](https://github.com/tjkessler/swarm-seek/blob/main/LICENSE)
