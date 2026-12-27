# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-26

This release corrects the engine and both adapters. **Results differ from 0.2.0 for
every variant, even with the same seed.**

### Fixed

- `best` and `minimize()` could return a worse solution than one already evaluated,
  because the best solution was lost when its food source was abandoned.
- Onlooker bees that chose the same food source overwrote each other, so many proposals
  were never evaluated. qABC usually evaluated only one or two onlookers per cycle, however
  many there were. All onlookers are now evaluated.
- At most one scout is sent out per cycle, and only after more than `limit` failures, as
  in the papers.
- GABC is guided by the best solution so far instead of the best current food source.
- `max_evals` is never exceeded. It could be overshot by up to `pop_size - 1`.
- `ABCSampler` often repeated a trial with the same integer parameters. The colony now uses
  the value it already knows, also for stepped and categorical parameters.
- `ABCSampler` reported most objective values for the wrong candidates and was no better
  than random search overall. Failed, pruned, enqueued, out-of-order, and parallel trials
  are now handled, as are `log`, `step`, resumed studies, and reused samplers. All values
  of an integer range are equally likely; the lowest used to be too rare and the highest
  too frequent.
- `ABCSearchCV` searched `[0, 1]` for distributions with positional arguments, ignored
  their shape, stopped at the first failed fit, and drew new folds for every candidate
  when given a shuffling splitter.
- The CABC insertion move was off by one: it could leave a tour unchanged and never moved
  a city to the last position.
- An objective that modified its input could corrupt the colony.
- `stall_evals` counts evaluations since the best solution improved. After the best
  solution was lost, regaining part of the loss used to reset it.
- `backend="auto"` falls back to NumPy when Numba is installed but broken, and the Numba
  backend works without a writable cache directory.
- The JAX backend no longer changes JAX's precision for the whole process.
- `PermutationSpace.repair` breaks ties from left to right.
- `ContinuousSpace` copies its bounds, rejects NaN coordinates, and rejects bounds beyond
  `1e150`, for which distances overflow.

### Added

- Validation against 48 published means from Akay & Karaboga (2012), in
  `swarm_seek.benchmarks.ORACLES`, with `scripts/reproduce_published_results.py` and a
  validation page in the documentation.
- `ABCSearchCV` is a full scikit-learn estimator: it supports cloning, prediction,
  pipelines, groups, fit parameters, multimetric scoring, and `error_score`.
- `ABCSampler` supports categorical parameters and `trial.set_constraint` (Optuna 5 or
  newer).
- `variant_params` for both adapters.
- Figures and animations in the README and the documentation, made by
  `scripts/make_hero.py` and `scripts/make_figures.py`, and pages with recipes and citation
  details.
- `scripts/compare_methods.py`, which compares variants and population sizes with each other
  and with samplers of Optuna and optimizers of SciPy. The advice in the documentation rests
  on such comparisons.
- Infeasible candidates can be reported as `inf` (`-inf` when maximizing). Bees search at
  random until they find a feasible point.
- `Colony.limit` returns the abandonment limit in use.
- `minimize()` can be called again to resume after the objective raised an exception, and
  `Colony.pending` returns the batch that is still waiting for values.
- `BaseStrategy` as a starting point for custom variants, plus `ParameterError` and
  `FitnessError`.
- Type information (`py.typed`), and support for Python 3.13 and 3.14.

### Changed

- **Breaking:** unknown keyword arguments, invalid parameters, and a variant that does not
  match its search space raise `ParameterError` when the optimizer is created.
- **Breaking:** `limit` defaults to `pop_size * n_dim` instead of 100, and `backend`
  defaults to `"numpy"` instead of `"auto"`, also in `get_backend()`.
- **Breaking:** `ask()` never returns an empty batch and raises once the colony has
  converged. `max_evals` must be at least `pop_size`. A missing budget raises at the first
  `ask()` instead of on construction, so that it can also be given to `minimize()`.
- **Breaking:** `minimize()` raises an error if the run is already finished, instead of
  returning the old result.
- **Breaking:** `tell()` raises `FitnessError` instead of `TellShapeError` for NaN and
  infinitely good values, and also for text and other values that are not real numbers.
  `PermutationSpace` raises `ParameterError` instead of `BoundsError` for a bad length.
- **Breaking:** `tour_length` raises an error unless every tour is a permutation of all
  cities.
- **Breaking:** `ABCSearchCV` takes `random_state` instead of `seed`, and raises if `n_iter`
  is below `pop_size` instead of shrinking the population. Its default `n_iter` is 50
  instead of 10. `n_iter` counts distinct candidates, `cv_results_` lists each of them
  once, and `best_estimator_` exists only if `refit` is enabled. Distributions need a
  `ppf` method, and unsupported ones raise `ParameterError` instead of `TypeError`.
- **Breaking:** importing `ABCSearchCV` or `ABCSampler` without scikit-learn or Optuna
  raises `ImportError`. Before, only creating one did.
- **Breaking:** both adapters default to GABC with 5 food sources and the new default
  `limit`. The settings of `ABCSampler` are no longer attributes.
- **Breaking:** the interfaces for custom variants, backends, and spaces changed; see
  `VariantStrategy`, `BackendProtocol`, and `Space`.
- **Breaking:** the array `Solution.x` is read-only; copy it before changing it. `Solution`
  objects are now comparable and hashable.
- **Breaking:** `ORACLES` replaces the individual oracle constants. The fields of
  `LiteratureOracle` changed, and its new `run` method replaces `mean_best_over_runs`.
- Maximizing `f` is now identical to minimizing `-f`.
- The continuous variants compute their onlooker moves in one array operation, which makes
  large colonies much faster.
- The minimum versions are scikit-learn 1.7.2, Optuna 3.2, and JAX 0.4.30. The extras used
  to allow older releases that fail.
- Candidates from custom variants and spaces are checked before they are evaluated.

### Removed

- `swarm_seek.variants.clear_registry`, `default_params`, `require_limit`, and
  `DEFAULT_LIMIT`.

## [0.2.0] - 2026-07-27

This version and both 0.1 versions have serious errors, which the next one corrects.

### Added

- Optional Numba and JAX backends with numerical parity to NumPy on
  ``generate_candidates``; ``backend="auto"`` prefers Numba when installed.
- ``scripts/compare_backends.py`` for documented speed comparisons (not a CI gate).
- ``PermutationSpace`` and combinatorial ABC (``variant="cabc"``) with swap /
  insertion neighborhoods (Karaboga & Gorkemli 2011); synthetic TSP smoke.
- ``ABCSearchCV`` (``swarm-seek[sklearn]``) and ``ABCSampler`` (``swarm-seek[optuna]``).
- Example notebooks ``06_sklearn_abcsearchcv.ipynb`` and ``07_optuna_abcsampler.ipynb``.

## [0.1.1] - 2026-07-27

### Added

- GitHub Release cut to enable Zenodo archiving of the public package.

## [0.1.0] - 2026-07-27

First public beta of Swarm Seek: continuous ABC core, citation-linked variants,
literature oracles, ask/tell API, Sphinx docs, and CI.

### Added

- Initial package skeleton (`src/swarm_seek/` layout, Apache-2.0 license).
- Development tooling: pytest + coverage gate (90%), ruff, pre-commit, GitHub Actions CI.
- Sphinx + Furo documentation and Read the Docs configuration.
- Contribution and governance files (`CONTRIBUTING.md`, code of conduct, security policy, citation metadata).
- L0 types and errors: frozen `Solution`, shared aliases (`FloatArray`, `VariantName`, `BackendName`, `Sense`), and typed exceptions (`SwarmSeekError` hierarchy).
- `ContinuousSpace` with box bounds, uniform `sample`, clip `repair`, and `validate` (`Space` protocol).
- NumPy execution backend (`generate_candidates` + `get_backend("numpy"|"auto")`) and `UnknownBackendError`.
- Variant strategy protocol, shared params helpers, and registry (`register_variant` / `get_variant`).
- Original ABC strategy (`variant="original"`) with citation-linked employed / onlooker / scout steps.
- Gbest-guided ABC strategy (`variant="gabc"`, Zhu & Kwong 2010) with parameter `C`.
- Quick ABC strategy (`variant="qabc"`, Karaboga & Gorkemli 2014) with neighborhood radius `r`.
- Modified ABC strategy (`variant="mabc"`, Akay & Karaboga 2012) with parameters `MR` and `SF`.
- `Colony` ask/tell engine with phase accounting, sense-aware greedy selection, and `max_evals` / `max_iters` / `stall_evals` convergence.
- Public `ABC` façade with ask/tell delegation and `minimize(objective)` sugar for all four variants.
- Root exports: `ABC`, `ContinuousSpace`, `Solution`, `__version__`.
- Benchmark objectives: Sphere, Rastrigin, Rosenbrock, Griewank, Ackley (vectorized).
- Literature oracle for Original ABC vs Karaboga & Akay (2009) Table 13 Sphere (mean best).
- Literature oracle for GABC vs Zhu & Kwong (2010) Table 3 Sphere, ``C=1.5`` (mean best).
- Literature oracle for qABC vs Karaboga & Gorkemli (2014) Table 10 Sphere, ``r=1`` (mean best).
- Literature oracle for MABC vs Akay & Karaboga (2012) Table 2 Sphere, ``MR=0.5``, ``SF=1`` (mean best).
- Example notebooks under ``examples/`` (ask/tell Sphere, variant compare, literature smoke, custom objective, system integration) with nbmake CI.
- Sphinx content for variants (primary citations), architecture layers, limitations, FAQ (ECabc disambiguation), and public API autodoc.
- Dependabot weekly updates for ``pip`` and ``github-actions``.
- GitHub Release–triggered PyPI publish workflow (OIDC trusted publishing).

### Fixed

- qABC onlooker neighborhoods use per-source mean distance (Eq. 6) and apply candidates to the neighborhood-best index.
- Corrected Akay & Karaboga (2012) DOI to ``10.1016/j.ins.2010.07.015``.
- CI literature oracles use reduced evaluation-budget smokes; full paper protocols are ``@pytest.mark.slow``. Workflow consolidated with pip cache for faster PR checks.

[Unreleased]: https://github.com/tjkessler/swarm-seek/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/tjkessler/swarm-seek/releases/tag/v0.3.0
[0.2.0]: https://github.com/tjkessler/swarm-seek/releases/tag/v0.2.0
[0.1.1]: https://github.com/tjkessler/swarm-seek/releases/tag/v0.1.1
[0.1.0]: https://github.com/tjkessler/swarm-seek/releases/tag/v0.1.0
