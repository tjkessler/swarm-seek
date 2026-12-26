# Swarm Seek design

This document records why Swarm Seek exists and the decisions behind its design. It
describes the code on `main`. The [documentation](https://swarm-seek.readthedocs.io/)
covers how to use the library and is the reference for its API; earlier versions of this
document are in the Git history.

## Purpose

Artificial Bee Colony (ABC) is a widely cited metaheuristic, and most of its literature is
about variants of the original 2005 algorithm. Python packages reflect that only in part. Of
those we reviewed, most offer only the original algorithm or none, one adds modified
versions, and we found none that documents a comparison with published results.

Swarm Seek fills that gap with four priorities, in this order:

1. **Fidelity.** Variants implement the equations of a cited paper, and every known
   deviation is documented.
2. **Evidence.** Automated tests compare the library with published equations and results,
   and the documentation says which claims they support.
3. **Ask/tell first.** Users own evaluation, as in Nevergrad, pymoo, and Optuna.
4. **Small core.** NumPy is the only required dependency. Everything else is an extra.

### Non-goals

- A general metaheuristics suite (PSO, DE, GA, and so on)
- Multi-objective optimization
- Replacing hyperparameter frameworks: the adapters plug into scikit-learn and Optuna
- Exact reproduction of published tables, which is impossible without the original seeds

### Related work (reviewed July 2026; BeeOptimal, BeeColPy, and Tyrannis in December 2026)

| Project | Scope | What Swarm Seek adds |
| ------- | ----- | -------------------- |
| [MEALPY](https://github.com/thieu1995/mealpy) | Many metaheuristics; original ABC | Variants, validation, ask/tell |
| [NiaPy](https://github.com/NiaOrg/NiaPy) | Nature-inspired algorithms; original ABC | Variants, validation, ask/tell |
| [BeeColPy](https://pypi.org/project/beecolpy/) | Continuous and binary original ABC (deprecated since November 2026) | Variants, validation, ask/tell |
| [BeeOptimal](https://pypi.org/project/beeoptimal/) | Original ABC and modified, ABC/best, and directed versions | GABC, qABC, validation, ask/tell |
| [Tyrannis](https://pypi.org/project/tyrannis/) | Population-based optimizers, among them ABC, for many kinds of spaces; successor of BeeColPy | Variants, validation, ask/tell |
| [colonyx](https://pypi.org/project/colonyx/) | Rust-backed swarm algorithms | Variants, validation, ask/tell |
| [ECabc](https://github.com/ECRL/ECabc) | ABC as a tuner for the parameters of a function; co-written by the author of Swarm Seek | General optimization, variants |
| [Nevergrad](https://github.com/facebookresearch/nevergrad), [pymoo](https://pymoo.org/) | Ask/tell optimizers of many kinds | An ABC family |

## Architecture

Three parts can be exchanged: the **space** (how candidates are represented and kept
feasible), the **variant** (how candidates are proposed, for one kind of space), and the
**backend** (how the array arithmetic of the continuous variants runs). The **colony**
connects them and owns everything that must not differ between variants: evaluation
accounting, greedy selection, trial counters, and the best solution.

| Layer | Package | Contents |
| ----- | ------- | -------- |
| 5 | `integrations`, `benchmarks` | Adapters; test functions and published results |
| 4 | `abc` | `ABC`, the public façade |
| 3 | `colony` | `Colony`, the ask/tell engine |
| 2 | `variants` | Search equations on top of shared phase logic |
| 1 | `backends` | NumPy, Numba, and JAX kernels |
| 0 | `space`, `types`, `errors` | Foundation |

A layer imports only from lower layers or itself, and variants receive their backend from
the colony instead of importing one. `tests/test_package.py` enforces both rules.

## Decisions

Decisions marked "revised" changed after 0.2.0.

### Behavior

| Topic | Decision |
| ----- | -------- |
| Objective | `sense="minimize"` or `"maximize"`. Maximizing `f` is identical to minimizing `-f` (revised: it used a separate selection rule). |
| Bounds | Candidates are clipped to the box, as in Akay & Karaboga (2012). |
| Batches | `ask` returns the candidates of one phase, never an empty batch (revised: empty batches were a source of bugs). |
| Onlookers | Every onlooker's candidate is evaluated, even if several choose the same source (revised: they overwrote each other). |
| Comparison | Raw objective values are compared, not `1 / (1 + f)`, which saturates near `1e-16`. |
| Scouts | At most one per cycle, for the source with the most failures, once it exceeds `limit` (revised: every source at `limit`). |
| `limit` | Defaults to `pop_size * n_dim`, the convention in the literature (revised: 100). |
| Best solution | Kept separately from the population, so abandoning its source does not lose it (revised). |
| Budgets | `max_evals` or `max_iters` is required, and `stall_evals` is optional. `max_evals` is a hard limit (revised). |
| Infeasible points | Reported as `inf`, or `-inf` when maximizing (revised: rejected). Bees leave an infeasible food source for a random point. NaN is always an error. |
| Validation | Unknown or invalid parameters raise on construction (revised: ignored, or raised mid-run). |
| Random numbers | `numpy.random.Generator` only; one seed makes a run repeatable. |

### Backends

| Topic | Decision |
| ----- | -------- |
| Kernel | Backends compute `x + phi * (x - x_partner)` for selected rows. Variants add their own terms and repair (revised). |
| Default | NumPy (revised: `"auto"`). The kernel is a small part of a cycle, so Numba rarely repays its start-up time. |
| `"auto"` | Numba if it works, otherwise NumPy. Never JAX. |
| Precision | `float64` everywhere. The JAX backend must not change JAX's global settings (revised). |

### Combinatorial ABC

Tours are permutations of `0 … n-1`, stored as floats like every other candidate. The
operators are swap and insertion. According to a later paper by its authors (Gorkemli &
Karaboga, 2013), the published algorithm uses a different operator, the greedy sub-tour
mutation (GSTM). We could not obtain the 2011 paper, so `"cabc"` is documented as inspired
by it, and not as an implementation of it.

### Adapters

| Topic | Decision |
| ----- | -------- |
| Search space | Both adapters search the unit cube and decode each coordinate through the parameter's distribution, which handles logarithmic, integer, and categorical parameters uniformly (revised). |
| `ABCSearchCV` | Subclasses scikit-learn's `BaseSearchCV`, so scikit-learn owns scoring, refitting, and the estimator interface (revised). It is a semi-private class, but the established way to write a search estimator. |
| `ABCSampler` | Ties each proposal to its trial. Failed trials are infeasible, pruned trials keep their last value but count as no better than the study's median, and proposals whose trials never finish are given up (revised). |
| Repeats | A small move often leads back to the same integer, step, or category. Both adapters then reuse the known score instead of evaluating it again, and `n_iter` counts distinct candidates. `ABCSampler` only does so if the colony proposed every parameter that varies, because the score also depends on the others (revised). |
| Defaults | Gbest-guided ABC, the best variant for two to five parameters from about 60 evaluations per parameter, with 5 food sources, which worked best up to about 200 per parameter (revised). |

### Validation

Published values near `1e-16` only reflect rounding in the original programs, and every
variant reaches them on Sphere, so agreement there proves little. Validation therefore rests
on three checks (revised):

1. **Equations.** Every proposal is recomputed with scalar arithmetic.
2. **Convergence** is compared with a separate bee-by-bee implementation of the published
   pseudo-code, using variants that must *not* match as controls.
3. **Published means** far above rounding error are matched within a factor of 3 in either
   direction, again with controls that must fail. The full test allows 3 misses in 48
   cells, because a few cells vary widely between repeats.

Only Akay & Karaboga (2012) was available with usable numbers, so the third check covers
`"original"` and `"mabc"`. Many of its cells do not tell variants apart, which the
validation page quantifies. The first two checks are the ones that pin down the equations.

## Roadmap

- Published means for GABC and qABC, from the original papers
- The published CABC operator, once its paper is available
- Binary and mixed search spaces
- Further variants, if there is demand and a primary source to validate against
- 1.0 once the API has proven stable
