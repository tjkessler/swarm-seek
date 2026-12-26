:description: Tune scikit-learn models with ABCSearchCV and Optuna studies with ABCSampler, both based on Artificial Bee Colony optimization.

Hyperparameter search
=====================

:class:`~swarm_seek.integrations.ABCSearchCV` tunes scikit-learn models, and
:class:`~swarm_seek.integrations.ABCSampler` is a sampler for Optuna. They need the extra
``sklearn`` or ``optuna`` (see :doc:`installation`).

Both adapters use gbest-guided ABC with 5 food sources (``pop_size=5``) by default. In
:doc:`our tests <variants>`, that worked best with up to about 200 evaluations per
parameter. With more, try 8. With five or more parameters and fewer than about 60
evaluations for each, ``qabc`` was often slightly better.

The colony needs a few cycles of ``2 * pop_size`` evaluations to learn anything. With about
5 evaluations per parameter or fewer, random search does about as well or better. This is
for smooth test functions; real models can need more.

scikit-learn
------------

:class:`~swarm_seek.integrations.ABCSearchCV` works like
:class:`~sklearn.model_selection.RandomizedSearchCV`:

.. code-block:: python

   from scipy.stats import loguniform
   from sklearn.datasets import load_iris
   from sklearn.svm import SVC

   from swarm_seek.integrations import ABCSearchCV

   X, y = load_iris(return_X_y=True)
   search = ABCSearchCV(
       SVC(),
       {"C": loguniform(1e-2, 1e3), "kernel": ["linear", "rbf"]},
       n_iter=60,
       random_state=0,
   )
   search.fit(X, y)
   print(search.best_params_, search.best_score_)  # C near 5.7 with "rbf", 0.987

On an easy problem like this one, random search finds equally good settings, so compare both
on your own model.

Parameters can be ``scipy.stats`` distributions or sequences of values. Differences from
``RandomizedSearchCV``:

* Each batch depends on the scores of the one before, so only one batch (at most
  ``pop_size`` candidates) runs in parallel.
* ``n_iter`` counts distinct candidates. The colony often returns to a candidate that it
  has already scored, mostly with integers or listed values and at the ends of a range. It
  then uses the known score. ``n_iter`` must be at least ``pop_size``. The search ends early
  if the colony finds nothing new.
* Unbounded tails of a distribution are cut off at its 0.1% or 99.9% quantile.
* The default ``n_iter`` is 50.
* A batch in which every fit fails is skipped with a warning, although its candidates count
  toward ``n_iter``. The search only raises an error if no fit succeeds at all, or with
  ``error_score="raise"``.
* Sequences are treated as ordered, so list numeric values in order.
* Distributions need a ``ppf`` method, and a list of parameter dicts is not supported.
* With several metrics, ``refit`` must name the one that guides the search.

Optuna
------

:class:`~swarm_seek.integrations.ABCSampler` is an Optuna sampler for single-objective
studies:

.. code-block:: python

   import math

   import optuna

   from swarm_seek.integrations import ABCSampler

   def objective(trial):
       x = trial.suggest_float("x", -5.0, 5.0)
       rate = trial.suggest_float("rate", 1e-5, 1e-1, log=True)
       return x**2 + math.log10(rate / 1e-3) ** 2

   optuna.logging.set_verbosity(optuna.logging.WARNING)
   study = optuna.create_study(sampler=ABCSampler(seed=0))
   study.optimize(objective, n_trials=100)
   print(study.best_params)  # x close to 0, rate close to 0.001

Float, integer, and categorical parameters are supported, including ``log`` and ``step``.

**Compared with TPE**, the default sampler of Optuna: on our five test functions with 2 and
5 parameters, by the median of 20 runs, TPE was better in 9 of 10 cases with 10 trials per
parameter, and ``ABCSampler`` in 9 of 10 with 80. In between, it depended on the function.
If the parameters depend strongly on each other, TPE stays ahead for longer. To repeat this,
run ``python scripts/compare_methods.py samplers --dims 2 5 --budgets 10 20 40 80`` in a
clone of the repository.

**Good to know:**

* With ``n_jobs`` above 1, some trials are sampled at random, because the colony has to wait
  for results. The more jobs, the more random trials.
* The colony starts again when a study is loaded from a database. Keep the ``Study`` object
  if you can.
* Seeded runs are repeatable only with ``n_jobs=1``.

The documentation of :class:`~swarm_seek.integrations.ABCSampler` has the details, also on
failed, pruned, enqueued, and conditional trials.
