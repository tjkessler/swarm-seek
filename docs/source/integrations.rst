Hyperparameter search
=====================

Both adapters use gbest-guided ABC with 5 food sources (``pop_size=5``) by default. In our
tests with two to five parameters, about 5 worked best for up to about 500 evaluations. With
more evaluations, 8 to 10 were better on average, because fewer runs got stuck. With 5 food
sources, gbest-guided ABC was the best variant from about 300 evaluations on. With more
parameters, the best variant depends on the problem, so compare a few :doc:`variants`.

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
   print(search.best_params_, search.best_score_)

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
   print(study.best_params)

Float, integer, and categorical parameters are supported, including ``log`` and ``step``.
See the class documentation for how it treats failed, pruned, enqueued, conditional, and
parallel trials.
