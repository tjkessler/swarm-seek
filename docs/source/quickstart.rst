Quickstart
==========

Minimize a function
-------------------

.. code-block:: python

   from swarm_seek import ABC, ContinuousSpace
   from swarm_seek.benchmarks import sphere

   space = ContinuousSpace([(-5.0, 5.0)] * 5)
   best = ABC(space, max_evals=5_000, seed=0).minimize(sphere)
   print(best.x, best.fitness)

The objective receives candidates as an array of shape ``(n, n_dim)`` and returns ``n``
values. If yours handles one point at a time, loop over the rows:

.. code-block:: python

   from swarm_seek import ABC, ContinuousSpace

   def cost(x, y):
       return (x - 1.5) ** 2 + (y + 0.5) ** 2

   space = ContinuousSpace([(-5.0, 5.0), (-5.0, 5.0)])
   best = ABC(space, max_evals=2_000, seed=0).minimize(
       lambda candidates: [cost(*row) for row in candidates]
   )
   print(best.x)  # close to [1.5, -0.5]

An optimizer runs once. Create a new one for another objective or another seed.

If larger values are better, pass ``sense="maximize"`` to ``ABC``. The method is still
called ``minimize``.

Ask/tell loop
-------------

Ask/tell leaves evaluation to you, for example to run a batch in parallel or on another
machine. Report the values in the order of the candidates.

.. code-block:: python

   from swarm_seek import ABC, ContinuousSpace
   from swarm_seek.benchmarks import rastrigin

   space = ContinuousSpace([(-5.12, 5.12)] * 5)
   colony = ABC(space, variant="gabc", max_evals=5_000, seed=0)
   while not colony.converged:
       candidates = colony.ask()
       colony.tell(rastrigin(candidates))
   print(colony.best.fitness)

Settings
--------

``variant``
   How bees propose candidates (default ``"original"``). See :doc:`variants` for which one
   to use.
``pop_size``
   Number of food sources, the solutions that the colony keeps and improves (default 20).
   More sources explore more broadly but need more evaluations: a :ref:`cycle <phases>`
   costs ``2 * pop_size``. Values from 10 to 50 are common. In our tests with 5 to 20
   dimensions, about 5 worked best for up to about 1,000 evaluations and 5 to 8 for up to
   about 5,000. More sources only pay off with larger budgets, and the more dimensions
   there are, the larger the budget has to be.
``limit``
   How many failed attempts in a row a food source survives before it is replaced by a
   random one. The default, ``pop_size * n_dim``, is the usual choice in the literature.
``max_evals``, ``max_iters``, ``stall_evals``
   Stop after this many evaluations, cycles, or evaluations without improvement. Set at
   least one of the first two. ``max_evals`` is never exceeded; the other two are checked
   after each batch.
``seed``
   Makes a run repeatable.

Constraints and failures
------------------------

Return ``inf`` (``-inf`` when maximizing) for candidates that violate a constraint or
cannot be evaluated. They are never returned as the best solution, and bees search at
random until they find a feasible point.

.. code-block:: python

   import numpy as np

   from swarm_seek import ABC, ContinuousSpace

   def constrained(x):
       value = np.sum(x**2, axis=1)
       return np.where(x[:, 0] + x[:, 1] >= 1.0, value, np.inf)

   space = ContinuousSpace([(-5.0, 5.0)] * 2)
   best = ABC(space, max_evals=20_000, seed=0).minimize(constrained)
   print(best.x)  # close to [0.5, 0.5]

Random points rarely hit a small feasible region. If you can measure the violation, here
``1 - x[:, 0] - x[:, 1]``, return a penalty instead of ``inf`` that is larger than any
feasible value and grows with the violation. It shows the bees the way to the feasible
region.

If the objective raises an exception, call ``minimize`` of the same optimizer again to
continue with the batch that failed.

Permutations
------------

``variant="cabc"`` searches orderings, such as routes:

.. code-block:: python

   from swarm_seek import ABC, PermutationSpace
   from swarm_seek.benchmarks import random_cities, tour_length

   cities = random_cities(12, seed=0)
   best = ABC(
       PermutationSpace(12), variant="cabc", max_evals=10_000, seed=0
   ).minimize(lambda tours: tour_length(tours, cities))
   order = best.x.astype(int)  # permutations are stored as floats
   print(order, best.fitness)

In our tests with 25 and 50 cities, a ``pop_size`` of 5 to 10 worked better than the default
with a few hundred evaluations per city. With a few thousand per city, the default was as
good or better.

Examples
--------

The repository's
`examples/ <https://github.com/tjkessler/swarm-seek/tree/main/examples>`_ directory has
runnable notebooks:

* ``01_ask_tell_sphere.ipynb``: the ask/tell loop
* ``02_variant_compare.ipynb``: the continuous variants side by side
* ``03_published_results.ipynb``: reproduce part of a published table
* ``04_custom_objective.ipynb``: bring your own objective
* ``05_system_integration.ipynb``: drive a ``Colony`` from a larger system
* ``06_sklearn_abcsearchcv.ipynb``: tune a scikit-learn model
* ``07_optuna_abcsampler.ipynb``: use the Optuna sampler
