:description: Minimize a Python function with Artificial Bee Colony optimization in five lines, then use ask/tell, constraints, and permutations.

Quickstart
==========

Install Swarm Seek first (:doc:`installation`).

.. only:: development

   These examples are for the development version. Some may not run with the latest release.

Minimize a function
-------------------

.. code-block:: python

   from swarm_seek import ABC, ContinuousSpace
   from swarm_seek.benchmarks import sphere

   space = ContinuousSpace([(-5.0, 5.0)] * 5)
   best = ABC(space, max_evals=5_000, seed=0).minimize(sphere)
   print(best.fitness)  # about 7e-13; the minimum is 0
   print(best.x)  # five numbers close to 0

This uses the classical algorithm. ``variant="gabc"`` is usually better; see :doc:`variants`.

:class:`~swarm_seek.ContinuousSpace` holds the bounds of each parameter, and
:class:`~swarm_seek.ABC` is the optimizer. The objective receives candidates as an array of
shape ``(n, n_dim)`` and returns ``n`` values. If yours handles one point at a time, loop
over the rows:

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

.. _ask-tell:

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
   print(colony.best.fitness)  # about 4e-12; the minimum is 0

:doc:`recipes` shows how to evaluate in parallel, record progress, and save and resume a run.

.. _settings:

Settings
--------

``variant``
   How bees propose candidates (default ``"original"``). See :doc:`variants` for which one
   to use.
``pop_size``
   Number of food sources, the solutions that the colony keeps and improves (default 20).
   More sources explore more broadly but need more evaluations: a :ref:`cycle <phases>`
   costs ``2 * pop_size``. Values from 10 to 50 are common in the literature, but in our
   tests 5 to 8 worked better with up to about 1,000 evaluations per dimension (see
   :doc:`variants`).
``limit``
   How many failed attempts in a row a food source survives before it is replaced by a
   random one. The default, ``pop_size * n_dim``, is the usual choice in the literature.
``max_evals``, ``max_iters``, ``stall_evals``
   Stop after this many evaluations, cycles, or evaluations without improvement. Set at
   least one of the first two. ``max_evals`` is never exceeded; the other two are checked
   after each batch.
``seed``
   Makes a run repeatable with the same versions of Swarm Seek and NumPy and the same
   backend. Other versions can give different results.

.. _constraints:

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
   print(best.x)  # within a few hundredths of [0.5, 0.5]

Random points rarely hit a small feasible region. If you can measure the violation, here
``1 - x[:, 0] - x[:, 1]``, return a penalty instead of ``inf`` that is larger than any
feasible value and grows with the violation. It shows the bees the way to the feasible
region.

If the objective raises an exception, call ``minimize`` of the same optimizer again to
continue with the batch that failed.

.. _permutations:

Permutations
------------

``variant="cabc"`` searches orderings, such as routes (the traveling salesman problem):

.. code-block:: python

   import numpy as np

   from swarm_seek import ABC, PermutationSpace

   cities = np.random.default_rng(0).uniform(size=(12, 2))
   distance = np.linalg.norm(cities[:, None] - cities[None], axis=-1)

   def length(tours):
       tours = tours.astype(int)  # permutations arrive as floats
       return distance[tours, np.roll(tours, -1, axis=1)].sum(axis=1)

   best = ABC(
       PermutationSpace(12), variant="cabc", max_evals=10_000, seed=0
   ).minimize(length)
   print(best.x.astype(int), best.fitness)  # 3.4133 is the shortest possible length

.. image:: _static/figures/tour-light.gif
   :class: only-light
   :width: 400
   :alt: Animation: a round trip through 20 cities with many crossings, 9.18 long, becomes
      one without crossings, 4.37 long.

.. image:: _static/figures/tour-dark.gif
   :class: only-dark
   :width: 400
   :alt: Animation: a round trip through 20 cities with many crossings, 9.18 long, becomes
      one without crossings, 4.37 long.

The animation shows a run with 20 cities. It ends with the shortest possible tour. Of 20
runs with different seeds and 40,000 evaluations, 11 did. For plain tours like these,
dedicated heuristics such as 2-opt are faster and better, above all with many cities.
``cabc`` is meant for orderings with a cost of their own, such as schedules.

In our tests with 25 and 50 cities, a ``pop_size`` of 5 to 10 worked better than the default
with a few hundred evaluations per city. With a few thousand per city, the default was as
good or better.

Examples
--------

The repository's
`examples/ <https://github.com/tjkessler/swarm-seek/tree/main/examples>`_ directory has
runnable notebooks:

* `04_custom_objective.ipynb
  <https://github.com/tjkessler/swarm-seek/blob/main/examples/04_custom_objective.ipynb>`__:
  bring your own objective
* `01_ask_tell_sphere.ipynb
  <https://github.com/tjkessler/swarm-seek/blob/main/examples/01_ask_tell_sphere.ipynb>`__:
  the ask/tell loop
* `05_system_integration.ipynb
  <https://github.com/tjkessler/swarm-seek/blob/main/examples/05_system_integration.ipynb>`__:
  parallel evaluation, a progress log, and resuming
* `06_sklearn_abcsearchcv.ipynb
  <https://github.com/tjkessler/swarm-seek/blob/main/examples/06_sklearn_abcsearchcv.ipynb>`__:
  tune a scikit-learn model
* `07_optuna_abcsampler.ipynb
  <https://github.com/tjkessler/swarm-seek/blob/main/examples/07_optuna_abcsampler.ipynb>`__:
  use the Optuna sampler
* `02_variant_compare.ipynb
  <https://github.com/tjkessler/swarm-seek/blob/main/examples/02_variant_compare.ipynb>`__:
  the continuous variants side by side
* `03_published_results.ipynb
  <https://github.com/tjkessler/swarm-seek/blob/main/examples/03_published_results.ipynb>`__:
  reproduce part of a published table
