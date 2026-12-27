:description: Frequently asked questions about Swarm Seek, a Python library for Artificial Bee Colony optimization.

FAQ
===

Why does my objective receive a 2-D array?
------------------------------------------

Candidates are evaluated in batches of shape ``(n, n_dim)``, which lets you vectorize or
parallelize (see :doc:`recipes`). For a function of a single point, loop over the rows as
shown in the :doc:`quickstart`.

How many evaluations do I need?
-------------------------------

At least several cycles of ``2 * pop_size``. A few thousand evaluations are typical for ten
dimensions. With such budgets, reduce ``pop_size`` to between 5 and 8 (see :doc:`variants`).

How is Swarm Seek different from ECabc?
---------------------------------------

`ECabc <https://github.com/ECRL/ECabc>`_ uses Artificial Bee Colony to tune the parameters
of a user-supplied function. The author of Swarm Seek is one of its authors. Swarm Seek is a
general optimization library with several ABC variants, an ask/tell interface, and tuning
adapters on top. Both export a class named ``ABC``:

* ``from swarm_seek import ABC``
* ``from ecabc import ABC``

.. _comparison:

How does it compare with other optimizers?
------------------------------------------

**SciPy.** We compared ``gabc`` with two of its global optimizers on our five test functions
in 5, 10, and 20 dimensions with 50, 200, and 1,000 evaluations per dimension. That makes 45
cases, each decided by the median of 20 runs. ``gabc`` had the small ``pop_size``
recommended under :doc:`variants`:

* It was better than ``differential_evolution`` in 44 cases, and in 43 when that had a small
  population as well (``popsize=5``).
* Against ``dual_annealing``, which adds a gradient-based local search, it was about even.
  ``gabc`` was better in 24 cases, among them all on Ackley and 8 of 9 on Rastrigin.
  ``dual_annealing`` was better every time on Rosenbrock, often by many orders of magnitude.

We also rotated Ackley and Rastrigin in 5 and 10 dimensions, so that the parameters depend on
each other. There, ``gabc`` and ``differential_evolution`` with the small population were
about even.

**Optuna.** With few trials, its default sampler is better than ``ABCSampler``, with many it
is the other way around. See :doc:`integrations`.

``python scripts/compare_methods.py --help``, in a clone of the repository, lists the commands
that repeat these comparisons. We have not compared Swarm Seek with CMA-ES or other libraries.

Why not use MEALPY or NiaPy?
----------------------------

Those frameworks offer many algorithms, including the original ABC. Swarm Seek covers only
ABC, but with several published variants and documented validation.
