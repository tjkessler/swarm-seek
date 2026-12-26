Limitations
===========

* **Search spaces** are continuous boxes or permutations. Integer, categorical, and mixed
  variables are supported only through the :doc:`adapters <integrations>`.
* **Single objective.** There is no multi-objective or Pareto search.
* **Constraints** other than bounds have to be expressed in the objective, as a penalty or
  by returning ``inf`` (see :doc:`quickstart`), or in a search space of your own.
  ``ABCSampler`` also accepts ``trial.set_constraint`` (Optuna 5 or newer).
* **Starting points** cannot be given. The first ``pop_size`` points are always random.
* **No gradients.** For smooth problems with one or few local minima, a gradient-based or
  local optimizer usually needs far fewer evaluations.
* **Noisy objectives** are not averaged. A lucky evaluation is kept as the best.
* **Repeated points:** the same point can be evaluated more than once. Swaps and insertions
  often lead back to an earlier order, above all with few elements. In a box, moves that
  leave it end on its boundary, so repeats are most common if the optimum lies on or near
  the boundary. Cache the results of an expensive objective. ``ABCSearchCV`` does so
  already. ``ABCSampler`` reuses the results of the colony's proposals, but trials with
  parameters that it samples at random can repeat earlier ones.
* **Batch updates** can cost some convergence speed compared with the published,
  one-bee-at-a-time algorithms. See :ref:`deviations`.
* **Validation** against published means covers ``original`` and ``mabc`` only. See
  :doc:`validation`.
* **qABC** compares every food source that an onlooker chose with all others, so its cost
  per cycle can grow with ``pop_size ** 2 * n_dim``.

Swarm Seek is not meant to become a general metaheuristics suite.
