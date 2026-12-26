Variants
========

Choose a variant with ``ABC(..., variant="...")``. All of them share the phases of Original
ABC, which some papers call basic ABC. They differ in how a bee proposes a new candidate
from its food source, one of the solutions that the colony keeps and improves.

.. list-table::
   :header-rows: 1
   :widths: 12 20 34 34

   * - Key
     - Name
     - How candidates are proposed
     - Parameters
   * - ``original``
     - Original ABC
     - Move one coordinate relative to another, random food source
     - none
   * - ``gabc``
     - Gbest-guided ABC
     - As ``original``, plus a pull toward the best solution so far
     - ``C`` (above 0, default 1.5): strength of the pull
   * - ``qabc``
     - Quick ABC
     - :ref:`Onlookers <phases>` search around the best source in a neighborhood
     - ``r`` (0 or more, default 1.0): neighborhood radius
   * - ``mabc``
     - Modified ABC
     - Move each coordinate with some probability
     - ``MR`` (0 to 1, default 0.4): that probability; ``SF`` (above 0, default 1.0): step
       size
   * - ``cabc``
     - Combinatorial ABC
     - Swap two positions or move one, on a :class:`~swarm_seek.PermutationSpace`
     - ``operator``: ``"swap"``, ``"insertion"``, or ``"random"`` (default), which mixes
       the two

Pass parameters by name, for example ``ABC(space, variant="gabc", C=2.0)``. The
:doc:`adapters <integrations>` take them as ``variant_params={"C": 2.0}``. Unknown names
raise an error.

Which one should I use?
-----------------------

It depends on how many evaluations you can afford. We compared the median results of the
variants on the five functions in ``swarm_seek.benchmarks`` in 5 to 30 dimensions, with
default settings:

* ``qabc`` was best on almost all of them with fewer than about 200 evaluations per
  dimension.
* In between, the best variant differed between functions.
* ``gabc`` was best on all but Rosenbrock with about 1,000 per dimension.
* With 5,000 per dimension, every variant came within ``1e-4`` of the optimum on most
  functions. The exceptions were Rosenbrock for all variants, Rastrigin in 20 and 30
  dimensions for ``mabc``, and Griewank in 5 and 10 dimensions, where about half of the
  runs fell short (about a quarter with ``gabc``).

With only 5 food sources, as in the :doc:`hyperparameter search <integrations>` adapters,
``gabc`` was already best from about 300 evaluations in 2 to 5 dimensions. In 10 and 20
dimensions, ``qabc`` was best on almost all functions with 25 to 60 evaluations per
dimension. With more, the best variant differed between functions. With fewer than 15,
``mabc`` was slightly better on Sphere, Rosenbrock, and Griewank.

``original`` is the classical baseline.
``mabc`` changes several coordinates at once. Its authors found this useful for rotated and
composite functions, but basic ABC better on simple ones, and we see the same on Rastrigin.

Your problem will differ from these test functions, so compare a few variants over several
seeds.

Search equations
----------------

A bee at food source :math:`x_i` proposes a candidate :math:`v_i` that differs from it in
one random coordinate :math:`j`. It uses a random partner :math:`x_k`, which is another
food source (:math:`k \ne i`):

.. math::

   \text{original:}\quad v_{ij} = x_{ij} + \phi (x_{ij} - x_{kj})

.. math::

   \text{gabc:}\quad v_{ij} = x_{ij} + \phi (x_{ij} - x_{kj}) + \psi (y_j - x_{ij})

Here :math:`\phi` is uniform in :math:`[-1, 1]`, :math:`\psi` is uniform in
:math:`[0, C]`, and :math:`y` is the best solution so far.

``mabc`` applies the ``original`` equation to every coordinate with probability ``MR``, and
to at least one. It draws :math:`\phi` from :math:`[-SF, SF]` for each coordinate and uses the
same partner :math:`x_k` for all of them.

``qabc`` changes only the onlookers. An onlooker that has chosen source :math:`m` applies
the ``original`` equation to the best source among

.. math::

   \{\, i : d(x_m, x_i) \le r \cdot \bar d_m \,\},

where :math:`d` is the Euclidean distance and :math:`\bar d_m` its mean from :math:`x_m` to
the other sources.

.. _phases:

Phases of a cycle
-----------------

Let ``SN`` be ``pop_size``.

1. **Employed bees** propose one candidate for each of the ``SN`` food sources.
2. **Onlooker bees**, ``SN`` of them, each pick a food source with a probability
   proportional to its nectar, ``1 / (1 + f)`` for ``f >= 0`` and ``1 + |f|`` otherwise,
   and propose a candidate for it.
3. **A scout** replaces the most exhausted food source with a random one if it has
   failed to improve more than ``limit`` times in a row.

A candidate replaces its food source only if it is better. Maximizing ``f`` is identical
to minimizing ``-f``. Candidates outside the box are clipped to it. At an infeasible food
source, whose value is ``inf``, bees propose random points instead.

.. _deviations:

Differences from the papers
---------------------------

* **Batches.** The papers evaluate bees one at a time, so later bees benefit from earlier
  improvements in the same phase. Ask/tell needs whole batches, so all bees of a phase
  start from the same population. This costs evaluations. We measured how many more it takes
  to reach the same value as a bee-by-bee version, with 20 food sources on the five
  benchmark functions in 2 to 20 dimensions. For ``original``, ``gabc``, and ``mabc`` it was
  typically less than 15%, and about 40% at worst. ``qabc`` pays more at small budgets:
  typically about 65% at 50 evaluations per dimension, 40% at 100, and 10% at 300.
* **Onlookers** draw their food sources independently, with probabilities that grow with
  the quality of the source. The papers' pseudo-code cycles through the sources and accepts
  each with this probability, which has nearly the same effect.
* **Comparisons** use the objective itself. The papers compare ``1 / (1 + f)``, which
  cannot tell values below about ``1e-16`` apart. Swarm Seek therefore reaches much
  smaller values than the published ones on functions such as Sphere.
* **Maximization.** The papers use the objective itself as nectar when maximizing, which
  only works for positive values. Swarm Seek minimizes the negated objective instead.
* **MABC** always moves at least one coordinate. The paper implies this by describing
  ``MR=0`` as changing one parameter. ``SF`` stays fixed; the paper's adaptive scaling
  factor is not implemented.
* **CABC** is not the published algorithm. It keeps the idea of running ABC on tours but
  uses generic swap and insertion moves. Its authors use the greedy sub-tour mutation
  (GSTM) operator, according to a later paper of theirs (Gorkemli & Karaboga, 2013).

Custom variants
---------------

Subclass :class:`~swarm_seek.variants.BaseStrategy` and implement ``propose``. Parameters
are optional; each has a default and a function that returns the checked value:

.. code-block:: python

   import numpy as np

   from swarm_seek import ABC, ContinuousSpace
   from swarm_seek.benchmarks import sphere
   from swarm_seek.errors import ParameterError
   from swarm_seek.variants import BaseStrategy, Parameter

   def positive(name, value):
       if not value > 0:
           raise ParameterError(f"{name} must be positive; got {value!r}.")
       return float(value)

   class GaussianStep(BaseStrategy):
       name = "gaussian"
       citation = "none"
       parameters = {"sigma": Parameter(0.1, positive)}

       def propose(
           self, population, sources, rng, *, best, backend, space, params
       ):
           noise = rng.normal(0.0, params["sigma"], size=(sources.size, space.n_dim))
           return space.repair(population[sources] + noise)

   space = ContinuousSpace([(-1.0, 1.0)] * 3)
   optimizer = ABC(space, strategy=GaussianStep(), sigma=0.05, seed=0)
   print(optimizer.minimize(sphere, max_evals=1_000))

To select it by name, also in the :doc:`adapters <integrations>`, register it in every
process with
``register_variant("gaussian", GaussianStep)`` from ``swarm_seek.variants``.

References
----------

* Karaboga, D. (2005). *An idea based on honey bee swarm for numerical optimization*.
  Technical Report TR06, Erciyes University.
* Karaboga, D., & Basturk, B. (2007). A powerful and efficient algorithm for numerical
  function optimization: artificial bee colony (ABC) algorithm. *Journal of Global
  Optimization*, 39(3), 459–471. https://doi.org/10.1007/s10898-007-9149-x
* Zhu, G., & Kwong, S. (2010). Gbest-guided artificial bee colony algorithm for numerical
  function optimization. *Applied Mathematics and Computation*, 217(7), 3166–3173.
  https://doi.org/10.1016/j.amc.2010.08.049
* Karaboga, D., & Gorkemli, B. (2011). A combinatorial Artificial Bee Colony algorithm for
  traveling salesman problem. *INISTA 2011*, 50–53.
  https://doi.org/10.1109/INISTA.2011.5946125
* Akay, B., & Karaboga, D. (2012). A modified artificial bee colony algorithm for
  real-parameter optimization. *Information Sciences*, 192, 120–142.
  https://doi.org/10.1016/j.ins.2010.07.015
* Gorkemli, B., & Karaboga, D. (2013). Quick combinatorial artificial bee colony (qCABC)
  optimization algorithm for TSP. *ISCIM 2013*, 97–101.
  https://dspace.epoka.edu.al/handle/1/849
* Karaboga, D., & Gorkemli, B. (2014). A quick artificial bee colony (qABC) algorithm and
  its performance on optimization problems. *Applied Soft Computing*, 23, 227–238.
  https://doi.org/10.1016/j.asoc.2014.06.035
