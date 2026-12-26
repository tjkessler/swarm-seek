:description: Python library for Artificial Bee Colony (ABC) optimization of black-box functions, with an ask/tell interface and adapters for scikit-learn and Optuna.

Swarm Seek
==========

Swarm Seek minimizes or maximizes black-box functions, which you can evaluate but not
differentiate: a simulation, an experiment, or the validation error of a model. It
implements Artificial Bee Colony (ABC) optimization, a derivative-free swarm intelligence
method inspired by the way honey bees look for food. A colony keeps a set of candidate
solutions, its food sources. Bees try small changes to them, spend more attempts on the
better ones, and abandon those that no longer improve.

.. image:: _static/figures/colony-light.gif
   :class: only-light
   :alt: Animation: 14 food sources, spread at random over a landscape with many local
      minima, move toward the center. After 700 evaluations, 11 of them are in the lowest
      valley. The best value falls from 16 to 7e-6.

.. image:: _static/figures/colony-dark.gif
   :class: only-dark
   :alt: Animation: 14 food sources, spread at random over a landscape with many local
      minima, move toward the center. After 700 evaluations, 11 of them are in the lowest
      valley. The best value falls from 16 to 7e-6.

One run of ``variant="gabc"`` with two parameters. Orange: food sources. Gray: tries that
were not better. The background fades where the function is lower.

.. include:: _development_note.txt

.. only:: not development

   .. code-block:: bash

      pip install swarm-seek

A first example:

.. code-block:: python

   import numpy as np

   from swarm_seek import ABC, ContinuousSpace

   def rastrigin(x):  # one candidate per row; returns one value per row
       return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10, axis=1)

   space = ContinuousSpace([(-5.12, 5.12)] * 5)
   best = ABC(space, variant="gabc", max_evals=5_000, seed=0).minimize(rastrigin)
   print(best.fitness)  # about 4e-12

This function has more than 100,000 local minima. The global one is 0 at the origin. For a
function of a single point, see the :doc:`quickstart`.

Is it for you?
--------------

**It fits if**

* your parameters are real numbers within bounds, or an order such as a route;
* your parameters act mostly independently of each other, even if the function has many
  local minima;
* you can afford about 50 evaluations per parameter or more;
* you want to run the evaluations yourself, in parallel or on other machines;
* you need ABC itself, for example as a baseline in a study, with
  :doc:`documented validation <validation>`.

**Look elsewhere if**

* your parameters depend strongly on each other, so that several have to change together.
  Most variants change one at a time and can then :ref:`lose most of their lead over random
  search <rotated>`. Methods such as CMA-ES are made for such problems;
* your function is smooth with one or few minima. A gradient-based or local optimizer, such
  as those in ``scipy.optimize``, usually needs far fewer evaluations;
* you have several objectives, or integer or categorical parameters outside the scikit-learn
  and Optuna adapters;
* you tune a model with only a few dozen trials. In our tests, Optuna's default sampler was
  :doc:`better <integrations>` with 10 trials per parameter, and ``ABCSampler`` with 80.

See :doc:`limitations` for more, and the :ref:`FAQ <comparison>` for a comparison with SciPy
and Optuna.

Where to go next
----------------

.. list-table::
   :widths: 60 40

   * - Install it and run a first example
     - :doc:`installation`, :doc:`quickstart`
   * - Handle constraints or failed evaluations
     - :ref:`constraints`
   * - Evaluate in parallel, record progress, save and resume
     - :doc:`recipes`
   * - Choose a variant and its settings
     - :doc:`variants`
   * - Tune a scikit-learn model or use Optuna
     - :doc:`integrations`
   * - See how the results compare with published ones
     - :doc:`validation`
   * - Cite it
     - :doc:`citing`

`Source code <https://github.com/tjkessler/swarm-seek>`__ ·
`Issues and questions <https://github.com/tjkessler/swarm-seek/issues>`__ ·
`Changelog <https://github.com/tjkessler/swarm-seek/blob/main/CHANGELOG.md>`__

.. toctree::
   :hidden:
   :caption: User guide

   installation
   quickstart
   recipes
   variants
   integrations
   limitations
   faq

.. toctree::
   :hidden:
   :caption: Background

   validation
   architecture
   citing

.. toctree::
   :hidden:
   :caption: Reference

   api
   genindex
