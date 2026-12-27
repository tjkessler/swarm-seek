:description: How Swarm Seek's Artificial Bee Colony variants compare with 48 published results, and what the comparison can and cannot show.

Validation
==========

In short: of 85 published means, 48 are large and stable enough to compare. Swarm Seek
reproduces all 48 within a factor of 3, and 45 of them within a factor of 2. This is strong
evidence for ``mabc`` and weaker evidence for ``original``. For ``gabc`` and ``qabc`` there
are no usable published means, so only their equations and their convergence are checked.
``cabc`` is not the published algorithm and has only a functional test.

.. image:: _static/figures/validation-light.png
   :class: only-light
   :alt: Mean of Swarm Seek divided by the published mean for 48 experiments. All lie between
      one third and three, and 45 between one half and two.

.. image:: _static/figures/validation-dark.png
   :class: only-dark
   :alt: Mean of Swarm Seek divided by the published mean for 48 experiments. All lie between
      one third and three, and 45 between one half and two.

What is checked
---------------

.. list-table::
   :header-rows: 1
   :widths: 40 12 12 12 12 12

   * - Check
     - original
     - mabc
     - gabc
     - qabc
     - cabc
   * - Every proposal equals the equation given in :doc:`variants`
     - yes
     - yes
     - yes
     - yes
     - –
   * - Converges like a separately written bee-by-bee reference
     - yes
     - yes
     - yes
     - yes
     - –
   * - Published means are reproduced within a factor of 3
     - 19 of 19
     - 29 of 29
     - –
     - –
     - –
   * - Reaches the rounding floor on Sphere (explained below)
     - yes
     - yes
     - yes
     - yes
     - –
   * - Finds the optimal tour of 12 cities on a circle
     - –
     - –
     - –
     - –
     - yes

A dash means that the check does not apply or has not been made.

For the second check, each variant runs on 10-dimensional Ackley and Rastrigin. Its results
have to be closer to the reference of the same variant than to those of the other three.
In the last check, guessing as many random tours as ``cabc`` evaluates does not find the
optimum.

For GABC and qABC, the only published means recorded in Swarm Seek are at the rounding floor
(see below), so they say nothing about the search equation. The first two checks cover those
variants instead. The equations were taken from the papers cited under :doc:`variants`; only
Akay & Karaboga (2012) was available to re-check for this version. The two checks use the
same transcription of each equation, so they would not notice one that was copied wrongly
from its paper.

Published means
---------------

Akay & Karaboga (2012) report the mean best value of 30 runs for many settings of basic
(original) and modified ABC, on 10-dimensional problems with 30,000 evaluations and a
colony of 10 bees (5 food sources). The table compares every ABC cell of their Tables 2
and 3 that

* uses one of the five functions in ``swarm_seek.benchmarks``,
* uses a fixed ``SF``, because the paper's adaptive rule is not implemented,
* has a published mean above 0.001, and
* has a standard deviation below three times its mean.

The last two rules leave out 33 means close to the rounding floor and 4 that are decided by
a few outlying runs. Table 4 of the paper also has results for basic ABC, but not the number
of evaluations behind them.

The paper averages 30 runs per cell. The Swarm Seek column averages 1,000, which makes most
ratios stable to within a few percent. "Table" and "Row" refer to the paper, ± marks the
standard deviation between runs, and "Ratio" is the Swarm Seek mean over the published mean.
A few cells depend on rare runs that get stuck. For Griewank with ``limit=3000`` or
``limit=5000``, about one run in 1,000 ends far from the optimum, so other sets of 1,000
seeds gave ratios from about 0.9 to more than 2.

.. csv-table::
   :file: published_results.csv
   :header-rows: 1

All 48 ratios lie between 1/3 and 3, 45 lie between 1/2 and 2, and their geometric mean is
0.99.

The published means of 30 runs vary too, but that does not explain every difference: about
14 of them lie outside the range that contains 95% of our own 30-run means, where two or
three would be expected. To find out why, we ran seven of these cells with the bee-by-bee
reference, at least 600 times each:

* The reference gives nearly the same ratios as Swarm Seek, so evaluating bees in batches is
  not the reason.
* Of the five functions, the paper starts all but Rosenbrock from only part of the search
  range, while Swarm Seek starts from all of it. With the paper's starting range, the
  reference comes closer to the published mean in five cells. For Ackley with ``SF=0.1``,
  the ratio changes from 0.45 to 1.03. For Rastrigin with ``limit=5000``, it only changes
  from about 0.4 to 0.55, but that published mean is itself uncertain (2.02 ± 3.35).
* Rastrigin with ``MR=0.7`` stays about 2.5 times worse than published with either range. We
  have no explanation for this cell.

With only 30 runs per cell, as in the paper, a few cells vary so much that all 48 agree
within a factor of 3 in only about 4 of 10 repeats. At least 45 agree in more than 99%.
This is what the slow tests require.

The cells are not independent. Swarm Seek runs the ``MR=0`` and ``limit=200`` rows with
identical settings, for example, although the paper reports different means for them.

The limit rows are run as basic ABC. The paper labels them inconsistently, but their
``limit=200`` entries resemble its basic ABC row and not its much worse ``MR=1`` row.

Rounding floors
---------------

The papers compare solutions by ``1 / (1 + f)``. In double precision that cannot
distinguish values of ``f`` below about ``1e-16``, so any variant that converges on Sphere
ends up with a mean near ``1e-16``, or 0 in papers that round it. Swarm Seek compares ``f``
directly and goes far below that. Reaching the floor shows that a variant converges, and
nothing more.

What the checks can detect
--------------------------

Agreement with a published mean is only evidence if a wrong algorithm would miss it. To
find out, we ran every cell 300 times with a different variant and its default parameters,
and counted the cells that still agree within a factor of 3:

.. list-table::
   :header-rows: 1

   * - Variant used
     - Of the 19 ``original`` cells
     - Of the 29 ``mabc`` cells
   * - the right one
     - 19
     - 29
   * - ``original``
     - –
     - 16
   * - ``gabc``
     - 14
     - 14
   * - ``qabc``
     - 17
     - 16
   * - ``mabc``
     - 17
     - 21 (published ``MR`` and ``SF`` ignored)

Only the right variant agrees with all cells, but many cells cannot tell variants apart.
On Rosenbrock every variant ends up close to the published values, and on Griewank most
do. Rastrigin, Ackley, and the single Sphere cell discriminate best: there a wrong
variant often misses by orders of magnitude. The test suite includes such cases and
requires them to fail.

The published means are therefore strong evidence for MABC, whose cells vary its
parameters, and weaker evidence for the details of Original ABC. For those, and for GABC and
qABC, rely on the first two checks in the table at the top. ``cabc`` only has the last one.
Even together, the checks do not catch everything: replacing every exhausted source instead
of one per cycle, for example, still agrees with the published means. Unit tests cover such
rules.

Reproduce it
------------

In a clone of the repository, installed as the `contributing guide
<https://github.com/tjkessler/swarm-seek/blob/main/CONTRIBUTING.md>`__ describes:

.. code-block:: bash

   # All published experiments with 30 runs per cell (several minutes):
   pytest -m slow

   # The table of published means. Without --runs, it uses 30 runs per cell:
   python scripts/reproduce_published_results.py --runs 1000 --jobs 9

   # Run every cell with another variant instead:
   python scripts/reproduce_published_results.py --runs 300 --impostor gabc

From Python, each cell is a :class:`~swarm_seek.benchmarks.LiteratureOracle`:

.. code-block:: python

   from swarm_seek.benchmarks import ORACLES

   oracle = ORACLES["akay_karaboga_2012_t3_rastrigin_MR=1"]
   bests = oracle.run(n_runs=5)
   print(bests.mean(), oracle.published_mean, oracle.agrees(bests))
