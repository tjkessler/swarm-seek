:description: How to evaluate candidates in parallel, record the progress of a run, save and resume it, and compare several seeds with Swarm Seek.

Recipes
=======

Evaluate in parallel
--------------------

The objective receives a whole batch of candidates, so it can hand them to a pool:

.. code-block:: python

   from concurrent.futures import ThreadPoolExecutor

   from swarm_seek import ABC, ContinuousSpace

   def cost(point):  # one slow evaluation
       x, y = point
       return (x - 1.5) ** 2 + (y + 0.5) ** 2

   space = ContinuousSpace([(-5.0, 5.0)] * 2)
   with ThreadPoolExecutor(max_workers=4) as pool:
       best = ABC(space, pop_size=8, max_evals=2_000, seed=0).minimize(
           lambda candidates: list(pool.map(cost, candidates))
       )
   print(best.x)  # close to [1.5, -0.5]

A batch has at most ``pop_size`` candidates, so more workers than that do not help. Threads
suit evaluations that wait for another program or a server. If the evaluation itself is
Python code that computes, use a ``ProcessPoolExecutor``. In a script, put everything below
the function definitions under ``if __name__ == "__main__":``, or the worker processes may
fail to start. The result is the same as without a pool.

If the evaluations run somewhere else, such as in a job queue or a laboratory, use the
:ref:`ask/tell loop <ask-tell>` instead.

Record progress
---------------

.. code-block:: python

   from swarm_seek import ABC, ContinuousSpace
   from swarm_seek.benchmarks import rastrigin

   optimizer = ABC(ContinuousSpace([(-5.12, 5.12)] * 5), max_evals=5_000, seed=0)
   history = []
   while not optimizer.converged:
       optimizer.tell(rastrigin(optimizer.ask()))
       history.append((optimizer.n_evals, optimizer.best.fitness))
   print(history[0], history[-1])  # from about 43 to about 7e-6

Plot ``history`` to see the convergence curve.

Stop at a target value or after some time
-----------------------------------------

Add your own condition to the loop, here a target value and a time limit (timeout):

.. code-block:: python

   import time

   from swarm_seek import ABC, ContinuousSpace
   from swarm_seek.benchmarks import rastrigin

   optimizer = ABC(ContinuousSpace([(-5.12, 5.12)] * 5), max_evals=5_000, seed=0)
   deadline = time.monotonic() + 60  # seconds
   while not optimizer.converged and time.monotonic() < deadline:
       optimizer.tell(rastrigin(optimizer.ask()))
       if optimizer.best.fitness < 1e-3:
           break
   print(optimizer.n_evals, optimizer.best.fitness)

To stop when a run no longer improves, set ``stall_evals``.

Save and resume
---------------

An optimizer can be pickled at any time, even while a batch is being evaluated. That makes a
checkpoint:

.. code-block:: python

   import pickle

   from swarm_seek import ABC, ContinuousSpace
   from swarm_seek.benchmarks import rastrigin

   optimizer = ABC(ContinuousSpace([(-5.12, 5.12)] * 5), max_evals=5_000, seed=0)
   for _ in range(50):
       optimizer.tell(rastrigin(optimizer.ask()))
   saved = pickle.dumps(optimizer)  # write this to a file

   restored = pickle.loads(saved)
   best = restored.minimize(rastrigin)
   print(best.fitness)  # about 7e-6, as above

The resumed run ends with the same result as an uninterrupted one. Load a file only if you
trust its source, and with the same version of Swarm Seek.

.. _several-seeds:

Compare several seeds
---------------------

One run says little about a randomized method. Repeat it to see whether a result is good,
and before you compare settings:

.. code-block:: python

   import numpy as np

   from swarm_seek import ABC, ContinuousSpace
   from swarm_seek.benchmarks import rastrigin

   space = ContinuousSpace([(-5.12, 5.12)] * 10)
   for variant in ("original", "gabc"):
       bests = [
           ABC(space, variant=variant, max_evals=10_000, seed=seed).minimize(rastrigin).fitness
           for seed in range(10)
       ]
       print(variant, np.median(bests), max(bests))

If the runs end at very different values, some of them got stuck, or the budget is too
small. Try more evaluations, more food sources, or another variant.

Search over orders of magnitude
-------------------------------

Bees move in absolute steps. If a parameter spans several orders of magnitude, such as a
learning rate, search its logarithm:

.. code-block:: python

   from swarm_seek import ABC, ContinuousSpace

   def loss(rate):  # best at a rate of 0.003
       return abs(rate / 0.003 - 1.0)

   space = ContinuousSpace([(-6.0, 0.0)])  # from 1e-6 to 1
   best = ABC(space, max_evals=1_000, seed=0).minimize(
       lambda candidates: [loss(10.0**exponent) for (exponent,) in candidates]
   )
   print(10.0 ** best.x[0])  # about 0.003

The :doc:`adapters <integrations>` do this for log-scaled parameters.
