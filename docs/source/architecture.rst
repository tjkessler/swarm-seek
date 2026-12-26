:description: How Swarm Seek is built: the colony, its phases, variants, search spaces, and backends.

Architecture
============

Three parts can be exchanged:

* the **space** defines how candidates are sampled and kept feasible;
* the **variant** proposes candidates for one kind of space, continuous or permutation;
* the **backend** does the array arithmetic of the continuous variants.

The colony engine connects them. It owns evaluation accounting, greedy selection, trial
counters, and the best solution, so none of these can differ between variants.

Layers
------

Each layer imports only from itself and the layers below it. The core of the library is
below the line, and nothing in it depends on the packages above.

.. code-block:: text

   integrations   ABCSearchCV, ABCSampler
   benchmarks     test functions, published results
   ------------------------------------------------
   abc            ABC, the public façade
   colony         Colony, the ask/tell engine
   variants       search equations and phases
   backends       NumPy, Numba, JAX kernels
   space, types, errors

Variants receive their backend from the colony and never import one.

Public API
----------

* ``swarm_seek`` exports ``ABC``, ``ContinuousSpace``, ``PermutationSpace``, ``Solution``,
  and ``__version__``. Most code needs nothing else.
* ``swarm_seek.integrations``, ``swarm_seek.benchmarks``, ``swarm_seek.errors``,
  ``swarm_seek.colony``, ``swarm_seek.variants``, ``swarm_seek.backends``,
  ``swarm_seek.space``, and ``swarm_seek.types`` (type aliases) are public.
* Names that start with an underscore, or that the :doc:`api` does not list, are private.

Until version 1.0, minor releases may change the public API. The
`changelog <https://github.com/tjkessler/swarm-seek/blob/main/CHANGELOG.md>`_ lists every
such change.
