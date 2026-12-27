:description: API reference of Swarm Seek: optimizers, search spaces, variants, benchmarks, and the scikit-learn and Optuna adapters.

API reference
=============

Optimizer
---------

The :doc:`quickstart` has examples. :doc:`variants` helps you to choose ``variant`` and its
parameters, and the :ref:`settings <settings>` say what else matters.

.. autoclass:: swarm_seek.ABC
   :members:

.. autoclass:: swarm_seek.Solution
   :members:

Search spaces
-------------

.. autoclass:: swarm_seek.ContinuousSpace
   :members:

.. autoclass:: swarm_seek.PermutationSpace
   :members:

.. autoclass:: swarm_seek.space.Space
   :members:

Integrations
------------

See :doc:`integrations` for examples and advice.

.. autoclass:: swarm_seek.integrations.ABCSearchCV
   :no-members:

   .. automethod:: fit
   .. automethod:: predict

.. autoclass:: swarm_seek.integrations.ABCSampler
   :members:

Engine
------

.. autoclass:: swarm_seek.colony.Colony
   :members:

Variants
--------

.. py:data:: VARIANT_NAMES
   :module: swarm_seek.variants
   :type: tuple[str, ...]

   Names of the variants that Swarm Seek ships. The :doc:`variants` page has their
   equations and parameters.

.. autoclass:: swarm_seek.variants.OriginalABC
   :no-members:

.. autoclass:: swarm_seek.variants.GbestABC
   :no-members:

.. autoclass:: swarm_seek.variants.QuickABC
   :no-members:

.. autoclass:: swarm_seek.variants.ModifiedABC
   :no-members:

.. autoclass:: swarm_seek.variants.CombinatorialABC
   :no-members:

.. autoclass:: swarm_seek.variants.BaseStrategy
   :no-show-inheritance:
   :members: propose, validate_params, select_sources, employed_step, onlooker_step,
             scout_step

.. autoclass:: swarm_seek.variants.Parameter

.. autoclass:: swarm_seek.variants.VariantStrategy
   :members: name, citation, space_kind, validate_params, employed_step, onlooker_step,
             scout_step

.. autofunction:: swarm_seek.variants.get_variant

.. autofunction:: swarm_seek.variants.list_variants

.. autofunction:: swarm_seek.variants.register_variant

Backends
--------

.. autofunction:: swarm_seek.backends.get_backend

.. autoclass:: swarm_seek.backends.NumpyBackend
   :no-members:

.. autoclass:: swarm_seek.backends.NumbaBackend
   :no-members:

.. autoclass:: swarm_seek.backends.JaxBackend
   :no-members:

.. autoclass:: swarm_seek.backends.BackendProtocol
   :members: name, generate_candidates

Benchmarks
----------

The test functions follow Karaboga, D., & Akay, B. (2009). A comparative study of artificial
bee colony algorithm. *Applied Mathematics and Computation*, 214(1), 108–132.
https://doi.org/10.1016/j.amc.2009.03.090

.. autofunction:: swarm_seek.benchmarks.sphere

.. autofunction:: swarm_seek.benchmarks.rosenbrock

.. autofunction:: swarm_seek.benchmarks.rastrigin

.. autofunction:: swarm_seek.benchmarks.griewank

.. autofunction:: swarm_seek.benchmarks.ackley

.. autofunction:: swarm_seek.benchmarks.random_cities

.. autofunction:: swarm_seek.benchmarks.tour_length

.. autoclass:: swarm_seek.benchmarks.LiteratureOracle
   :members: run, agrees, is_floor

.. py:data:: ORACLES
   :module: swarm_seek.benchmarks
   :type: Mapping[str, LiteratureOracle]

   All literature oracles by id. See :doc:`validation`.

.. py:data:: AGREEMENT_FACTOR
   :module: swarm_seek.benchmarks
   :type: float
   :value: 3.0

   Largest accepted ratio between a mean and its published value, in either direction.

Types
-----

.. py:data:: FloatArray
   :module: swarm_seek.types

   ``numpy.typing.NDArray[numpy.float64]``

.. py:data:: IntArray
   :module: swarm_seek.types

   ``numpy.typing.NDArray[numpy.int64]``

.. py:data:: VariantName
   :module: swarm_seek.types

   ``Literal["original", "gabc", "qabc", "mabc", "cabc"]``

.. py:data:: BackendName
   :module: swarm_seek.types

   ``Literal["numpy", "numba", "jax", "auto"]``

.. py:data:: Sense
   :module: swarm_seek.types

   ``Literal["minimize", "maximize"]``

.. py:data:: SpaceKind
   :module: swarm_seek.types

   ``Literal["continuous", "permutation"]``

Errors
------

.. automodule:: swarm_seek.errors
   :members:
   :imported-members:
