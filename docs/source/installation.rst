Installation
============

Requires Python 3.10 or newer. The tests run on Linux and macOS; Windows should work as
well, but is not tested.

.. code-block:: bash

   pip install swarm-seek

.. only:: development

   .. note::

      This documentation describes a development version whose API differs from the latest
      release. To install it, run
      ``pip install git+https://github.com/tjkessler/swarm-seek``, or with an extra
      ``pip install "swarm-seek[sklearn] @ git+https://github.com/tjkessler/swarm-seek"``.

Optional extras:

.. code-block:: bash

   pip install "swarm-seek[sklearn]"  # ABCSearchCV
   pip install "swarm-seek[optuna]"   # ABCSampler
   pip install "swarm-seek[numba]"    # Numba backend
   pip install "swarm-seek[jax]"      # JAX backend

To work on Swarm Seek itself, see
`CONTRIBUTING.md <https://github.com/tjkessler/swarm-seek/blob/main/CONTRIBUTING.md>`_.

Backends
--------

The backend computes the neighbor moves shared by the continuous variants. This
computation is called the kernel. Choose a backend with ``backend=``:

* ``"numpy"`` (default) is the right choice for almost everyone.
* ``"numba"`` compiles the kernel. It adds about a second to the first run in a
  process.
* ``"jax"`` compiles the kernel as well, at a similar cost, but copies arrays to and from
  the device on every call. It exists mainly for experiments. Its arithmetic can differ
  from the others in the last digits, so a long run with the same seed can end with a
  different result.
* ``"auto"`` uses Numba when it is installed and working, otherwise NumPy.

The kernel is a small part of a :ref:`cycle <phases>`, so the choice rarely matters.
Milliseconds per cycle on one Apple silicon core, for Original ABC and excluding start-up:

.. list-table::
   :header-rows: 1

   * - ``pop_size``
     - Dimensions
     - NumPy
     - Numba
     - JAX
   * - 20
     - 10
     - 0.10
     - 0.08
     - 0.12
   * - 200
     - 50
     - 0.29
     - 0.26
     - 0.39
   * - 1000
     - 200
     - 4.0
     - 3.1
     - 3.5

To measure on your own machine, run ``python scripts/compare_backends.py`` in a clone of
the repository. ``"cabc"`` does not use a backend.
