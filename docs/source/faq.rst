FAQ
===

Why does my objective receive a 2-D array?
------------------------------------------

Candidates are evaluated in batches of shape ``(n, n_dim)``, which lets you vectorize or
parallelize. For a function of a single point, loop over the rows as shown in the
:doc:`quickstart`.

How many evaluations do I need?
-------------------------------

At least several cycles of ``2 * pop_size``. A few thousand evaluations are typical for ten
dimensions. With such a budget, reduce ``pop_size`` to between 5 and 8, and with up to about
1,000 evaluations to about 5.

How is Swarm Seek different from ECabc?
---------------------------------------

`ECabc <https://github.com/ECRL/ECabc>`_ uses Artificial Bee Colony to tune the parameters
of a user-supplied function. Swarm Seek is a general optimization library with several ABC
variants, an ask/tell interface, and tuning adapters on top. Both export a class named
``ABC``:

* ``from swarm_seek import ABC``
* ``from ecabc import ABC``

Why not use MEALPY or NiaPy?
----------------------------

Those frameworks offer many algorithms, including the original ABC. Swarm Seek covers only
ABC, but with several published variants and documented validation.
