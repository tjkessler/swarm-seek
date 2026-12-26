Swarm Seek
==========

**Swarm Seek** is a Python library for Artificial Bee Colony (ABC) optimization. It
minimizes or maximizes black-box functions over box-bounded continuous spaces and
permutations, with

* five variants: Original ABC, gbest-guided ABC (GABC), quick ABC (qABC), modified ABC
  (MABC), and a combinatorial ABC;
* an ask/tell interface that leaves evaluation to you;
* search adapters for scikit-learn and Optuna;
* results :doc:`checked against the literature <validation>`.

Start with the :doc:`quickstart`.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   installation
   quickstart
   variants
   integrations
   validation
   limitations
   faq

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   architecture
   genindex
