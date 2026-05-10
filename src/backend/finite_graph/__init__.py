"""Finite Graph v4 — directional GNN for transient flow prediction.

Self-contained subpackage adopted from the standalone v2 development tree:

* :mod:`core` — data loading (warped-ifw .npz chunks), feature engineering,
  no-slip BC, training/evaluation/prediction loops, ``Stats`` dataclass.
* :mod:`postprocess` — slice video rendering and model loading.
* :mod:`graph_ops` — kNN pool + directional neighbour-set construction.
* :mod:`models.finite_graph_v4` — :class:`FiniteGraphModelV4` and the inference
  / submission wrappers.

Pipeline-facing wrappers (digester, regressor, validator, postprocessing nodes)
live in their usual SurroMod locations and import from here.
"""
