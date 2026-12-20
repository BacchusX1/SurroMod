"""Graph-construction helpers for the Finite Graph v4 model.

Lifted unchanged from the original ``v2/models/finite_graph_v2.py`` so that
``finite_graph_v4`` no longer depends on the v2 module.

Two operations live here:

* ``build_knn_pool_np`` — build a per-node kNN candidate pool with cKDTree.
* ``build_directional_graphs_np`` — partition each node's pool into isotropic /
  upstream / downstream neighbour sets using the local velocity direction.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def build_knn_pool_np(
    pos: np.ndarray, k_pool: int = 256,
) -> np.ndarray:
    tree = cKDTree(pos)
    _, nbrs = tree.query(pos, k=k_pool + 1)
    return nbrs[:, 1:].astype(np.int64)


def build_directional_graphs_np(
    pos: np.ndarray,          # (N, 3) float32
    v_t4: np.ndarray,         # (N, 3) float32
    airfoil_mask: np.ndarray, # (N,) bool
    nbrs_pool: np.ndarray,    # (N, K_pool) int64
    k: int = 64,
    chunk_size: int = 10000,
    centres: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build isotropic / upstream / downstream neighbour arrays.

    By default every point is a centre and ``nbrs_pool`` has one row per
    point. With ``centres`` (global point indices) only those points are
    processed and ``nbrs_pool`` holds one row per centre; neighbour indices
    and the returned ``node_ids`` are global either way.
    """
    if centres is None:
        centres = np.arange(pos.shape[0], dtype=np.int64)
    c_pos = pos[centres]
    v_t4 = v_t4[centres]
    airfoil_mask = airfoil_mask[centres]
    N = centres.shape[0]
    K_pool = nbrs_pool.shape[1]
    speed = np.linalg.norm(v_t4, axis=1)

    candidate = (~airfoil_mask) & (K_pool >= k)
    iso_all = nbrs_pool[:, :k].copy()

    eps_speed = 1e-6
    stagnation = speed < eps_speed
    v_hat = np.zeros_like(v_t4)
    moving = ~stagnation
    v_hat[moving] = v_t4[moving] / speed[moving, None]

    up_all = np.empty((N, k), dtype=np.int64)
    down_all = np.empty((N, k), dtype=np.int64)
    up_valid = np.zeros(N, dtype=bool)
    down_valid = np.zeros(N, dtype=bool)
    SENTINEL = np.float32(1e30)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        sl = slice(start, end)
        n = end - start

        nb = nbrs_pool[sl]
        dp = pos[nb] - c_pos[sl, None, :]
        dist = np.linalg.norm(dp, axis=2)
        proj = np.einsum("nki,ni->nk", dp, v_hat[sl])

        rows = np.arange(n)[:, None]

        up_dist = np.where(proj < 0.0, dist, SENTINEL)
        up_order = np.argpartition(up_dist, k, axis=1)[:, :k]
        up_refsort = np.take_along_axis(up_dist, up_order, axis=1).argsort(axis=1)
        up_final = np.take_along_axis(up_order, up_refsort, axis=1)
        up_all[sl] = nb[rows, up_final]
        up_valid[sl] = np.take_along_axis(up_dist, up_final, axis=1)[:, -1] < SENTINEL

        down_dist = np.where(proj > 0.0, dist, SENTINEL)
        down_order = np.argpartition(down_dist, k, axis=1)[:, :k]
        down_refsort = np.take_along_axis(down_dist, down_order, axis=1).argsort(axis=1)
        down_final = np.take_along_axis(down_order, down_refsort, axis=1)
        down_all[sl] = nb[rows, down_final]
        down_valid[sl] = np.take_along_axis(down_dist, down_final, axis=1)[:, -1] < SENTINEL

    up_all[stagnation] = iso_all[stagnation]
    down_all[stagnation] = iso_all[stagnation]
    up_valid[stagnation] = True
    down_valid[stagnation] = True

    valid = candidate & up_valid & down_valid
    node_ids = centres[valid].astype(np.int64)
    return {
        "iso": iso_all[valid],
        "up": up_all[valid],
        "down": down_all[valid],
        "valid": valid,
        "node_ids": node_ids,
    }
