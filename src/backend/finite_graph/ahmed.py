"""AhmedML adapter: maps the steady surface / volume data onto the Finite-Graph chunk contract.

All benchmark models, ``core.train``, ``core.evaluate``, the validator and the run summaries
operate on ``(N, 26)`` features and ``(5, N, 3)`` targets. Rather than forking that stack, the
steady AhmedML cases are *encoded* into the same tensors (one "chunk" = one CFD case):

=========  ===================================================================================
channel    surface case                              volume case
=========  ===================================================================================
0-2        surface normal                            0
3-11       the 9 geometry parameters (broadcast)     same
12-14      0 (no baseline velocity)                  0
15         0                                         distance to the body surface [m]
16         cell area (x1e6)                          0
17-19      position [m]                              position [m]
20         0 (``airfoil`` flag -> no-slip skipped)   0
21-25      0                                         0
=========  ===================================================================================

Targets ``(5, N, 3)`` (absolute fields, ``v_t4 = 0`` so "residual" == field):

* head 0  = wall shear stress / ``WSS_SCALE``   (surface)  |  velocity / ``U_SCALE`` (volume)
* head 1  = ``[p / P_SCALE, 0, 0]``
* head 2-4 = 0 (unused; they dilute absolute MSE/MAE but not ``rel_l2``)

``decode_fields`` turns a model output back into physical ``(p, wss|u)`` arrays.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

GEO_COLUMNS = [
    "body-length", "body-height", "body-width", "front-arc-diameter",
    "slant-angle-length", "slant-angle-height", "slant-surface-length", "slant-angle-degrees",
]  # + 1 more read from the csv header order (9 params in total, see ``load_scalars``)
P_SCALE = 0.2          # kinematic pressure (U_inf = 1 normalisation in the dataset)
WSS_SCALE = 1.0e-3
U_SCALE = 1.0
# Cd = -F_x / K, Cl = -F_z / K for the *half* body (y >= 0): K fitted on runs 1-3 (spread < 1 %).
FORCE_REF = 0.0558

_NAME_RE = re.compile(r"^run_(\d+)_(surface|volume)\.npz$")


def is_ahmed(path: Path) -> bool:
    return bool(_NAME_RE.match(Path(path).name))


def domain_of(path: Path) -> str:
    return _NAME_RE.match(Path(path).name).group(2)  # type: ignore[union-attr]


def load_scalars(data_dir: Path) -> dict[int, dict]:
    """run -> {'geo': (9,) float32, 'cd': float, 'cl': float, 'names': [..]}"""
    rows = list(csv.DictReader(open(Path(data_dir) / "scalars.csv")))
    names = [k for k in rows[0].keys() if k not in ("run", "cd", "cl")]
    return {
        int(r["run"]): {
            "geo": np.array([float(r[k]) for k in names], np.float32),
            "cd": float(r["cd"]), "cl": float(r["cl"]), "names": names,
        }
        for r in rows
    }


def _slant_bin(deg: float) -> str:
    # The Ahmed-body wake switches regime around a 30 degree slant; stratify on it.
    return "slant<20" if deg < 20 else ("slant20-35" if deg < 35 else "slant>35")


def list_ahmed_chunks(data_dir: Path | str, domain: str = "surface"):
    """One ``ChunkRef`` per available ``run_<i>_<domain>.npz`` (``geometry`` = slant-angle bin)."""
    from src.backend.finite_graph.core import ChunkRef
    data_dir = Path(data_dir)
    sc = load_scalars(data_dir)
    out = []
    for p in sorted(data_dir.glob(f"run_*_{domain}.npz"), key=lambda q: int(_NAME_RE.match(q.name).group(1))):  # type: ignore[union-attr]
        m = _NAME_RE.match(p.name)
        if not m:
            continue
        run = int(m.group(1))
        if run not in sc:
            continue
        deg = float(sc[run]["geo"][sc[run]["names"].index("slant-angle-degrees")])
        out.append(ChunkRef(path=p, geometry=_slant_bin(deg), sim=f"run_{run}", chunk=0))
    return out


def run_of(path: Path) -> int:
    return int(_NAME_RE.match(Path(path).name).group(1))  # type: ignore[union-attr]


def build_arrays(path: Path, knn_k: int = 16) -> dict[str, np.ndarray]:
    """The cached-array dict ``core._chunk_arrays`` expects, for one AhmedML case."""
    path = Path(path)
    domain = domain_of(path)
    run = run_of(path)
    d = np.load(path)
    geo = load_scalars(path.parent)[run]["geo"]
    pos = d["pos"].astype(np.float32)
    n = len(pos)
    feats = np.zeros((n, 26), np.float32)
    feats[:, 3:3 + len(geo)] = geo[None, :]
    feats[:, 17:20] = pos
    targets = np.zeros((5, n, 3), np.float32)
    if domain == "surface":
        feats[:, 0:3] = d["normal"]
        feats[:, 16] = d["area"] * 1e6
        targets[0] = d["wss"] / WSS_SCALE
        targets[1, :, 0] = d["p"] / P_SCALE
    else:
        feats[:, 15] = d["wall_dist"]
        targets[0] = d["u"] / U_SCALE
        targets[1, :, 0] = d["p"] / P_SCALE
    nbrs = cKDTree(pos).query(pos, k=knn_k + 1, workers=4)[1][:, 1:].astype(np.int32)
    return {
        "pos": pos, "features": np.ascontiguousarray(feats), "targets": np.ascontiguousarray(targets),
        "v_t4": np.zeros((n, 3), np.float32), "airfoil_mask": np.zeros(n, bool),
        "nbrs": nbrs, "pressure_out": np.zeros((5, n), np.float32),
    }


def decode_fields(pred: np.ndarray, domain: str = "surface") -> dict[str, np.ndarray]:
    """``(5, N, 3)`` model output / target -> physical ``{'p': (N,), 'vec': (N, 3)}``."""
    vec = pred[0] * (WSS_SCALE if domain == "surface" else U_SCALE)
    return {"p": pred[1, :, 0] * P_SCALE, "vec": vec}


def integrate_forces(pos_area_normal: dict[str, np.ndarray], p: np.ndarray, wss: np.ndarray) -> tuple[float, float]:
    """Cd, Cl from surface fields (half body, outward normal as stored in the dataset)."""
    a = pos_area_normal["area"][:, None]
    n = pos_area_normal["normal"]
    f = (-(p[:, None] * n) * a + wss * a).sum(0)
    return float(-f[0] / FORCE_REF), float(-f[2] / FORCE_REF)
