"""Finite Graph core: chunk discovery, feature building, BCs, training and evaluation.

The model module only defines the architecture; feature engineering, residual
bookkeeping, no-slip enforcement, normalisation stats and the training loop
live here. Simulation-level splitting is done by the Dataset Split node.

Feature engineering contract (see build_features):
    Per point, we assemble:
      - 4 delta vectors  v[1..4] - v[0]            (12 ch)  — high-freq cues
      - v at t4 (baseline for residual prediction) ( 3 ch)
      - wall distance                              ( 1 ch)
      - signed wall distance (>0 if wall downstream of flow)  (1 ch)
      - position xyz normalised                    ( 3 ch)
      - airfoil indicator (1 if on surface)        ( 1 ch)
      - vorticity at t4   (curl v_t4, from kNN LSQ)( 3 ch)  — wake/rotational
      - Q-criterion at t4  (0.5·(‖Ω‖²-‖S‖²))       ( 1 ch)  — vortex cores
      - strain-rate magnitude |S| at t4            ( 1 ch)  — turbulent shear
    Total: 26 input channels. See channel-index constants below.

Target contract (build_targets):
    5 residual fields r_k = v[5+k] - v[4], k=0..4   → (5, N, 3)

Aggregation (aggregate_predictions):
    v_out[k] = v_t4 + r_k, then velocity at airfoil indices is zeroed
    to enforce the no-slip BC exactly.
"""
from __future__ import annotations

import os
import re
import time
import math
import hashlib
import logging
import random
import zipfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from src.backend.finite_graph import ahmed

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

# Project root: src/backend/finite_graph/core.py → repo root is 4 levels up.
SURROMOD_ROOT = Path(__file__).resolve().parents[3]

# Default data root. Each ThreeDFieldDigester node passes its own ``data_dir``
# hyperparam down to ``list_chunks`` so this constant is only used when callers
# do not provide an explicit path.
DATA_DIR = SURROMOD_ROOT / "data" / "warped-ifw"

# Caches and checkpoints live under proj_dir/ at the repo root so they survive
# pipeline runs and test invocations alike.
CACHE_DIR = SURROMOD_ROOT / "proj_dir" / "finite_graph_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = SURROMOD_ROOT / "proj_dir" / "finite_graph_checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_VERSION = 4        # bump when build_features schema changes
N_INPUT_CH = 26            # see module docstring
N_OUTPUT_HEADS = 5         # 5 residual time steps
N_OUTPUT_CH_PER_HEAD = 3   # velocity x/y/z

# Named channel offsets within the (N, N_INPUT_CH) feature matrix produced by
# build_features. These are the handful of channels whose raw values downstream
# code needs to recover (gating, graph construction). Update if the feature
# layout changes in build_features.
V_T4_CH_START  = 12        # v_t4: 3 ch, indices 12..14
WALL_DIST_CH   = 15
AIRFOIL_IND_CH = 20
VORT_CH_START  = 21        # vorticity: 3 ch, indices 21..23
Q_CRIT_CH      = 24
STRAIN_MAG_CH  = 25

KNN_K = 16                 # precomputed k for the local-gradient estimator
                           # used by vorticity, divergence and momentum losses.

# Air properties (standard conditions, for Navier-Stokes momentum loss)
RHO_AIR = 1.225            # kg/m³  — density
MU_AIR = 1.81e-5           # Pa·s   — dynamic viscosity
NU_AIR = MU_AIR / RHO_AIR  # m²/s   — kinematic viscosity  ≈ 1.478e-5
DT = 0.001                 # s      — timestep between consecutive snapshots


# ---------------------------------------------------------------------------
# Data index and splits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChunkRef:
    """One .npz file -- one 10-timestep window for one simulation."""
    path: Path
    geometry: str           # e.g. "1021"
    sim: str                # e.g. "1021_1"
    chunk: int              # 0..4

    @property
    def key(self) -> str:
        return f"{self.sim}-{self.chunk}"


_FNAME_RE = re.compile(r"^(\d+)_(\d+)-(\d+)\.npz$")


def list_chunks(data_dir: Path | str = DATA_DIR) -> list[ChunkRef]:
    """Enumerate every .npz chunk and parse its identifiers."""
    chunks: list[ChunkRef] = []
    for p in sorted(Path(data_dir).glob("*.npz")):
        m = _FNAME_RE.match(p.name)
        if not m:
            continue
        geom, sim, chk = m.groups()
        chunks.append(ChunkRef(
            path=p, geometry=geom, sim=f"{geom}_{sim}", chunk=int(chk),
        ))
    return chunks


# ---------------------------------------------------------------------------
# Feature engineering (cached per simulation because geometry is static)
# ---------------------------------------------------------------------------

def _geom_cache_path(sim: str, geom_hash: str) -> Path:
    return CACHE_DIR / f"{sim}_{geom_hash}_v{FEATURE_VERSION}.npz"


def _geom_hash(pos: np.ndarray, idcs_airfoil: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=8)
    h.update(pos.tobytes())
    h.update(idcs_airfoil.tobytes())
    return h.hexdigest()


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    """Write an .npz at ``path`` atomically.

    np.savez streams into the destination file, so a crash or a concurrent
    DataLoader worker can observe a half-written zipfile and raise EOFError.
    Writing to a unique tmp path then os.replace-ing it to the final name
    is POSIX-atomic: readers only ever see the complete file, and if two
    workers race the last rename wins but both wrote the same content (the
    computation is deterministic in ``pos`` and ``idcs_airfoil``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{os.urandom(4).hex()}")
    try:
        # np.savez appends ".npz" to string/Path args without one — pass a
        # file handle so it writes to the exact tmp path we chose.
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _load_geom_cache(cache: Path) -> dict[str, np.ndarray] | None:
    """Load an .npz geometry cache, returning None and deleting the file on
    any corruption error so the caller can recompute.
    """
    try:
        with np.load(cache) as z:
            return {k: z[k].copy() for k in z.files}
    except (EOFError, zipfile.BadZipFile, OSError, ValueError):
        try:
            cache.unlink()
        except FileNotFoundError:
            pass
        return None


def compute_wall_geometry(
    pos: np.ndarray, idcs_airfoil: np.ndarray, sim: str,
) -> dict[str, np.ndarray]:
    """Wall distance + unit vector from point -> nearest wall point.

    Cached on disk per (sim, geometry_hash) because these are expensive
    (cKDTree query over 100k points) and identical across the 5 chunks of
    the same simulation. The cache is tolerant of corruption (e.g. from a
    killed writer) and written atomically to be safe across DataLoader
    workers.
    """
    ghash = _geom_hash(pos, idcs_airfoil)
    cache = _geom_cache_path(sim, ghash)
    if cache.exists():
        loaded = _load_geom_cache(cache)
        if loaded is not None:
            return loaded

    # Nearest airfoil point per point (wall distance + direction)
    surf_tree = cKDTree(pos[idcs_airfoil])
    d, nn_local = surf_tree.query(pos, k=1)       # d:(N,) nn_local into surf
    nearest = pos[idcs_airfoil][nn_local]         # (N, 3)
    vec = nearest - pos                           # point -> wall
    d = d.astype(np.float32)
    norm = np.linalg.norm(vec, axis=1, keepdims=True).clip(min=1e-8)
    vec_hat = (vec / norm).astype(np.float32)

    # kNN graph over the full point cloud (identical across chunks of a sim)
    full_tree = cKDTree(pos)
    _, nbrs = full_tree.query(pos, k=KNN_K + 1)   # includes self at col 0
    nbrs = nbrs[:, 1:].astype(np.int64)           # drop self-neighbour

    out = {"wall_dist": d, "to_wall_hat": vec_hat, "nbrs": nbrs}
    _atomic_savez(cache, **out)
    return out


# ---------------------------------------------------------------------------
# Local velocity gradient from a kNN graph (numpy and torch variants)
#
# For each point i with neighbours j we solve a small least-squares problem
#     dv_j ≈ G_i @ dx_j           for j = 1..K
# where dx_j = pos_j - pos_i and dv_j = v_j - v_i. The 3×3 solution G_i is
# the local velocity gradient tensor at point i. From it we get:
#     divergence(v)_i = trace(G_i)
#     vorticity(v)_i  = curl(v) built from the antisymmetric part of G_i
# The A matrix (dx^T dx) only depends on geometry so we reuse it when
# estimating divergence across all five predicted time steps.
# ---------------------------------------------------------------------------

def _gradient_tensor_np(
    v: np.ndarray, pos: np.ndarray, nbrs: np.ndarray, reg: float = 1e-3,
) -> np.ndarray:
    dx = pos[nbrs] - pos[:, None, :]                      # (N, K, 3)
    dv = v[nbrs] - v[:, None, :]                          # (N, K, 3)
    A = np.einsum("nki,nkj->nij", dx, dx)                 # (N, 3, 3)
    B = np.einsum("nki,nkj->nij", dx, dv)                 # (N, 3, 3)
    diag_mean = np.trace(A, axis1=1, axis2=2) / 3.0       # (N,)
    lam = (reg * np.maximum(diag_mean, 1e-8))[:, None, None]
    A_reg = A + np.eye(3, dtype=A.dtype)[None] * lam
    G = np.linalg.solve(A_reg, B)                         # (N, 3, 3)
    return G


def _vorticity_from_G(G: np.ndarray, log_scale: float = 100.0) -> np.ndarray:
    wx = G[:, 1, 2] - G[:, 2, 1]
    wy = G[:, 2, 0] - G[:, 0, 2]
    wz = G[:, 0, 1] - G[:, 1, 0]
    vort = np.stack([wx, wy, wz], axis=1).astype(np.float32)
    return (np.sign(vort) * np.log1p(np.abs(vort) / log_scale)).astype(np.float32)


def _q_and_strain_from_G(
    G: np.ndarray,
    q_log_scale: float = 1e4,
    s_log_scale: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """From the velocity-gradient tensor G, build:

        Q = 0.5 · (‖Ω‖_F² − ‖S‖_F²)        — vortex-core indicator
        |S| = sqrt(Σ_ij S_ij²)              — turbulent-shear magnitude

    with S = 0.5·(G + Gᵀ) and Ω = 0.5·(G − Gᵀ). Both are sign-preserving
    log-compressed (Q has both signs, |S| is non-negative) for numerical
    stability at airfoil edges.
    """
    Gt = G.swapaxes(-1, -2)
    S = 0.5 * (G + Gt)
    Om = 0.5 * (G - Gt)
    S_norm2 = (S ** 2).sum(axis=(1, 2))
    O_norm2 = (Om ** 2).sum(axis=(1, 2))
    Q = 0.5 * (O_norm2 - S_norm2)
    S_mag = np.sqrt(S_norm2)
    q_feat = (np.sign(Q) * np.log1p(np.abs(Q) / q_log_scale)).astype(np.float32)
    s_feat = np.log1p(S_mag / s_log_scale).astype(np.float32)
    return q_feat, s_feat


def _gradient_tensor_series(
    v_series: torch.Tensor,                               # (T, N, 3)
    pos: torch.Tensor,                                    # (N, 3)
    nbrs: torch.Tensor,                                   # (N, K)
    reg: float = 1e-3,
) -> torch.Tensor:
    """Velocity-gradient tensor G[t, n, i, j] = ∂v_j/∂x_i for each timestep
    and each point, shape (T, N, 3, 3). Differentiable w.r.t. v_series.

    The per-point 3×3 system A G = B is factorised once (A depends only on
    geometry) and solved for every timestep by shared Cholesky solve.
    """
    dx = pos[nbrs] - pos.unsqueeze(1)                     # (N, K, 3)
    A = torch.einsum("nki,nkj->nij", dx, dx)              # (N, 3, 3)
    diag_mean = A.diagonal(dim1=1, dim2=2).mean(dim=-1)   # (N,)
    lam = (reg * diag_mean.clamp(min=1e-8)).view(-1, 1, 1)
    eye = torch.eye(3, device=v_series.device, dtype=v_series.dtype).unsqueeze(0)
    L = torch.linalg.cholesky(A + eye * lam)              # (N, 3, 3)

    T, N, _ = v_series.shape
    v_flat = v_series[:, nbrs, :] - v_series.unsqueeze(2) # (T, N, K, 3)
    B = torch.einsum("nki,tnkj->tnij", dx, v_flat)        # (T, N, 3, 3)
    L_exp = L.unsqueeze(0).expand(T, -1, -1, -1).reshape(T * N, 3, 3)
    return torch.cholesky_solve(
        B.reshape(T * N, 3, 3), L_exp,
    ).reshape(T, N, 3, 3)


def divergence_series(
    v_series: torch.Tensor,                               # (T, N, 3)
    pos: torch.Tensor,                                    # (N, 3)
    nbrs: torch.Tensor,                                   # (N, K)
    reg: float = 1e-3,
) -> torch.Tensor:
    """Tensor variant used inside the loss for the soft ∇·v = 0 penalty.

    Returns (T, N) divergence estimates. Differentiable w.r.t. v_series.
    """
    G = _gradient_tensor_series(v_series, pos, nbrs, reg=reg)
    return G.diagonal(dim1=-2, dim2=-1).sum(dim=-1)       # (T, N)


def vorticity_series(
    v_series: torch.Tensor,                               # (T, N, 3)
    pos: torch.Tensor,                                    # (N, 3)
    nbrs: torch.Tensor,                                   # (N, K)
    reg: float = 1e-3,
) -> torch.Tensor:
    """ω = curl(v) per timestep, shape (T, N, 3). Differentiable.

    Derived from the antisymmetric part of the velocity-gradient tensor:
        ω_x = ∂v_z/∂y − ∂v_y/∂z    (G[...,1,2] − G[...,2,1])
        ω_y = ∂v_x/∂z − ∂v_z/∂x    (G[...,2,0] − G[...,0,2])
        ω_z = ∂v_y/∂x − ∂v_x/∂y    (G[...,0,1] − G[...,1,0])
    """
    G = _gradient_tensor_series(v_series, pos, nbrs, reg=reg)
    wx = G[..., 1, 2] - G[..., 2, 1]
    wy = G[..., 2, 0] - G[..., 0, 2]
    wz = G[..., 0, 1] - G[..., 1, 0]
    return torch.stack([wx, wy, wz], dim=-1)              # (T, N, 3)


def _normalise_positions(pos: np.ndarray) -> np.ndarray:
    """Centre to origin, scale by global max extent -> roughly [-1, 1]."""
    centre = pos.mean(axis=0, keepdims=True)
    p = pos - centre
    scale = float(np.abs(p).max()) or 1.0
    return (p / scale).astype(np.float32)


def build_features(
    data: dict[str, np.ndarray], sim: str,
) -> np.ndarray:
    """Assemble the (N, 21) feature matrix for a single chunk.

    data is the dict you get from np.load of a .npz (or a similar mapping).
    """
    pos = data["pos"]                              # (N, 3)
    vin = data["velocity_in"]                      # (5, N, 3)
    idcs_airfoil = data["idcs_airfoil"]

    geom = compute_wall_geometry(pos, idcs_airfoil, sim)
    wall_dist = geom["wall_dist"]                  # (N,)
    to_wall_hat = geom["to_wall_hat"]              # (N, 3)
    nbrs = geom["nbrs"]                            # (N, K)

    # Deltas vs. t0
    v0 = vin[0]
    deltas = vin[1:] - v0                          # (4, N, 3)
    delta_feat = deltas.transpose(1, 0, 2).reshape(pos.shape[0], -1)  # (N,12)

    v_t4 = vin[4]                                  # (N, 3) baseline

    # Signed wall distance: sign = sign(v_t4 . to_wall_hat)
    #   positive -> flow heads *into* the wall (wall downstream of point)
    #   negative -> flow heads *away* from wall (wall upstream of point)
    sgn = np.einsum("ni,ni->n", v_t4, to_wall_hat)
    sgn = np.sign(sgn).astype(np.float32)
    signed_wall_dist = (sgn * wall_dist).astype(np.float32)

    # Airfoil indicator
    airfoil_ind = np.zeros(pos.shape[0], dtype=np.float32)
    airfoil_ind[idcs_airfoil] = 1.0

    # Normalised position
    pos_n = _normalise_positions(pos)

    # Velocity-gradient tensor at t4 via kNN least-squares; derived quantities
    # (vorticity, Q-criterion, strain magnitude) share this one solve.
    G = _gradient_tensor_np(
        v_t4.astype(np.float32), pos.astype(np.float32), nbrs,
    )
    vort = _vorticity_from_G(G)
    q_crit, strain_mag = _q_and_strain_from_G(G)

    feats = np.concatenate([
        delta_feat,                        # 12
        v_t4,                              #  3
        wall_dist[:, None],                #  1
        signed_wall_dist[:, None],         #  1
        pos_n,                             #  3
        airfoil_ind[:, None],              #  1
        vort,                              #  3
        q_crit[:, None],                   #  1   — vortex core indicator
        strain_mag[:, None],               #  1   — turbulent shear magnitude
    ], axis=1).astype(np.float32)          # (N, 26)

    assert feats.shape[1] == N_INPUT_CH, feats.shape
    return feats


def build_targets(data: dict[str, np.ndarray]) -> np.ndarray:
    """5 residual fields: v[5+k] - v[4], k=0..4.  Shape (5, N, 3)."""
    vin = data["velocity_in"]
    vout = data["velocity_out"]
    v_t4 = vin[4]                                  # (N, 3)
    return (vout - v_t4[None]).astype(np.float32)  # (5, N, 3)


# ---------------------------------------------------------------------------
# Normalisation statistics (fit once on the train split, reused everywhere)
# ---------------------------------------------------------------------------

@dataclass
class Stats:
    """Per-channel mean/std for inputs and targets.

    We fit robust stats on a handful of training chunks -- good enough to
    scale the network's inputs into roughly unit variance and the residual
    outputs back out at inference time.
    """
    feat_mean: torch.Tensor
    feat_std: torch.Tensor
    resid_mean: torch.Tensor
    resid_std: torch.Tensor

    def to(self, device) -> "Stats":
        return Stats(
            self.feat_mean.to(device), self.feat_std.to(device),
            self.resid_mean.to(device), self.resid_std.to(device),
        )

    def save(self, path: Path) -> None:
        torch.save({
            "feat_mean": self.feat_mean, "feat_std": self.feat_std,
            "resid_mean": self.resid_mean, "resid_std": self.resid_std,
        }, path)

    @classmethod
    def load(cls, path: Path) -> "Stats":
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls(**d)


def fit_stats(chunks: list[ChunkRef], max_files: int = 20) -> Stats:
    """Compute per-channel mean/std from a sample of training chunks."""
    rng = random.Random(0)
    sample = rng.sample(chunks, min(len(chunks), max_files))
    feats, resids = [], []
    for c in sample:
        if ahmed.is_ahmed(c.path):
            a = _chunk_arrays(c)
            feats.append(a["features"])
            resids.append(a["targets"].reshape(-1, 3))
            continue
        d = dict(np.load(c.path))
        feats.append(build_features(d, c.sim))
        resids.append(build_targets(d).reshape(-1, 3))
    X = np.concatenate(feats, axis=0)
    Y = np.concatenate(resids, axis=0)
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0).clip(min=1e-4)
    # Keep the airfoil indicator channel unscaled (it's a 0/1 flag).
    feat_mean[AIRFOIL_IND_CH] = 0.0
    feat_std[AIRFOIL_IND_CH] = 1.0
    resid_mean = Y.mean(axis=0)
    resid_std = Y.std(axis=0).clip(min=1e-4)
    return Stats(
        torch.from_numpy(feat_mean).float(),
        torch.from_numpy(feat_std).float(),
        torch.from_numpy(resid_mean).float(),
        torch.from_numpy(resid_std).float(),
    )


# ---------------------------------------------------------------------------
# Chunk tensor container + data loading
# ---------------------------------------------------------------------------

@dataclass
class ChunkTensors:
    """One chunk's tensors ready for the model. Everything is already on the
    chosen device.
    """
    sim: str
    chunk: int
    pos: torch.Tensor                # (N, 3)
    features: torch.Tensor           # (N, 21)  raw (unnormalised)
    targets: torch.Tensor            # (5, N, 3)  residuals
    v_t4: torch.Tensor               # (N, 3)   baseline for aggregation
    airfoil_mask: torch.Tensor       # (N,) bool
    nbrs: torch.Tensor               # (N, KNN_K) int64 -- cached kNN
    pressure_out: torch.Tensor       # (5, N)  GT pressure at output timesteps


CHUNK_CACHE_DIR = SURROMOD_ROOT / "proj_dir" / "chunk_cache"
# Bump when build_features / build_targets / compute_wall_geometry change.
CHUNK_CACHE_VERSION = 1


def _chunk_arrays(c: ChunkRef) -> dict[str, np.ndarray]:
    """Preprocessed numpy arrays of one chunk (disk-cached: the feature build
    and kNN take ~0.25 s per chunk, far more than a GPU step)."""
    f = CHUNK_CACHE_DIR / f"{c.path.stem}.v{CHUNK_CACHE_VERSION}.npz"
    try:
        if f.is_file() and f.stat().st_mtime >= c.path.stat().st_mtime:
            with np.load(f) as z:
                return {k: z[k] for k in z.files}
    except Exception:  # corrupt / half-written file → rebuild
        pass
    if ahmed.is_ahmed(c.path):
        arrs = ahmed.build_arrays(c.path, KNN_K)
    else:
        d = dict(np.load(c.path))
        geom = compute_wall_geometry(d["pos"], d["idcs_airfoil"], c.sim)
        mask = np.zeros(d["pos"].shape[0], dtype=bool)
        mask[d["idcs_airfoil"]] = True
        arrs = {
            "pos": d["pos"].astype(np.float32),
            "features": np.ascontiguousarray(build_features(d, c.sim)),
            "targets": np.ascontiguousarray(build_targets(d)),
            "v_t4": d["velocity_in"][4].astype(np.float32),
            "airfoil_mask": mask,
            "nbrs": geom["nbrs"].astype(np.int32),
            "pressure_out": d["pressure"][5:].astype(np.float32),
        }
    try:
        CHUNK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrs)
        os.replace(tmp, f)
    except OSError:
        pass
    return arrs


def _to_tensors(c: ChunkRef, a: dict[str, np.ndarray], device) -> "ChunkTensors":
    to = lambda x, dt=None: torch.from_numpy(np.ascontiguousarray(x)).to(device) if dt is None \
        else torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dt)
    return ChunkTensors(
        sim=c.sim, chunk=c.chunk,
        pos=to(a["pos"]), features=to(a["features"]), targets=to(a["targets"]),
        v_t4=to(a["v_t4"]), airfoil_mask=to(a["airfoil_mask"]),
        nbrs=to(a["nbrs"], torch.int64), pressure_out=to(a["pressure_out"]),
    )


def load_chunk(c: ChunkRef, device: torch.device | str = "cpu") -> ChunkTensors:
    return _to_tensors(c, _chunk_arrays(c), device)


def iter_chunks(chunks, device, workers: int = 4, ahead: int = 6):
    """Yield ``(chunk_ref, ChunkTensors)`` in order while worker threads load
    the next chunks from the cache / disk in the background."""
    from concurrent.futures import ThreadPoolExecutor
    chunks = list(chunks)
    if not chunks:
        return
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        pending = [ex.submit(_chunk_arrays, c) for c in chunks[:ahead]]
        nxt = len(pending)
        for i, c in enumerate(chunks):
            arrs = pending[i].result()
            if nxt < len(chunks):
                pending.append(ex.submit(_chunk_arrays, chunks[nxt]))
                nxt += 1
            pending[i] = None
            yield c, _to_tensors(c, arrs, device)


def warm_chunk_cache(chunks, workers: int = 8) -> None:
    """Build every missing cache file in parallel (processes)."""
    todo = [c for c in chunks if not (CHUNK_CACHE_DIR / f"{c.path.stem}.v{CHUNK_CACHE_VERSION}.npz").is_file()]
    if not todo:
        return
    logger.info("chunk cache: building %d / %d chunks with %d workers…", len(todo), len(list(chunks)), workers)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_chunk_arrays_noret, todo, chunksize=4))


def _chunk_arrays_noret(c: ChunkRef) -> None:
    _chunk_arrays(c)


def normalise_features(features: torch.Tensor, stats: Stats) -> torch.Tensor:
    return (features - stats.feat_mean) / stats.feat_std


def denormalise_residuals(out: torch.Tensor, stats: Stats) -> torch.Tensor:
    return out * stats.resid_std + stats.resid_mean


# ---------------------------------------------------------------------------
# Aggregation + no-slip enforcement
# ---------------------------------------------------------------------------

def aggregate_predictions(
    residuals: torch.Tensor,         # (5, N, 3) -- denormalised residuals
    v_t4: torch.Tensor,              # (N, 3)
    airfoil_mask: torch.Tensor,      # (N,) bool
) -> torch.Tensor:
    """Add residuals to v_t4 and enforce no-slip (zero velocity on walls)."""
    v_out = residuals + v_t4.unsqueeze(0)          # (5, N, 3)
    v_out = v_out.clone()
    v_out[:, airfoil_mask, :] = 0.0
    return v_out


# ---------------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------------

def weighted_l1_l2(
    pred: torch.Tensor, target: torch.Tensor,
    wall_dist: torch.Tensor,
) -> torch.Tensor:
    """Mix of L1 + L2 with a mild near-wall upweight.

    pred, target  : (5, N, 3) residuals (normalised)
    wall_dist     : (N,) raw wall distance
    """
    # Near-wall weight -- emphasise boundary layer where high-freq matters.
    w = 1.0 + torch.exp(-wall_dist / (wall_dist.median() + 1e-6))
    w = w / w.mean()
    w = w.view(1, -1, 1)                           # broadcast over (T,·,3)

    diff = pred - target
    l1 = (diff.abs() * w).mean()
    l2 = ((diff ** 2) * w).mean()
    return 0.5 * l1 + 0.5 * l2


@torch.no_grad()
def metrics(
    pred_vel: torch.Tensor,                         # (5, N, 3) absolute v_out
    true_vel: torch.Tensor,                         # (5, N, 3)
) -> dict[str, float]:
    err = pred_vel - true_vel
    mse = (err ** 2).mean().item()
    mae = err.abs().mean().item()
    denom = (true_vel ** 2).mean().item() + 1e-12
    rel_l2 = math.sqrt(mse / denom)
    return {"mse": mse, "mae": mae, "rel_l2": rel_l2}


# ---------------------------------------------------------------------------
# Training loop (shared)
# ---------------------------------------------------------------------------

def _forward_chunk(
    model: nn.Module,
    ct: ChunkTensors,
    stats: Stats,
) -> torch.Tensor:
    """Run the model on one chunk, return normalised residuals (5, N, 3).

    Models that can use it receive the precomputed kNN graph via ``nbrs=`` and
    the raw wall distance via ``wall_dist=``; models that ignore them absorb
    the kwargs via ``**_``.
    """
    x = normalise_features(ct.features, stats)
    out = model(
        x, ct.pos,
        nbrs=ct.nbrs,
        wall_dist=ct.features[:, WALL_DIST_CH],
        v_t4=ct.v_t4,
    )
    if out.shape != (N_OUTPUT_HEADS, ct.pos.shape[0], 3):
        raise RuntimeError(
            f"Model returned {tuple(out.shape)}, "
            f"expected ({N_OUTPUT_HEADS}, N, 3)"
        )
    return out


def _divergence_loss(
    residuals_denorm: torch.Tensor,       # (5, N, 3)  physical residuals
    ct: ChunkTensors,
) -> torch.Tensor:
    """Soft incompressibility penalty: <|∇·v̂|²> in nondimensional form.

    Reconstruct v̂ = v_t4 + residual and compute the divergence field via the
    shared-A kNN LSQ solver. Only non-wall points contribute. Nondimensionalise
    the result by (V / L)² so div_weight ~ O(1) is meaningful across chunks
    with different velocity/length scales. V is taken from |v_t4|.max() and
    L from the chunk's position extent.
    """
    # div is a linear operator: div(v_t4 + r) - div(v_t4) = div(r). Penalising
    # div(r) directly means the kNN-LSQ numerical noise present in div(v_t4)
    # cancels out, and we only push the *added* residual toward solenoidal.
    div_r = divergence_series(residuals_denorm, ct.pos, ct.nbrs)  # (5, N)
    V = ct.v_t4.abs().max().clamp(min=1e-3)
    L = (ct.pos.max(0).values - ct.pos.min(0).values).max().clamp(min=1e-3)
    scale = V / L                                         # char. strain rate
    mask = (~ct.airfoil_mask).float()                     # (N,)
    weighted = (div_r / scale) ** 2 * mask
    return weighted.sum() / mask.sum().clamp(min=1.0) / div_r.shape[0]


def _momentum_loss(
    residuals_denorm: torch.Tensor,       # (5, N, 3)  physical residuals
    ct: ChunkTensors,
    rho: float = RHO_AIR,
    nu: float = NU_AIR,
    dt: float = DT,
    reg: float = 1e-3,
) -> torch.Tensor:
    """Soft Navier-Stokes momentum equation penalty.

    Evaluates the momentum residual
        R = ∂v/∂t + (v·∇)v + (1/ρ)∇p − ν∇²v
    at every non-wall node for each of the 5 predicted timesteps.

    Uses kNN least-squares for spatial gradients (shared Cholesky
    factorisation across timesteps), finite differences for ∂v/∂t,
    and the meshless Laplacian ∇²v ≈ (2d/K) Σ_j (v_j−v_i)/|r_j|².
    Ground-truth pressure from the data file is used for ∇p.

    Returns a scalar: non-dimensionalised <|R*|²> where R* = R / (V²/L).
    """
    T, N, _ = residuals_denorm.shape  # T = 5
    pos  = ct.pos          # (N, 3)
    nbrs = ct.nbrs         # (N, K)
    K    = nbrs.shape[1]
    pres = ct.pressure_out  # (5, N)

    # ---- absolute velocity at each output timestep ----
    v_abs = residuals_denorm + ct.v_t4.unsqueeze(0)            # (5, N, 3)

    # ---- temporal derivative: forward FD, v_prev[0]=v_t4 ----
    v_prev = torch.cat([ct.v_t4.unsqueeze(0), v_abs[:-1]], 0) # (5, N, 3)
    dvdt = (v_abs - v_prev) / dt                               # (5, N, 3)

    # ---- shared geometry ----
    dx = pos[nbrs] - pos.unsqueeze(1)                          # (N, K, 3)
    A  = torch.einsum("nki,nkj->nij", dx, dx)                 # (N, 3, 3)
    diag_mean = A.diagonal(dim1=1, dim2=2).mean(dim=-1)        # (N,)
    lam = (reg * diag_mean.clamp(min=1e-8)).view(-1, 1, 1)
    eye3 = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0)
    L = torch.linalg.cholesky(A + eye3 * lam)                 # (N, 3, 3)

    dist_sq = (dx ** 2).sum(dim=-1).clamp(min=1e-12)          # (N, K)

    # ---- batched velocity gradient tensor: (T, N, 3, 3) ----
    dv = v_abs[:, nbrs, :] - v_abs.unsqueeze(2)               # (T, N, K, 3)
    B_vel = torch.einsum("nki,tnkj->tnij", dx, dv)            # (T, N, 3, 3)
    TN = T * N
    L_exp = L.unsqueeze(0).expand(T, -1, -1, -1).reshape(TN, 3, 3)
    G = torch.cholesky_solve(
        B_vel.reshape(TN, 3, 3), L_exp
    ).reshape(T, N, 3, 3)
    # G[t,n,i,j] = ∂v_j/∂x_i

    # ---- advection: [(v·∇)v]_α = Σ_β v_β · ∂v_α/∂x_β = Σ_β v_β · G_{β,α}
    advection = torch.einsum("tnb,tnba->tna", v_abs, G)       # (T, N, 3)

    # ---- pressure gradient (kNN LSQ for scalar field) ----
    dp = pres[:, nbrs] - pres.unsqueeze(2)                     # (T, N, K)
    Bp = torch.einsum("nki,tnk->tni", dx, dp)                 # (T, N, 3)
    grad_p = torch.cholesky_solve(
        Bp.reshape(TN, 3, 1), L_exp
    ).reshape(T, N, 3)

    # ---- Laplacian (meshless / Brookshaw formulation) ----
    lap = (2.0 * 3.0 / K) * (dv / dist_sq[None, :, :, None]).sum(dim=2)

    # ---- momentum residual ----
    R = dvdt + advection + grad_p / rho - nu * lap             # (T, N, 3)

    # ---- nondimensionalise by V²/L ----
    V = ct.v_t4.abs().max().clamp(min=1e-3)
    Lscale = (pos.max(0).values - pos.min(0).values).max().clamp(min=1e-3)
    scale = V * V / Lscale
    mask = (~ct.airfoil_mask).float()                          # (N,)
    weighted = ((R / scale) ** 2).sum(dim=-1) * mask           # (T, N)
    return weighted.sum() / mask.sum().clamp(min=1.0) / T


def _enstrophy_loss(
    residuals_denorm: torch.Tensor,       # (5, N, 3) physical residuals
    ct: ChunkTensors,
) -> torch.Tensor:
    """L1 on the enstrophy field |ω|² between prediction and ground truth.

    The standard weighted-L1+L2 on velocity underfits the tail of the energy
    spectrum that governs wake small-scale content. Adding a direct match on
    |ω|² = ‖curl v‖² pushes the model to reproduce the correct turbulence
    intensity distribution. Non-dimensionalised by (V/L)⁴ so the weight has
    a chunk-independent meaning.
    """
    v_pred = residuals_denorm + ct.v_t4.unsqueeze(0)               # (5, N, 3)
    v_true = ct.targets + ct.v_t4.unsqueeze(0)

    w_pred = vorticity_series(v_pred, ct.pos, ct.nbrs)             # (5, N, 3)
    w_true = vorticity_series(v_true, ct.pos, ct.nbrs)
    ens_pred = (w_pred ** 2).sum(dim=-1)                           # (5, N)
    ens_true = (w_true ** 2).sum(dim=-1)

    V = ct.v_t4.abs().max().clamp(min=1e-3)
    L = (ct.pos.max(0).values - ct.pos.min(0).values).max().clamp(min=1e-3)
    scale = (V / L) ** 2                                            # (1/s²)
    diff = (ens_pred - ens_true) / (scale ** 2)
    mask = (~ct.airfoil_mask).float()                               # (N,)
    weighted = diff.abs() * mask
    return weighted.sum() / mask.sum().clamp(min=1.0) / weighted.shape[0]


@torch.no_grad()
def evaluate(
    model: nn.Module,
    chunks: list[ChunkRef],
    stats: Stats,
    device: torch.device,
    amp: bool = False,
) -> dict[str, float]:
    """Full-field metrics over ``chunks``. ``amp`` runs the model in bf16 on CUDA."""
    model.eval()
    use_amp = amp and torch.device(device).type == "cuda"
    totals = {"mse": 0.0, "mae": 0.0, "rel_l2": 0.0, "n": 0}
    for c, ct in iter_chunks(chunks, device):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out_norm = _forward_chunk(model, ct, stats)
        out_norm = out_norm.float()
        residuals = denormalise_residuals(out_norm, stats)
        v_pred = aggregate_predictions(residuals, ct.v_t4, ct.airfoil_mask)
        v_true = ct.targets + ct.v_t4.unsqueeze(0)
        v_true = v_true.clone()
        v_true[:, ct.airfoil_mask, :] = 0.0
        m = metrics(v_pred, v_true)
        for k in ("mse", "mae", "rel_l2"):
            totals[k] += m[k]
        totals["n"] += 1
    n = max(totals["n"], 1)
    return {k: totals[k] / n for k in ("mse", "mae", "rel_l2")}


def train(
    model: nn.Module,
    train_chunks: list[ChunkRef],
    val_chunks: list[ChunkRef],
    stats: Stats,
    *,
    device: torch.device | str = "cuda",
    epochs: int = 5,
    lr: float = 3e-4,
    weight_decay: float = 1e-5,
    grad_accum: int = 1,
    grad_clip: float = 1.0,
    log_every: int = 1,
    progress_every: int = 10,
    amp: bool = False,
    div_weight: float = 0.0,
    mom_weight: float = 0.01,
    enstrophy_weight: float = 0.0,
    ckpt_path: Path | str | None = None,
    save_every: int = 0,
    warmup_epochs: int = 0,
    early_stopping_patience: int = 0,
    seed: int = 0,
    train_nodes_per_step: int = 0,
    max_val_chunks: int = 0,
    train_eval_chunks: int = 0,
    time_budget_s: float = 0.0,
) -> dict:
    """Train one model. Returns a history dict.

    History keys (one entry per finished epoch): ``train_loss``, ``val``
    (metrics dict), ``train_eval`` (metrics on a fixed train subset, comparable
    to ``val``), ``lr``, ``epoch_seconds``, ``grad_norm``, ``elapsed_seconds``.

    Parameters
    ----------
    amp
        If True, run the forward + loss under bfloat16 autocast on CUDA. The
        bf16 on Ampere+ doesn't need a grad scaler.
    div_weight
        Weight of the soft incompressibility penalty <|∇·v̂|²>. 0 disables.
    mom_weight
        Weight of the Navier-Stokes momentum equation penalty. 0 disables.
        Default 0.01 (enabled). Uses air properties for ρ, ν.
    enstrophy_weight
        Weight of the |ω|² enstrophy-matching L1 between prediction and GT.
        Pushes the model to reproduce turbulence intensity distribution
        even when MSE saturates. 0 disables; 0.005 is a good starting value.
    progress_every
        Print running loss every N steps within an epoch (0 to disable).
    save_every
        Save a checkpoint every N epochs (filename: <stem>_ep<epoch>.pt).
        0 disables periodic saving (only best-val is saved).
    warmup_epochs
        Number of epochs for linear LR warmup from 0 to ``lr``.
        0 disables warmup.
    early_stopping_patience
        Stop training if val rel_l2 has not improved for this many epochs.
        0 disables early stopping.
    train_eval_chunks
        Also evaluate this many fixed *train* chunks every epoch (same metric
        as validation) to expose the generalisation gap. 0 disables.
    time_budget_s
        Hard wall-clock limit for the training loop (0 = none). No new epoch
        is started if the next one would not fit; the best checkpoint stays.
    train_nodes_per_step
        Train on this many randomly sampled points of each chunk instead of
        the whole field (needs a model with ``forward_sampled``). Memory per
        step then scales with this number. The physics losses need the full
        field and are skipped while sampling. 0 trains on every point.
    max_val_chunks
        Validate on a fixed random subset of this many val chunks per epoch
        (0 = all). The subset stays the same so epochs remain comparable.
    """
    device = torch.device(device)
    model.to(device)
    stats = stats.to(device)

    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
    )

    # -- LR schedule: optional linear warmup + cosine decay ----------------
    total_steps = max(epochs, 1) * max(len(train_chunks), 1)
    warmup_steps = warmup_epochs * max(len(train_chunks), 1)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return step / max(warmup_steps, 1)
        # Cosine decay over remaining steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    use_amp = amp and device.type == "cuda"
    amp_dtype = torch.bfloat16

    rng = random.Random(seed)
    node_rng = np.random.default_rng(seed)
    sampling = train_nodes_per_step > 0
    if sampling and not hasattr(model, "forward_sampled"):
        raise ValueError(f"{model.__class__.__name__} does not support train_nodes_per_step")
    if sampling and (div_weight > 0 or mom_weight > 0 or enstrophy_weight > 0):
        logger.info(
            "train: sampling %d points per step — physics losses (div/mom/enstrophy) "
            "need the full field and are skipped.", train_nodes_per_step,
        )
        div_weight = mom_weight = enstrophy_weight = 0.0
    if max_val_chunks and len(val_chunks) > max_val_chunks:
        val_chunks = random.Random(seed).sample(list(val_chunks), max_val_chunks)
        logger.info("train: validating on %d fixed val chunks per epoch.", len(val_chunks))
    train_eval_set = random.Random(seed + 1).sample(list(train_chunks), min(train_eval_chunks, len(train_chunks))) \
        if train_eval_chunks > 0 else []
    history = {"train_loss": [], "val": [], "train_eval": [], "lr": [], "epoch_seconds": [],
               "grad_norm": [], "elapsed_seconds": [], "stopped_by": "epochs"}
    t_start = time.time()
    best_val = math.inf
    patience_counter = 0
    n_steps = len(train_chunks)

    ckpt_path_obj = Path(ckpt_path) if ckpt_path else None

    for epoch in range(epochs):
        model.train()
        order = list(train_chunks)
        rng.shuffle(order)

        running_data = 0.0
        running_div = 0.0
        running_mom = 0.0
        running_ens = 0.0
        running_total = 0.0
        running_gn = 0.0
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        if time_budget_s > 0 and epoch > 0:
            mean_ep = (time.time() - t_start) / epoch
            if time.time() - t_start + mean_ep > time_budget_s:
                history["stopped_by"] = "time_budget"
                logger.info("train: time budget of %.0fs reached after %d epochs — stopping.", time_budget_s, epoch)
                break

        for step, (c, ct) in enumerate(iter_chunks(order, device)):

            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=use_amp,
            ):
                if sampling:
                    out_norm, idx = model.forward_sampled(
                        normalise_features(ct.features, stats), ct.pos,
                        train_nodes_per_step, node_rng, nbrs=ct.nbrs,
                    )
                    tgt_norm = (ct.targets[:, idx] - stats.resid_mean) / stats.resid_std
                    wall = ct.features[idx, WALL_DIST_CH]
                else:
                    out_norm = _forward_chunk(model, ct, stats)
                    tgt_norm = (ct.targets - stats.resid_mean) / stats.resid_std
                    wall = ct.features[:, WALL_DIST_CH]
                data_loss = weighted_l1_l2(out_norm, tgt_norm, wall)

            loss = data_loss
            div_term = torch.tensor(0.0, device=device)
            mom_term = torch.tensor(0.0, device=device)
            ens_term = torch.tensor(0.0, device=device)
            residuals_phys = None
            if div_weight > 0.0 or mom_weight > 0.0 or enstrophy_weight > 0.0:
                # Physics losses: compute in fp32 (solves are LAPACK-only)
                residuals_phys = (
                    out_norm.float() * stats.resid_std + stats.resid_mean
                )
            if div_weight > 0.0:
                div_term = _divergence_loss(residuals_phys, ct)
                loss = loss + div_weight * div_term
            if mom_weight > 0.0:
                mom_term = _momentum_loss(residuals_phys, ct)
                loss = loss + mom_weight * mom_term
            if enstrophy_weight > 0.0:
                ens_term = _enstrophy_loss(residuals_phys, ct)
                loss = loss + enstrophy_weight * ens_term

            (loss / grad_accum).backward()

            if (step + 1) % grad_accum == 0:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                running_gn += float(gn)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            running_data += data_loss.item()
            running_div += div_term.detach().item()
            running_mom += mom_term.detach().item()
            running_ens += ens_term.detach().item()
            running_total += loss.detach().item()

            if progress_every and (step + 1) % progress_every == 0:
                done = step + 1
                elapsed = time.time() - t0
                its = done / elapsed
                eta = (n_steps - done) / its if its > 0 else 0
                cur_lr = opt.param_groups[0]["lr"]
                mom_str = f"  mom={running_mom/done:.4f}" if mom_weight > 0 else ""
                ens_str = f"  ens={running_ens/done:.4f}" if enstrophy_weight > 0 else ""
                logger.info(
                    f"  [ep {epoch+1}] step {done:>4}/{n_steps}  "
                    f"total={running_total/done:.4f}  "
                    f"data={running_data/done:.4f}  "
                    f"div={running_div/done:.4f}{mom_str}{ens_str}  "
                    f"lr={cur_lr:.2e}  "
                    f"({its:.2f} it/s, eta {eta:.0f}s)",
                )

        avg_data = running_data / max(len(order), 1)
        avg_div = running_div / max(len(order), 1)
        avg_mom = running_mom / max(len(order), 1)
        avg_ens = running_ens / max(len(order), 1)
        avg_total = running_total / max(len(order), 1)
        val_m = evaluate(model, val_chunks, stats, device, amp=use_amp) if val_chunks else {}
        history["train_loss"].append(avg_data)
        history["val"].append(val_m)
        history["lr"].append(float(opt.param_groups[0]["lr"]))
        history["grad_norm"].append(running_gn / max(len(order) // max(grad_accum, 1), 1))
        history["epoch_seconds"].append(time.time() - t0)
        history["train_eval"].append(
            evaluate(model, train_eval_set, stats, device, amp=use_amp) if train_eval_set else {})
        history["elapsed_seconds"].append(time.time() - t_start)

        if epoch % log_every == 0:
            took = time.time() - t0
            extra = (
                f"  val rel_l2={val_m['rel_l2']:.4f} mae={val_m['mae']:.3f}"
                if val_m else ""
            )
            div_str = f"  div={avg_div:.4f}" if div_weight > 0 else ""
            mom_str = f"  mom={avg_mom:.4f}" if mom_weight > 0 else ""
            ens_str = f"  ens={avg_ens:.4f}" if enstrophy_weight > 0 else ""
            cur_lr = opt.param_groups[0]["lr"]
            logger.info(
                f"[{model.__class__.__name__}] epoch {epoch+1}/{epochs}  "
                f"total={avg_total:.4f}  data={avg_data:.4f}"
                f"{div_str}{mom_str}{ens_str}  "
                f"lr={cur_lr:.2e}  ({took:.1f}s){extra}",
            )

        # -- Periodic checkpoint saving ------------------------------------
        if save_every and ckpt_path_obj and (epoch + 1) % save_every == 0:
            ep_path = ckpt_path_obj.with_name(
                f"{ckpt_path_obj.stem}_ep{epoch+1}{ckpt_path_obj.suffix}"
            )
            _save_ckpt(model, stats, ep_path, epoch=epoch + 1)
            logger.info(f"  saved periodic checkpoint: {ep_path.name}")

        # -- Best-val checkpoint + early stopping --------------------------
        if ckpt_path_obj and val_m and val_m["rel_l2"] < best_val:
            best_val = val_m["rel_l2"]
            patience_counter = 0
            _save_ckpt(model, stats, ckpt_path_obj, epoch=epoch + 1)
        elif val_m:
            patience_counter += 1

        if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
            logger.info(
                f"[{model.__class__.__name__}] early stopping at epoch {epoch+1} "
                f"(no improvement for {early_stopping_patience} epochs, "
                f"best val rel_l2={best_val:.4f})",
            )
            history["stopped_by"] = "early_stopping"
            break

    if ckpt_path_obj and not val_chunks:
        _save_ckpt(model, stats, ckpt_path_obj, epoch=epochs)

    return history


def _save_ckpt(model: nn.Module, stats: Stats, path: Path, epoch: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Each model stores its constructor kwargs in self._config so the
    # checkpoint can be reconstructed later without the caller having to
    # remember which hyperparameters it was trained with.
    torch.save({
        "state_dict": model.state_dict(),
        "model_class": model.__class__.__name__,
        "model_config": getattr(model, "_config", {}),
        "epoch": epoch,
        "stats": {
            "feat_mean": stats.feat_mean.cpu(),
            "feat_std": stats.feat_std.cpu(),
            "resid_mean": stats.resid_mean.cpu(),
            "resid_std": stats.resid_std.cpu(),
        },
    }, path)


def load_ckpt(
    path: Path | str, model: nn.Module, device: torch.device | str = "cpu",
) -> Stats:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    s = ckpt["stats"]
    return Stats(s["feat_mean"], s["feat_std"], s["resid_mean"], s["resid_std"])


def load_ckpt_and_build(
    path: Path | str,
    cls: type[nn.Module],
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, Stats]:
    """Reconstruct a model *from its saved config* and load the weights."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {})
    model = cls(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    s = ckpt["stats"]
    return model, Stats(
        s["feat_mean"], s["feat_std"], s["resid_mean"], s["resid_std"],
    )


@torch.no_grad()
def predict_chunk(
    model: nn.Module, c: ChunkRef, stats: Stats,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (v_pred, v_true) of shape (5, N, 3) on CPU."""
    device = torch.device(device)
    model.to(device).eval()
    stats = stats.to(device)
    ct = load_chunk(c, device)
    out_norm = _forward_chunk(model, ct, stats)
    residuals = denormalise_residuals(out_norm, stats)
    v_pred = aggregate_predictions(residuals, ct.v_t4, ct.airfoil_mask)
    v_true = ct.targets + ct.v_t4.unsqueeze(0)
    v_true = v_true.clone()
    v_true[:, ct.airfoil_mask, :] = 0.0
    return v_pred.cpu(), v_true.cpu()
