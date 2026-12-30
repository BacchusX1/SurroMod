"""Benchmark baselines for 3D field prediction.

Every model here is a drop-in replacement for the Finite Graph v4 wrapper in
:func:`finite_graph.core.train` / :func:`finite_graph.core.evaluate`, so all of
them see the same chunks, the same normalised 26-channel point features, the same
loss and the same metrics:

* ``forward(features, pos, *, nbrs, ...)``       → ``(5, N, 3)`` normalised residuals
* ``forward_sampled(features, pos, n, rng, ...)`` → ``((5, M, 3), idx)`` for a random
  subset of fluid points (memory scales with ``n``, not with the chunk size).

Models
------
==============  ===============================================================
``DNNModel``        point-wise residual MLP (no spatial context beyond the features)
``PINNModel``       Fourier-feature coordinate network; meant to be trained with the
                    Navier–Stokes / continuity residual losses of ``core.train``
``PointNetModel``   per-point MLP + global max/mean-pooled context
``CNN3DModel``      point features → voxel grid → 3D U-Net → trilinear read-out
``FNO3DModel``      same voxel grid → 3D Fourier Neural Operator
``GraphSAGEModel``  2-layer GraphSAGE on the kNN graph (fixed fan-out)
``DGCNNModel``      2-layer EdgeConv (max-aggregation) on the kNN graph
``GATModel``        2-layer multi-head graph attention on the kNN graph
``TransolverModel`` Physics-Attention transformer (slice tokens, linear in N)
==============  ===============================================================
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_IN = 26          # core.N_INPUT_CH
N_HEADS_OUT = 5    # core.N_OUTPUT_HEADS
AIRFOIL_CH = 20    # core.AIRFOIL_IND_CH (0/1 flag, left unscaled by Stats)


def _capture(local_vars: dict) -> dict:
    """Constructor kwargs of a model, for checkpoint reconstruction."""
    return {k: v for k, v in local_vars.items() if k not in ("self", "__class__")}


def _batched(fn, x: torch.Tensor, bs: int = 32768) -> torch.Tensor:
    """Apply ``fn`` in slices when no gradient is needed (full-field inference)."""
    if torch.is_grad_enabled() or x.shape[0] <= bs:
        return fn(x)
    return torch.cat([fn(x[i:i + bs]) for i in range(0, x.shape[0], bs)], dim=0)


def _to_heads(y: torch.Tensor) -> torch.Tensor:
    """``(M, 15)`` → ``(5, M, 3)``."""
    return y.reshape(-1, N_HEADS_OUT, 3).permute(1, 0, 2).contiguous()


def _fluid_sample(features: torch.Tensor, n: int, rng: np.random.Generator) -> torch.Tensor:
    fluid = np.flatnonzero(features[:, AIRFOIL_CH].detach().cpu().numpy() < 0.5)
    pick = np.sort(rng.choice(fluid, size=min(n, fluid.size), replace=False))
    return torch.from_numpy(pick).to(features.device)


class FieldModel(nn.Module):
    """Common interface; subclasses implement :meth:`forward_subset`."""

    def forward_subset(
        self, features: torch.Tensor, pos: torch.Tensor,
        idx: Optional[torch.Tensor], nbrs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, features, pos, *, nbrs=None, **_) -> torch.Tensor:
        return self.forward_subset(features, pos, None, nbrs)

    def forward_sampled(self, features, pos, n_nodes, rng, nbrs=None, **_):
        idx = _fluid_sample(features, n_nodes, rng)
        return self.forward_subset(features, pos, idx, nbrs), idx


# ---------------------------------------------------------------------------
# Point-wise models
# ---------------------------------------------------------------------------

class _ResBlock(nn.Module):
    def __init__(self, h: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.fc1 = nn.Linear(h, h)
        self.fc2 = nn.Linear(h, h)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))


def _res_mlp(i: int, h: int, depth: int, dropout: float, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(i, h),
        *[_ResBlock(h, dropout) for _ in range(depth)],
        nn.LayerNorm(h), nn.GELU(), nn.Linear(h, o),
    )


class DNNModel(FieldModel):
    """Residual MLP applied independently to every point."""

    def __init__(self, in_ch: int = N_IN, hidden: int = 256, depth: int = 6, dropout: float = 0.0):
        super().__init__()
        self._config = _capture(locals())
        self.net = _res_mlp(in_ch, hidden, depth, dropout, N_HEADS_OUT * 3)

    def forward_subset(self, features, pos, idx, nbrs=None):
        x = features if idx is None else features[idx]
        return _to_heads(_batched(self.net, x))


class PINNModel(FieldModel):
    """Fourier-feature coordinate network.

    The point's position (scaled to the chunk bounding box) is lifted with fixed
    random Fourier features and fed together with the history features. Train it
    with ``mom_weight`` / ``div_weight`` > 0 on the full field
    (``train_nodes_per_step = 0``) to get the physics-informed residual losses.
    """

    def __init__(
        self, in_ch: int = N_IN, hidden: int = 128, depth: int = 6,
        n_fourier: int = 32, fourier_scale: float = 4.0, dropout: float = 0.0,
    ):
        super().__init__()
        self._config = _capture(locals())
        g = torch.Generator().manual_seed(1234)
        self.register_buffer("B", torch.randn(3, n_fourier, generator=g) * fourier_scale)
        self.net = _res_mlp(in_ch + 2 * n_fourier, hidden, depth, dropout, N_HEADS_OUT * 3)

    def forward_subset(self, features, pos, idx, nbrs=None):
        lo, hi = pos.min(0).values, pos.max(0).values
        p = 2.0 * (pos - lo) / (hi - lo).clamp(min=1e-6) - 1.0
        if idx is not None:
            p, features = p[idx], features[idx]

        def run(args):
            return self.net(args)

        proj = (2.0 * math.pi) * (p.float() @ self.B)
        x = torch.cat([features, torch.sin(proj).to(features.dtype), torch.cos(proj).to(features.dtype)], dim=-1)
        return _to_heads(_batched(run, x))


class PointNetModel(FieldModel):
    """Per-point MLP + global (max ‖ mean) pooled context, as in PointNet segmentation."""

    def __init__(
        self, in_ch: int = N_IN, hidden: int = 128, global_dim: int = 256,
        n_global: int = 4096, dropout: float = 0.0,
    ):
        super().__init__()
        self._config = _capture(locals())
        self.n_global = n_global
        self.local = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.to_global = nn.Sequential(nn.Linear(hidden, global_dim), nn.GELU(), nn.Linear(global_dim, global_dim))
        self.head = nn.Sequential(
            nn.Linear(hidden + 2 * global_dim, hidden * 2), nn.LayerNorm(hidden * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden * 2, hidden), nn.GELU(),
            nn.Linear(hidden, N_HEADS_OUT * 3),
        )

    def _global(self, local: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
        g = self.to_global(local[sel])
        return torch.cat([g.max(0).values, g.mean(0)], dim=-1)

    def forward_subset(self, features, pos, idx, nbrs=None):
        x = features if idx is None else features[idx]
        n = x.shape[0]
        if idx is None:
            # Fixed pseudo-random set of fluid points → reproducible context at test time.
            fluid = torch.nonzero(features[:, AIRFOIL_CH] < 0.5).squeeze(-1)
            gen = torch.Generator().manual_seed(0)
            pick = torch.randperm(fluid.numel(), generator=gen)[: self.n_global].to(fluid.device)
            ctx_feats = features[fluid[pick]]
            g = self._global(self.local(ctx_feats), torch.arange(ctx_feats.shape[0], device=x.device))
        else:
            g = self._global(self.local(x), torch.arange(n, device=x.device))

        def run(xb):
            return self.head(torch.cat([self.local(xb), g.expand(xb.shape[0], -1)], dim=-1))

        return _to_heads(_batched(run, x))


# ---------------------------------------------------------------------------
# Voxel-grid models (CNN / FNO)
# ---------------------------------------------------------------------------

def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class _ConvBlock(nn.Sequential):
    def __init__(self, i: int, o: int):
        super().__init__(
            nn.Conv3d(i, o, 3, padding=1), _gn(o), nn.GELU(),
            nn.Conv3d(o, o, 3, padding=1), _gn(o), nn.GELU(),
        )


class UNet3D(nn.Module):
    def __init__(self, in_ch: int, base: int):
        super().__init__()
        self.e1 = _ConvBlock(in_ch, base)
        self.e2 = _ConvBlock(base, 2 * base)
        self.e3 = _ConvBlock(2 * base, 4 * base)
        self.mid = _ConvBlock(4 * base, 4 * base)
        self.d3 = _ConvBlock(8 * base, 2 * base)
        self.d2 = _ConvBlock(4 * base, base)
        self.d1 = _ConvBlock(2 * base, base)
        self.out_ch = base

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool3d(e1, 2))
        e3 = self.e3(F.max_pool3d(e2, 2))
        m = self.mid(F.max_pool3d(e3, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="trilinear", align_corners=False)
        d3 = self.d3(torch.cat([up(m), e3], 1))
        d2 = self.d2(torch.cat([up(d3), e2], 1))
        return self.d1(torch.cat([up(d2), e1], 1))


class _SpectralConv3d(nn.Module):
    def __init__(self, ch: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (ch * ch)
        self.w = nn.Parameter(scale * torch.randn(4, ch, ch, modes, modes, modes, 2))

    def forward(self, x):                                   # (B, C, D, H, W)
        B, C, D, H, W = x.shape
        m = self.modes
        with torch.autocast(device_type="cuda", enabled=False):
            xf = torch.fft.rfftn(x.float(), dim=(-3, -2, -1))
            out = torch.zeros(B, C, D, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
            w = torch.view_as_complex(self.w.float())
            corners = [
                (slice(0, m), slice(0, m)), (slice(D - m, D), slice(0, m)),
                (slice(0, m), slice(H - m, H)), (slice(D - m, D), slice(H - m, H)),
            ]
            for k, (sd, sh) in enumerate(corners):
                out[:, :, sd, sh, :m] = torch.einsum("bixyz,ioxyz->boxyz", xf[:, :, sd, sh, :m], w[k])
            return torch.fft.irfftn(out, s=(D, H, W), dim=(-3, -2, -1))


class FNO3D(nn.Module):
    def __init__(self, in_ch: int, width: int, modes: int, layers: int):
        super().__init__()
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.spec = nn.ModuleList(_SpectralConv3d(width, modes) for _ in range(layers))
        self.skip = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(layers))
        self.out_ch = width

    def forward(self, x):
        x = self.lift(x)
        for spec, skip in zip(self.spec, self.skip):
            x = F.gelu(spec(x) + skip(x))
        return x


class _VoxelModel(FieldModel):
    """Scatter point features to a regular grid, run a 3D trunk, read out at the points."""

    def __init__(self, trunk: nn.Module, in_ch: int, grid: int, hidden: int, dropout: float):
        super().__init__()
        self.grid = grid
        self.trunk = trunk
        self.head = nn.Sequential(
            nn.Linear(trunk.out_ch + in_ch, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, N_HEADS_OUT * 3),
        )

    def _voxelise(self, features: torch.Tensor, pos: torch.Tensor):
        G = self.grid
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            lo, hi = pos.min(0).values, pos.max(0).values
            p = (pos - lo) / (hi - lo).clamp(min=1e-6)                      # [0, 1]
            ij = (p * G).long().clamp(0, G - 1)
            flat = (ij[:, 2] * G + ij[:, 1]) * G + ij[:, 0]
            C = features.shape[1]
            acc = torch.zeros(G ** 3, C, device=pos.device).index_add_(0, flat, features.float())
            cnt = torch.zeros(G ** 3, device=pos.device).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
            g = torch.cat([acc / cnt.clamp(min=1).unsqueeze(1), (cnt > 0).float().unsqueeze(1)], dim=1)
            g = g.t().reshape(1, C + 1, G, G, G)
        return g, p

    def forward_subset(self, features, pos, idx, nbrs=None):
        grid, p = self._voxelise(features, pos)
        ctx = self.trunk(grid).float()                                      # (1, F, G, G, G)
        sel = p if idx is None else p[idx]
        x = features if idx is None else features[idx]

        def run(pair):
            pts, xb = pair[:, :3], pair[:, 3:]
            samp = F.grid_sample(
                ctx, (pts * 2 - 1).float().view(1, 1, 1, -1, 3),
                mode="bilinear", padding_mode="border", align_corners=False,
            ).view(ctx.shape[1], -1).t()
            return self.head(torch.cat([samp.to(xb.dtype), xb], dim=-1))

        return _to_heads(_batched(run, torch.cat([sel.to(x.dtype), x], dim=-1)))


class CNN3DModel(_VoxelModel):
    def __init__(self, in_ch: int = N_IN, grid: int = 32, base: int = 24, hidden: int = 128, dropout: float = 0.0):
        assert grid % 8 == 0, "grid must be divisible by 8"
        cfg = _capture(locals())
        super().__init__(UNet3D(in_ch + 1, base), in_ch, grid, hidden, dropout)
        self._config = cfg


class FNO3DModel(_VoxelModel):
    def __init__(
        self, in_ch: int = N_IN, grid: int = 32, width: int = 24, modes: int = 8,
        layers: int = 4, hidden: int = 128, dropout: float = 0.0,
    ):
        assert modes <= grid // 2, "modes must be <= grid/2"
        cfg = _capture(locals())
        super().__init__(FNO3D(in_ch + 1, width, modes, layers), in_ch, grid, hidden, dropout)
        self._config = cfg


# ---------------------------------------------------------------------------
# Graph models on the precomputed kNN graph (GraphSAGE / EdgeConv / GAT)
# ---------------------------------------------------------------------------

class _GraphConv(nn.Module):
    EDGE = 4  # unit offset (3) + distance ratio (1)

    def __init__(self, kind: str, h: int, heads: int):
        super().__init__()
        self.kind, self.h, self.heads = kind, h, heads
        self.norm = nn.LayerNorm(h)
        if kind == "sage":
            self.msg = nn.Sequential(nn.Linear(h + self.EDGE, h), nn.GELU())
            self.upd = nn.Linear(2 * h, h)
        elif kind == "edge":
            self.msg = nn.Sequential(nn.Linear(2 * h + self.EDGE, h), nn.GELU(), nn.Linear(h, h))
            self.upd = nn.Linear(2 * h, h)
        elif kind == "gat":
            assert h % heads == 0
            self.proj = nn.Linear(h, h, bias=False)
            self.att_i = nn.Parameter(torch.randn(heads, h // heads) * 0.1)
            self.att_j = nn.Parameter(torch.randn(heads, h // heads) * 0.1)
            self.att_e = nn.Linear(self.EDGE, heads, bias=False)
            self.upd = nn.Linear(2 * h, h)
        else:
            raise ValueError(kind)

    def forward(self, hi: torch.Tensor, hj: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        # hi: (M, H) centres · hj: (M, K, H) neighbours · e: (M, K, EDGE)
        M, K, H = hj.shape
        if self.kind == "sage":
            agg = self.msg(torch.cat([hj, e], -1)).mean(1)
        elif self.kind == "edge":
            agg = self.msg(torch.cat([hi.unsqueeze(1).expand(-1, K, -1), hj - hi.unsqueeze(1), e], -1)).max(1).values
        else:
            d = H // self.heads
            zi = self.proj(hi).view(M, self.heads, d)
            zj = self.proj(hj).view(M, K, self.heads, d)
            score = (zi.unsqueeze(1) * self.att_i).sum(-1) + (zj * self.att_j).sum(-1) + self.att_e(e)
            alpha = torch.softmax(F.leaky_relu(score, 0.2), dim=1)           # (M, K, heads)
            agg = (alpha.unsqueeze(-1) * zj).sum(1).reshape(M, H)
        return hi + F.gelu(self.norm(self.upd(torch.cat([hi, agg], -1))))


class _GraphModel(FieldModel):
    kind = "sage"

    def __init__(self, in_ch: int, hidden: int, fanout: int, heads: int, dropout: float):
        super().__init__()
        self.fanout = fanout
        self.enc = nn.Sequential(nn.Linear(in_ch, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.conv1 = _GraphConv(self.kind, hidden, heads)
        self.conv2 = _GraphConv(self.kind, hidden, heads)
        self.head = nn.Sequential(
            nn.Linear(hidden + in_ch, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, N_HEADS_OUT * 3),
        )

    @staticmethod
    def _edges(pos, centres, nb):
        rel = pos[nb] - pos[centres].unsqueeze(1)                           # (M, K, 3)
        dist = rel.norm(dim=-1, keepdim=True)
        mean = dist.mean(1, keepdim=True).clamp(min=1e-9)
        return torch.cat([rel / dist.clamp(min=1e-9), dist / mean], dim=-1)

    def _conv(self, conv, h, lut, centres, nbrs, pos):
        def block(c):
            nb = nbrs[c]
            return conv(h[lut[c]], h[lut[nb]], self._edges(pos, c, nb))
        if torch.is_grad_enabled() or centres.numel() <= 16384:
            return block(centres)
        return torch.cat([block(centres[i:i + 16384]) for i in range(0, centres.numel(), 16384)], 0)

    def forward_subset(self, features, pos, idx, nbrs=None):
        if nbrs is None:
            raise ValueError(f"{self.__class__.__name__} needs the kNN graph (nbrs=).")
        N = features.shape[0]
        nb = nbrs[:, : self.fanout]
        dev = features.device
        if idx is None:
            S = N1 = N2 = torch.arange(N, device=dev)
        else:
            S = idx
            N1 = torch.unique(torch.cat([S, nb[S].reshape(-1)]))
            N2 = torch.unique(torch.cat([N1, nb[N1].reshape(-1)]))
        h0 = _batched(self.enc, features[N2])
        lut = torch.full((N,), -1, dtype=torch.long, device=dev)
        lut[N2] = torch.arange(N2.numel(), device=dev)
        h1 = self._conv(self.conv1, h0, lut, N1, nb, pos)
        lut1 = torch.full((N,), -1, dtype=torch.long, device=dev)
        lut1[N1] = torch.arange(N1.numel(), device=dev)
        h2 = self._conv(self.conv2, h1, lut1, S, nb, pos)
        return _to_heads(_batched(self.head, torch.cat([h2, features[S]], -1)))


class GraphSAGEModel(_GraphModel):
    kind = "sage"

    def __init__(self, in_ch: int = N_IN, hidden: int = 96, fanout: int = 8, dropout: float = 0.0):
        cfg = _capture(locals())
        super().__init__(in_ch, hidden, fanout, 1, dropout)
        self._config = cfg


class DGCNNModel(_GraphModel):
    kind = "edge"

    def __init__(self, in_ch: int = N_IN, hidden: int = 96, fanout: int = 8, dropout: float = 0.0):
        cfg = _capture(locals())
        super().__init__(in_ch, hidden, fanout, 1, dropout)
        self._config = cfg


class GATModel(_GraphModel):
    kind = "gat"

    def __init__(self, in_ch: int = N_IN, hidden: int = 96, fanout: int = 8, heads: int = 4, dropout: float = 0.0):
        cfg = _capture(locals())
        super().__init__(in_ch, hidden, fanout, heads, dropout)
        self._config = cfg


# ---------------------------------------------------------------------------
# Transolver (Physics-Attention)
# ---------------------------------------------------------------------------

class _PhysicsAttention(nn.Module):
    def __init__(self, h: int, heads: int, slices: int):
        super().__init__()
        assert h % heads == 0
        self.heads, self.d = heads, h // heads
        self.inp = nn.Linear(h, h)
        self.slice = nn.Linear(self.d, slices)
        self.temp = nn.Parameter(torch.full((heads, 1, 1), 0.5))
        self.q = nn.Linear(self.d, self.d, bias=False)
        self.k = nn.Linear(self.d, self.d, bias=False)
        self.v = nn.Linear(self.d, self.d, bias=False)
        self.out = nn.Linear(h, h)

    def forward(self, x):                                                   # (N, H)
        N = x.shape[0]
        xh = self.inp(x).view(N, self.heads, self.d).permute(1, 0, 2)       # (h, N, d)
        w = torch.softmax(self.slice(xh) / self.temp.clamp(min=0.1), dim=-1)  # (h, N, M)
        tok = torch.einsum("hnm,hnd->hmd", w, xh) / (w.sum(1).unsqueeze(-1) + 1e-5)
        att = torch.softmax(self.q(tok) @ self.k(tok).transpose(-1, -2) / math.sqrt(self.d), dim=-1)
        tok = att @ self.v(tok)
        y = torch.einsum("hnm,hmd->hnd", w, tok).permute(1, 0, 2).reshape(N, -1)
        return self.out(y)


class _TransolverBlock(nn.Module):
    def __init__(self, h: int, heads: int, slices: int, dropout: float):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.attn = _PhysicsAttention(h, heads, slices)
        self.mlp = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * h, h))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class TransolverModel(FieldModel):
    def __init__(
        self, in_ch: int = N_IN, hidden: int = 128, layers: int = 4,
        slices: int = 32, heads: int = 4, dropout: float = 0.0,
    ):
        super().__init__()
        self._config = _capture(locals())
        self.enc = nn.Sequential(nn.Linear(in_ch, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(_TransolverBlock(hidden, heads, slices, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, N_HEADS_OUT * 3))

    def forward_subset(self, features, pos, idx, nbrs=None):
        x = features if idx is None else features[idx]
        h = self.enc(x)
        for blk in self.blocks:
            h = blk(h)
        return _to_heads(self.head(h))


# ---------------------------------------------------------------------------
# Registry: pipeline node ``model`` name → checkpoint key / class
# ---------------------------------------------------------------------------

BASELINES: dict[str, tuple[str, type[FieldModel]]] = {
    "DNN": ("dnn", DNNModel),
    "PINN": ("pinn", PINNModel),
    "PointNet": ("pointnet", PointNetModel),
    "CNN3D": ("cnn3d", CNN3DModel),
    "FNO3D": ("fno3d", FNO3DModel),
    "GraphSAGE": ("graphsage", GraphSAGEModel),
    "DGCNN": ("dgcnn", DGCNNModel),
    "GAT": ("gat", GATModel),
    "Transolver": ("transolver", TransolverModel),
}
CLASS_BY_NAME: dict[str, type[FieldModel]] = {c.__name__: c for _, c in BASELINES.values()}


# Extended benchmark models (neural operators, transformers, mesh-GNNs) register themselves here.
from . import baselines_ext as _ext  # noqa: E402

BASELINES.update(_ext.EXT_BASELINES)
CLASS_BY_NAME.update({c.__name__: c for _, c in _ext.EXT_BASELINES.values()})
