"""Additional benchmark models: neural operators, transformers and mesh-GNNs.

Same interface as :mod:`baselines` (``forward_subset(features, pos, idx, nbrs)`` → ``(5, M, 3)``),
pure PyTorch, sized for an 8 GB GPU.

==============  ===============================================================================
``GINOModel``       point MLP encoder → voxel latent grid → FNO → trilinear decode (Geo-/GINO-style)
``UFNO3DModel``     FNO whose last layers add a small U-Net branch (U-FNO)
``AFNO3DModel``     Adaptive Fourier Neural Operator: per-frequency block MLP + soft-shrinkage
``DeepONetModel``   branch net on a pooled point set × trunk net on the query point
``PTv3Model``       Point-Transformer-v3 style: Morton-curve serialisation, patch attention, shifts
``GNOTModel``       normalised linear cross-attention + gated 2-expert FFN
``GalerkinModel``   softmax-free Galerkin attention (``Q (KᵀV) / N``, layer-normed K, V)
``UPTModel``        supernode pooling → latent transformer → cross-attention decoder (UPT/AB-UPT)
``MeshGraphNetModel`` encode-process-decode with edge latents on a patch kNN graph
``BSMSGNNModel``    multiscale (bi-stride-like) GNN: fine → coarse → coarser message passing, unpool
==============  ===============================================================================

The two graph models are trained on spatially contiguous *blocks* of the point cloud (Morton
order) and evaluated block by block, so memory is independent of the chunk size.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import (
    AIRFOIL_CH, FNO3D, N_HEADS_OUT, N_IN, FieldModel, UNet3D, _batched, _capture, _ConvBlock,
    _SpectralConv3d, _to_heads, _VoxelModel,
)

OUT = N_HEADS_OUT * 3


def _mlp(i: int, h: int, o: int, depth: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(i, h), nn.GELU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(h, h), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(h, o))


# ---------------------------------------------------------------------------
# Neural operators on a latent voxel grid
# ---------------------------------------------------------------------------

class _GridOperator(FieldModel):
    """Learned point encoder → differentiable voxelisation → grid trunk → trilinear read-out."""

    def __init__(self, trunk: nn.Module, in_ch: int, enc: int, grid: int, hidden: int, dropout: float):
        super().__init__()
        self.grid, self.trunk = grid, trunk
        self.pre = _mlp(in_ch, enc, enc)
        self.head = nn.Sequential(
            nn.Linear(trunk.out_ch + in_ch, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, OUT),
        )

    def forward_subset(self, features, pos, idx, nbrs=None):
        G = self.grid
        lo, hi = pos.min(0).values, pos.max(0).values
        p = ((pos - lo) / (hi - lo).clamp(min=1e-6)).float()
        ij = (p * G).long().clamp(0, G - 1)
        flat = (ij[:, 2] * G + ij[:, 1]) * G + ij[:, 0]
        z = self.pre(features).float()                                       # gradients flow into the encoder
        acc = torch.zeros(G ** 3, z.shape[1], device=z.device).index_add(0, flat, z)
        cnt = torch.zeros(G ** 3, device=z.device).index_add(0, flat, torch.ones_like(flat, dtype=torch.float32))
        grid = torch.cat([acc / cnt.clamp(min=1).unsqueeze(1), (cnt > 0).float().unsqueeze(1)], 1)
        ctx = self.trunk(grid.t().reshape(1, -1, G, G, G)).float()
        sel = p if idx is None else p[idx]
        x = features if idx is None else features[idx]

        def run(pair):
            samp = F.grid_sample(ctx, (pair[:, :3] * 2 - 1).view(1, 1, 1, -1, 3),
                                 mode="bilinear", padding_mode="border", align_corners=False)
            return self.head(torch.cat([samp.view(ctx.shape[1], -1).t().to(pair.dtype), pair[:, 3:]], -1))

        return _to_heads(_batched(run, torch.cat([sel.to(x.dtype), x], -1)))


class GINOModel(_GridOperator):
    def __init__(self, in_ch: int = N_IN, grid: int = 32, enc: int = 32, width: int = 24,
                 modes: int = 8, layers: int = 4, hidden: int = 128, dropout: float = 0.0):
        assert modes <= grid // 2
        cfg = _capture(locals())
        super().__init__(FNO3D(enc + 1, width, modes, layers), in_ch, enc, grid, hidden, dropout)
        self._config = cfg


class _UFNOTrunk(nn.Module):
    def __init__(self, in_ch: int, width: int, modes: int, layers: int, unet_layers: int = 2):
        super().__init__()
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.spec = nn.ModuleList(_SpectralConv3d(width, modes) for _ in range(layers))
        self.skip = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(layers))
        self.unet = nn.ModuleDict({str(i): _SmallU(width) for i in range(layers - unet_layers, layers)})
        self.out_ch = width

    def forward(self, x):
        x = self.lift(x)
        for i, (spec, skip) in enumerate(zip(self.spec, self.skip)):
            y = spec(x) + skip(x)
            if str(i) in self.unet:
                y = y + self.unet[str(i)](x)
            x = F.gelu(y)
        return x


class _SmallU(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.down, self.up = _ConvBlock(ch, ch), _ConvBlock(2 * ch, ch)

    def forward(self, x):
        d = self.down(F.max_pool3d(x, 2))
        d = F.interpolate(d, size=x.shape[-3:], mode="trilinear", align_corners=False)
        return self.up(torch.cat([d, x], 1))


class UFNO3DModel(_GridOperator):
    def __init__(self, in_ch: int = N_IN, grid: int = 32, enc: int = 32, width: int = 24,
                 modes: int = 8, layers: int = 4, hidden: int = 128, dropout: float = 0.0):
        assert modes <= grid // 2 and grid % 2 == 0
        cfg = _capture(locals())
        super().__init__(_UFNOTrunk(enc + 1, width, modes, layers), in_ch, enc, grid, hidden, dropout)
        self._config = cfg


class _AFNOBlock(nn.Module):
    def __init__(self, ch: int, blocks: int, lam: float = 0.01):
        super().__init__()
        self.norm = _gn_(ch)
        self.mix1 = nn.Conv3d(2 * ch, 2 * ch, 1, groups=blocks)
        self.mix2 = nn.Conv3d(2 * ch, 2 * ch, 1, groups=blocks)
        self.lam = lam
        self.ffn = nn.Sequential(nn.Conv3d(ch, 2 * ch, 1), nn.GELU(), nn.Conv3d(2 * ch, ch, 1))
        self.norm2 = _gn_(ch)

    def forward(self, x):
        B, C, D, H, W = x.shape
        xn = self.norm(x)
        with torch.autocast(device_type="cuda", enabled=False):
            xf = torch.fft.rfftn(xn.float(), dim=(-3, -2, -1), norm="ortho")
            z = torch.cat([xf.real, xf.imag], 1)
            z = self.mix2(F.gelu(self.mix1(z)))
            z = F.softshrink(z, self.lam)
            xf = torch.complex(z[:, :C], z[:, C:])
            y = torch.fft.irfftn(xf, s=(D, H, W), dim=(-3, -2, -1), norm="ortho")
        x = x + y
        return x + self.ffn(self.norm2(x))


def _gn_(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class _AFNOTrunk(nn.Module):
    def __init__(self, in_ch: int, width: int, layers: int, blocks: int):
        super().__init__()
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.blocks = nn.ModuleList(_AFNOBlock(width, blocks) for _ in range(layers))
        self.out_ch = width

    def forward(self, x):
        x = self.lift(x)
        for b in self.blocks:
            x = b(x)
        return x


class AFNO3DModel(_GridOperator):
    def __init__(self, in_ch: int = N_IN, grid: int = 32, enc: int = 32, width: int = 32,
                 layers: int = 4, blocks: int = 4, hidden: int = 128, dropout: float = 0.0):
        assert width % blocks == 0
        cfg = _capture(locals())
        super().__init__(_AFNOTrunk(enc + 1, width, layers, blocks), in_ch, enc, grid, hidden, dropout)
        self._config = cfg


class DeepONetModel(FieldModel):
    """``out_o(x) = Σ_k b_{o,k}(case) · t_k(x) + c_o`` – branch on a pooled point set, trunk on the query."""

    def __init__(self, in_ch: int = N_IN, basis: int = 64, hidden: int = 128, n_branch: int = 4096,
                 dropout: float = 0.0):
        super().__init__()
        self._config = _capture(locals())
        self.basis, self.n_branch = basis, n_branch
        self.enc = nn.Sequential(nn.Linear(in_ch, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.branch = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(2 * hidden, OUT * basis))
        self.trunk = nn.Sequential(nn.Linear(in_ch, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, basis))
        self.bias = nn.Parameter(torch.zeros(OUT))

    def forward_subset(self, features, pos, idx, nbrs=None):
        if idx is None:
            gen = torch.Generator().manual_seed(0)
            pick = torch.randperm(features.shape[0], generator=gen)[: self.n_branch].to(features.device)
            ctx = features[pick]
        else:
            ctx = features[idx]
        e = self.enc(ctx)
        b = self.branch(torch.cat([e.max(0).values, e.mean(0)], -1)).view(OUT, self.basis)
        x = features if idx is None else features[idx]
        return _to_heads(_batched(lambda xb: self.trunk(xb) @ b.t().to(xb.dtype) + self.bias.to(xb.dtype), x))


# ---------------------------------------------------------------------------
# Transformers
# ---------------------------------------------------------------------------

def _morton(p01: torch.Tensor, bits: int = 10) -> torch.Tensor:
    """Z-order code of points in [0, 1]^3 (int64)."""
    q = (p01.clamp(0, 1 - 1e-6) * (1 << bits)).long()
    code = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)
    for b in range(bits):
        for a in range(3):
            code |= ((q[:, a] >> b) & 1) << (3 * b + a)
    return code


def _unit(pos: torch.Tensor) -> torch.Tensor:
    lo, hi = pos.min(0).values, pos.max(0).values
    return ((pos - lo) / (hi - lo).clamp(min=1e-6)).float()


class _PatchBlock(nn.Module):
    def __init__(self, h: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.qkv, self.proj = nn.Linear(h, 3 * h), nn.Linear(h, h)
        self.mlp = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * h, h))

    def forward(self, x):                                      # (P_count, P, H)
        B, P, H = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, P, 3, self.heads, H // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, P, H)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


class PTv3Model(FieldModel):
    def __init__(self, in_ch: int = N_IN, hidden: int = 96, layers: int = 4, heads: int = 4,
                 patch: int = 256, dropout: float = 0.0):
        super().__init__()
        self._config = _capture(locals())
        self.patch = patch
        self.enc = nn.Sequential(nn.Linear(in_ch + 3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(_PatchBlock(hidden, heads, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, OUT))

    def _run(self, x: torch.Tensor, p01: torch.Tensor) -> torch.Tensor:
        M, P = x.shape[0], self.patch
        order = torch.argsort(_morton(p01))
        h = self.enc(torch.cat([x, p01.to(x.dtype)], -1))[order]
        pad = (-M) % P
        if pad:
            h = torch.cat([h, h[:pad]], 0)
        for i, blk in enumerate(self.blocks):
            if i % 2 == 1:                                      # shifted patches: neighbours across borders talk
                h = torch.roll(h, P // 2, 0)
            h = blk(h.view(-1, P, h.shape[-1])).reshape(-1, h.shape[-1])
            if i % 2 == 1:
                h = torch.roll(h, -P // 2, 0)
        out = self.head(h[:M])
        res = torch.empty_like(out)
        res[order] = out
        return res

    def forward_subset(self, features, pos, idx, nbrs=None):
        x = features if idx is None else features[idx]
        p01 = _unit(pos) if idx is None else _unit(pos)[idx]
        return _to_heads(self._run(x, p01))


class _LinAttn(nn.Module):
    """GNOT-style normalised linear attention: softmax over features for q, over points for k."""

    def __init__(self, h: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, h)

    def forward(self, x):                                      # (N, H)
        N, H = x.shape
        d = H // self.heads
        q = self.q(x).view(N, self.heads, d).softmax(-1)
        k = self.k(x).view(N, self.heads, d).softmax(0)
        v = self.v(x).view(N, self.heads, d)
        ctx = torch.einsum("nhd,nhe->hde", k, v)
        out = torch.einsum("nhd,hde->nhe", q, ctx) / (q * k.sum(0, keepdim=True)).sum(-1, keepdim=True).clamp(min=1e-6)
        return self.o(out.reshape(N, H))


class _GNOTBlock(nn.Module):
    def __init__(self, h: int, heads: int, experts: int, dropout: float):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.attn = _LinAttn(h, heads)
        self.gate = nn.Linear(3, experts)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * h, h))
                                     for _ in range(experts))

    def forward(self, x, p01):
        x = x + self.attn(self.n1(x))
        g = self.gate(p01.to(x.dtype)).softmax(-1)
        y = self.n2(x)
        return x + sum(g[:, e:e + 1] * ex(y) for e, ex in enumerate(self.experts))


class GNOTModel(FieldModel):
    def __init__(self, in_ch: int = N_IN, hidden: int = 96, layers: int = 4, heads: int = 4,
                 experts: int = 2, dropout: float = 0.0):
        super().__init__()
        self._config = _capture(locals())
        self.enc = nn.Sequential(nn.Linear(in_ch + 3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(_GNOTBlock(hidden, heads, experts, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, OUT))

    def forward_subset(self, features, pos, idx, nbrs=None):
        p01 = _unit(pos)
        x, p = (features, p01) if idx is None else (features[idx], p01[idx])
        h = self.enc(torch.cat([x, p.to(x.dtype)], -1))
        for blk in self.blocks:
            h = blk(h, p)
        return _to_heads(self.head(h))


class _GalerkinAttn(nn.Module):
    def __init__(self, h: int, heads: int):
        super().__init__()
        self.heads, self.d = heads, h // heads
        self.q, self.k, self.v, self.o = nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, h)
        self.kn = nn.LayerNorm(self.d)
        self.vn = nn.LayerNorm(self.d)

    def forward(self, x):
        N, H = x.shape
        q = self.q(x).view(N, self.heads, self.d)
        k = self.kn(self.k(x).view(N, self.heads, self.d))
        v = self.vn(self.v(x).view(N, self.heads, self.d))
        ctx = torch.einsum("nhd,nhe->hde", k, v) / N
        return self.o(torch.einsum("nhd,hde->nhe", q, ctx).reshape(N, H))


class GalerkinModel(FieldModel):
    def __init__(self, in_ch: int = N_IN, hidden: int = 96, layers: int = 4, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self._config = _capture(locals())
        self.enc = nn.Sequential(nn.Linear(in_ch, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.attn = nn.ModuleList(_GalerkinAttn(hidden, heads) for _ in range(layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Dropout(dropout),
                                               nn.Linear(2 * hidden, hidden)) for _ in range(layers))
        self.n1 = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.n2 = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, OUT))

    def forward_subset(self, features, pos, idx, nbrs=None):
        h = self.enc(features if idx is None else features[idx])
        for a, m, n1, n2 in zip(self.attn, self.mlp, self.n1, self.n2):
            h = h + a(n1(h))
            h = h + m(n2(h))
        return _to_heads(self.head(h))


class UPTModel(FieldModel):
    """Universal-Physics-Transformer style: supernodes → latent transformer → cross-attention decoder."""

    def __init__(self, in_ch: int = N_IN, hidden: int = 96, supernodes: int = 256, k: int = 32,
                 layers: int = 4, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self._config = _capture(locals())
        self.M, self.K, self.heads = supernodes, k, heads
        self.enc = nn.Sequential(nn.Linear(in_ch + 3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.msg = nn.Sequential(nn.Linear(hidden + 3, hidden), nn.GELU())
        self.latent = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True, norm_first=True), layers)
        self.q = nn.Linear(hidden, hidden)
        self.kv = nn.Linear(hidden, 2 * hidden)
        self.dec = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, OUT))

    def _tokens(self, h, p, ref_n):
        gen = torch.Generator().manual_seed(0)
        pick = torch.randperm(p.shape[0], generator=gen)[: self.M].to(p.device)
        d = torch.cdist(p[pick].float(), p.float())                          # (M, N)
        nb = d.topk(min(self.K, p.shape[0]), largest=False).indices          # (M, K)
        rel = p[nb] - p[pick].unsqueeze(1)                                   # (M, K, 3)
        m = self.msg(torch.cat([h[nb], rel.to(h.dtype)], -1)).max(1).values  # (M, H)
        return self.latent(m.unsqueeze(0)).squeeze(0)

    def forward_subset(self, features, pos, idx, nbrs=None):
        p01 = _unit(pos)
        x, p = (features, p01) if idx is None else (features[idx], p01[idx])
        h = self.enc(torch.cat([x, p.to(x.dtype)], -1))
        tok = self._tokens(h, p, x.shape[0])
        k, v = self.kv(tok).chunk(2, -1)
        H, hd = tok.shape[-1], tok.shape[-1] // self.heads

        def dec(hb):
            q = self.q(hb).view(-1, self.heads, hd).transpose(0, 1)          # (h, B, d)
            a = F.scaled_dot_product_attention(q, k.view(-1, self.heads, hd).transpose(0, 1),
                                               v.view(-1, self.heads, hd).transpose(0, 1))
            return self.dec(hb + a.transpose(0, 1).reshape(-1, H))

        return _to_heads(_batched(dec, h))


# ---------------------------------------------------------------------------
# Mesh-GNNs on spatial blocks
# ---------------------------------------------------------------------------

class _BlockGraphModel(FieldModel):
    """Processes the point cloud in Morton-contiguous blocks (training: one random block)."""

    block = 8192

    def _blocks(self, pos: torch.Tensor):
        order = torch.argsort(_morton(_unit(pos)))
        return [order[i:i + self.block] for i in range(0, order.numel(), self.block)]

    def forward_sampled(self, features, pos, n_nodes, rng, nbrs=None, **_):
        order = torch.argsort(_morton(_unit(pos)))
        n = min(int(n_nodes) if n_nodes else self.block, order.numel())
        start = int(rng.integers(0, max(order.numel() - n, 0) + 1))
        idx = order[start:start + n]
        return self.forward_subset(features, pos, idx, nbrs), idx

    def forward_subset(self, features, pos, idx, nbrs=None):
        if idx is not None:
            return _to_heads(self._block(features[idx], pos[idx]))
        out = torch.zeros(features.shape[0], OUT, device=features.device, dtype=features.dtype)
        for b in self._blocks(pos):
            out[b] = self._block(features[b], pos[b]).to(out.dtype)
        return _to_heads(out)

    def _block(self, x, p):
        raise NotImplementedError


def _knn_edges(p: torch.Tensor, k: int):
    d = torch.cdist(p.float(), p.float())
    nb = d.topk(min(k + 1, p.shape[0]), largest=False).indices[:, 1:]       # (M, k)
    rel = p[nb] - p.unsqueeze(1)
    dist = rel.norm(dim=-1, keepdim=True)
    return nb, torch.cat([rel / dist.clamp(min=1e-9), dist / dist.mean().clamp(min=1e-9)], -1)


class _MGNLayer(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Linear(h, h), nn.LayerNorm(h))
        self.node = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, h), nn.LayerNorm(h))

    def forward(self, h, e, nb):                                           # h (M,H) e (M,K,H) nb (M,K)
        e = e + self.edge(torch.cat([h.unsqueeze(1).expand_as(e), h[nb], e], -1))
        return h + self.node(torch.cat([h, e.mean(1)], -1)), e


class MeshGraphNetModel(_BlockGraphModel):
    def __init__(self, in_ch: int = N_IN, hidden: int = 64, steps: int = 4, fanout: int = 6,
                 block: int = 4096, dropout: float = 0.0):
        super().__init__()
        self._config = _capture(locals())
        self.block, self.fanout = block, fanout
        self.enc = _mlp(in_ch, hidden, hidden)
        self.eenc = _mlp(4, hidden, hidden)
        self.layers = nn.ModuleList(_MGNLayer(hidden) for _ in range(steps))
        self.dec = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, OUT))

    def _block(self, x, p):
        nb, ef = _knn_edges(p, self.fanout)
        h, e = self.enc(x), self.eenc(ef.to(x.dtype))
        for layer in self.layers:
            h, e = layer(h, e, nb)
        return self.dec(h)


class BSMSGNNModel(_BlockGraphModel):
    """Multiscale GNN: ``levels`` of x``ratio`` pooling over Morton order, message passing at each."""

    def __init__(self, in_ch: int = N_IN, hidden: int = 64, levels: int = 3, ratio: int = 8,
                 fanout: int = 6, block: int = 4096, dropout: float = 0.0):
        super().__init__()
        self._config = _capture(locals())
        self.block, self.fanout, self.levels, self.ratio = block, fanout, levels, ratio
        self.enc = _mlp(in_ch, hidden, hidden)
        self.eenc = _mlp(4, hidden, hidden)
        self.down = nn.ModuleList(_MGNLayer(hidden) for _ in range(levels))
        self.up = nn.ModuleList(_MGNLayer(hidden) for _ in range(levels))
        self.fuse = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(levels))
        self.dec = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, OUT))

    def _mp(self, layer, h, p):
        nb, ef = _knn_edges(p, self.fanout)
        return layer(h, self.eenc(ef.to(h.dtype)), nb)[0]

    def _block(self, x, p):
        order = torch.argsort(_morton(_unit(p)))                            # contiguous → spatial clusters
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        h, p = self.enc(x)[order], p[order]
        hs, ps, groups = [], [], []
        for lvl in range(self.levels):
            h = self._mp(self.down[lvl], h, p)
            hs.append(h)
            ps.append(p)
            n = h.shape[0]
            g = torch.arange(n, device=h.device) // self.ratio
            groups.append(g)
            ng = int(g.max()) + 1
            cnt = torch.zeros(ng, device=h.device).index_add(0, g, torch.ones(n, device=h.device)).clamp(min=1)
            h = torch.zeros(ng, h.shape[1], device=h.device, dtype=h.dtype).index_add(0, g, h) / cnt.unsqueeze(1).to(h.dtype)
            p = torch.zeros(ng, 3, device=h.device, dtype=p.dtype).index_add(0, g, p) / cnt.unsqueeze(1).to(p.dtype)
        for lvl in reversed(range(self.levels)):
            h = self.fuse[lvl](torch.cat([hs[lvl], h[groups[lvl]]], -1))
            h = self._mp(self.up[lvl], h, ps[lvl])
        return self.dec(h)[inv]


EXT_BASELINES: dict[str, tuple[str, type[FieldModel]]] = {
    "GINO": ("gino", GINOModel),
    "UFNO3D": ("ufno3d", UFNO3DModel),
    "AFNO3D": ("afno3d", AFNO3DModel),
    "DeepONet": ("deeponet", DeepONetModel),
    "PTv3": ("ptv3", PTv3Model),
    "GNOT": ("gnot", GNOTModel),
    "Galerkin": ("galerkin", GalerkinModel),
    "UPT": ("upt", UPTModel),
    "MeshGraphNet": ("meshgraphnet", MeshGraphNetModel),
    "BSMSGNN": ("bsmsgnn", BSMSGNNModel),
}
