"""
Detailed forecast diagnostics shared by every 3D-field regressor.

``evaluate_detailed`` is a drop-in for :func:`core.evaluate` (identical headline
metrics: mean over chunks of mse / mae / rel_l2) that additionally returns a
JSON-safe diagnostics dict with, per chunk and aggregated:

* ``rel_l2`` / ``mae`` / ``mse`` and the same for the **persistence baseline**
  (``v(t4)`` repeated for all 5 forecast steps, no-slip applied) → ``skill`` =
  1 − rel_l2 / rel_l2_persistence. skill ≤ 0 means the model did not learn
  anything beyond copying the last frame.
* error per forecast step (horizon), per velocity component, per wall-distance
  band (near-wall … far-field),
* physical consistency: kinetic-energy ratio, signed magnitude bias, RMS
  divergence and mean vorticity magnitude relative to ground truth,
* the 95th percentile of the point-wise error.

The results are stored next to the checkpoint by :mod:`run_summary` so the
validator / explorers / benchmark report never have to re-run the model.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import torch

from . import core

logger = logging.getLogger(__name__)

WALL_BAND_Q = (0.0, 0.05, 0.2, 0.5, 1.0)        # per-chunk wall-distance quantiles
WALL_BAND_LABELS = ["0–5 %", "5–20 %", "20–50 %", "50–100 %"]


def _f(x: Any) -> float:
    v = float(x)
    return v if math.isfinite(v) else float("nan")


def _chunk_diagnostics(
    v_pred: torch.Tensor, v_true: torch.Tensor, ct: "core.ChunkTensors",
) -> dict[str, Any]:
    eps = 1e-12
    mask = ct.airfoil_mask
    fluid = ~mask
    err = v_pred - v_true
    e2, t2 = err ** 2, v_true ** 2

    pers = ct.v_t4.unsqueeze(0).expand_as(v_true).clone()
    pers[:, mask, :] = 0.0
    perr = pers - v_true
    pe2 = perr ** 2

    mse, mae = e2.mean(), err.abs().mean()
    rel = torch.sqrt(mse / (t2.mean() + eps))
    pmse = pe2.mean()
    prel = torch.sqrt(pmse / (t2.mean() + eps))

    step_den = t2.mean(dim=(1, 2)) + eps
    rel_step = torch.sqrt(e2.mean(dim=(1, 2)) / step_den)
    pers_step = torch.sqrt(pe2.mean(dim=(1, 2)) / step_den)
    rel_comp = torch.sqrt(e2.mean(dim=(0, 1)) / (t2.mean(dim=(0, 1)) + eps))

    # wall-distance bands (fluid points only, per-chunk quantile edges)
    wd = ct.features[:, core.WALL_DIST_CH][fluid]
    edges = torch.quantile(wd.float(), torch.tensor(WALL_BAND_Q, device=wd.device))
    e2f, t2f = e2.sum(dim=(0, 2))[fluid], t2.sum(dim=(0, 2))[fluid]
    band_rel: list[float] = []
    for b in range(len(WALL_BAND_Q) - 1):
        sel = (wd >= edges[b]) & ((wd <= edges[b + 1]) if b == len(WALL_BAND_Q) - 2 else (wd < edges[b + 1]))
        band_rel.append(_f(torch.sqrt(e2f[sel].sum() / (t2f[sel].sum() + eps))) if sel.any() else float("nan"))

    speed_p, speed_t = v_pred.norm(dim=-1), v_true.norm(dim=-1)
    ke_ratio = (speed_p ** 2).mean() / ((speed_t ** 2).mean() + eps)
    bias = (speed_p - speed_t)[:, fluid].mean() / (speed_t[:, fluid].mean() + eps)
    pt_err = err.norm(dim=-1)[:, fluid]
    p95 = torch.quantile(pt_err.flatten()[:: max(pt_err.numel() // 1_000_000, 1)].float(), 0.95) \
        / (speed_t[:, fluid].pow(2).mean().sqrt() + eps)

    out: dict[str, Any] = {
        "rel_l2": _f(rel), "mae": _f(mae), "mse": _f(mse),
        "pers_rel_l2": _f(prel), "pers_mae": _f(perr.abs().mean()), "pers_mse": _f(pmse),
        "skill": _f(1.0 - rel / (prel + eps)),
        "rel_step": [_f(x) for x in rel_step], "pers_step": [_f(x) for x in pers_step],
        "rel_comp": [_f(x) for x in rel_comp],
        "wall_band": band_rel,
        "ke_ratio": _f(ke_ratio), "mag_bias": _f(bias), "err_p95": _f(p95),
    }
    try:
        V = ct.v_t4.abs().max().clamp(min=1e-3)
        L = (ct.pos.max(0).values - ct.pos.min(0).values).max().clamp(min=1e-3)
        scale = V / L
        fm = fluid.float()
        dp = core.divergence_series(v_pred.float(), ct.pos, ct.nbrs)
        dt = core.divergence_series(v_true.float(), ct.pos, ct.nbrs)
        rms = lambda d: torch.sqrt(((d / scale) ** 2 * fm).sum() / fm.sum().clamp(min=1.0) / d.shape[0])
        out["div_pred"], out["div_true"] = _f(rms(dp)), _f(rms(dt))
        wp = core.vorticity_series(v_pred[-1:].float(), ct.pos, ct.nbrs).norm(dim=-1)
        wt = core.vorticity_series(v_true[-1:].float(), ct.pos, ct.nbrs).norm(dim=-1)
        out["vort_ratio"] = _f((wp * fm).sum() / ((wt * fm).sum() + eps))
    except Exception:  # physics diagnostics are optional
        logger.debug("physics diagnostics failed", exc_info=True)
    return out


@torch.no_grad()
def evaluate_detailed(
    model: torch.nn.Module,
    chunks: list["core.ChunkRef"],
    stats: "core.Stats",
    device: torch.device | str,
    amp: bool = False,
    log_every: int = 20,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Headline metrics (as :func:`core.evaluate`) + the diagnostics dict."""
    from . import ahmed
    if chunks and ahmed.is_ahmed(chunks[0].path):
        from .ahmed_diagnostics import evaluate as _ahmed_eval
        return _ahmed_eval(model, chunks, stats, device, amp=amp, log_every=log_every)
    device = torch.device(device)
    model.eval()
    stats = stats.to(device)
    use_amp = amp and device.type == "cuda"
    per_chunk: list[dict[str, Any]] = []
    for i, (c, ct) in enumerate(core.iter_chunks(chunks, device)):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out_norm = core._forward_chunk(model, ct, stats)
        residuals = core.denormalise_residuals(out_norm.float(), stats)
        v_pred = core.aggregate_predictions(residuals, ct.v_t4, ct.airfoil_mask)
        v_true = ct.targets + ct.v_t4.unsqueeze(0)
        v_true = v_true.clone()
        v_true[:, ct.airfoil_mask, :] = 0.0
        d = _chunk_diagnostics(v_pred, v_true, ct)
        d.update(name=c.path.stem, sim=c.sim, geom=str(c.sim).split("_")[0], chunk=int(c.chunk))
        per_chunk.append(d)
        if log_every and (i + 1) % log_every == 0:
            logger.info("  evaluated %d/%d chunks", i + 1, len(chunks))
    return summarise(per_chunk)


def summarise(per_chunk: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, Any]]:
    n = max(len(per_chunk), 1)

    def mean(key: str) -> float:
        vals = [d[key] for d in per_chunk if key in d and d[key] is not None and math.isfinite(d[key])]
        return float(np.mean(vals)) if vals else float("nan")

    def mean_vec(key: str) -> list[float]:
        arr = np.array([d[key] for d in per_chunk], dtype=float)
        return [float(x) for x in np.nanmean(arr, axis=0)] if len(arr) else []

    metrics = {k: mean(k) for k in ("mse", "mae", "rel_l2")}
    by_geom: dict[str, list[float]] = {}
    for d in per_chunk:
        by_geom.setdefault(d["geom"], []).append(d["rel_l2"])
    rl = np.array([d["rel_l2"] for d in per_chunk], dtype=float)
    diag = {
        "n_chunks": len(per_chunk),
        "mean": {k: mean(k) for k in (
            "rel_l2", "mae", "mse", "pers_rel_l2", "pers_mae", "pers_mse", "skill", "ke_ratio",
            "mag_bias", "err_p95", "div_pred", "div_true", "vort_ratio")},
        "median_rel_l2": float(np.nanmedian(rl)) if len(rl) else float("nan"),
        "p90_rel_l2": float(np.nanpercentile(rl, 90)) if len(rl) else float("nan"),
        "max_rel_l2": float(np.nanmax(rl)) if len(rl) else float("nan"),
        "std_rel_l2": float(np.nanstd(rl)) if len(rl) else float("nan"),
        "horizon": {"rel_l2": mean_vec("rel_step"), "persistence": mean_vec("pers_step")},
        "component": {"labels": ["vx", "vy", "vz"], "rel_l2": mean_vec("rel_comp")},
        "wall_band": {"labels": WALL_BAND_LABELS, "rel_l2": mean_vec("wall_band")},
        "by_geometry": {g: {"rel_l2": float(np.mean(v)), "n": len(v)} for g, v in sorted(by_geom.items())},
        "per_chunk": per_chunk,
    }
    return metrics, diag
