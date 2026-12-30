"""Diagnostics for the steady AhmedML tasks (see :mod:`ahmed`).

Same return contract as :func:`diagnostics.evaluate_detailed` so run summaries, the validator,
explorers and the benchmark report keep working. Differences:

* baseline ("persistence" slot) = the training-mean field, i.e. a model output of exactly 0 in
  normalised units; ``skill = 1 - rel_l2 / rel_l2_baseline``,
* ``horizon`` -> the two predicted *fields* (``wss``/``u`` and ``p``) instead of 5 time steps,
* ``component`` -> x/y/z of the vector field,
* ``wall_band`` -> four bands along the flow axis (surface: front → rear) or wall distance (volume),
* surface cases additionally report integrated Cd / Cl vs. the CFD reference, and the summary
  carries ``scalars`` (MAE, R², Spearman, rel. error of Cd / Cl).
"""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import torch

from . import ahmed, core

logger = logging.getLogger(__name__)
BAND_Q = (0.0, 0.25, 0.5, 0.75, 1.0)


def _f(x: Any) -> float:
    v = float(x)
    return v if math.isfinite(v) else float("nan")


def _rel(err: torch.Tensor, ref: torch.Tensor) -> float:
    return _f(torch.sqrt((err ** 2).mean() / ((ref ** 2).mean() + 1e-12)))


def _bands(coord: torch.Tensor, e2: torch.Tensor, t2: torch.Tensor) -> list[float]:
    edges = torch.quantile(coord.float(), torch.tensor(BAND_Q, device=coord.device))
    out = []
    for b in range(4):
        sel = (coord >= edges[b]) & ((coord <= edges[b + 1]) if b == 3 else (coord < edges[b + 1]))
        out.append(_f(torch.sqrt(e2[sel].sum() / (t2[sel].sum() + 1e-12))) if sel.any() else float("nan"))
    return out


def chunk_diagnostics(pred: torch.Tensor, true: torch.Tensor, ct: "core.ChunkTensors",
                      domain: str) -> dict[str, Any]:
    eps = 1e-12
    err = pred - true
    mse, mae = (err ** 2).mean(), err.abs().mean()
    rel = torch.sqrt(mse / ((true ** 2).mean() + eps))
    vec_err, vec_true = err[0], true[0]                      # (N, 3)
    p_err, p_true = err[1, :, 0], true[1, :, 0]              # (N,)
    rel_head = [_rel(vec_err, vec_true), _rel(p_err, p_true)]
    # the 4 active channels (3 vector comps + p): sums for the constant-field baseline
    act_t = torch.cat([vec_true, p_true[:, None]], 1)        # (N, 4)
    act_e = torch.cat([vec_err, p_err[:, None]], 1)
    m_t = act_t.mean(0)
    ms_t = (act_t ** 2).mean(0)
    mse_act = (act_e ** 2).mean(0)
    rel_comp = [_rel(vec_err[:, i], vec_true[:, i]) for i in range(3)]
    coord = ct.pos[:, 0] if domain == "surface" else ct.features[:, core.WALL_DIST_CH]
    e2 = (err ** 2).sum(dim=(0, 2))
    t2 = (true ** 2).sum(dim=(0, 2))
    band = _bands(coord, e2, t2)
    pt_err = err.norm(dim=-1).sum(0)
    p95 = torch.quantile(pt_err.flatten()[:: max(pt_err.numel() // 1_000_000, 1)].float(), 0.95) \
        / (true.pow(2).sum(dim=(0, 2)).mean().sqrt() + eps)
    # energy-like ratio of the predicted vs true vector field magnitude + signed bias
    ke = (pred[0] ** 2).mean() / ((true[0] ** 2).mean() + eps)
    bias = (pred[1, :, 0].mean() - true[1, :, 0].mean()) / (true[1, :, 0].abs().mean() + eps)
    return {
        "rel_l2": _f(rel), "mae": _f(mae), "mse": _f(mse),
        "rel_step": rel_head, "rel_comp": rel_comp, "wall_band": band,
        "_m": [float(x) for x in m_t.cpu()], "_ms": [float(x) for x in ms_t.cpu()],
        "_mse_act": [float(x) for x in mse_act.cpu()],
        "ke_ratio": _f(ke), "mag_bias": _f(bias), "err_p95": _f(p95),
        "rel_vec": rel_head[0], "rel_p": rel_head[1],
    }


def _finalise_baseline(per_chunk: list[dict[str, Any]]) -> None:
    """Constant-field baseline: every active channel predicted as its mean over all test cases."""
    m = np.array([d["_m"] for d in per_chunk])               # (n, 4)
    ms = np.array([d["_ms"] for d in per_chunk])
    c = m.mean(0)                                            # (4,) global mean per channel
    base_mse = ms - 2 * c * m + c ** 2                       # per case, per channel
    for d, bm, mt in zip(per_chunk, base_mse, ms):
        act_rel = math.sqrt(sum(d["_mse_act"]) / (sum(mt) + 1e-12))
        base_rel = math.sqrt(float(bm.sum()) / (float(mt.sum()) + 1e-12))
        d["act_rel_l2"] = act_rel
        d["pers_rel_l2"] = base_rel
        d["pers_mse"] = float(bm.mean())
        d["pers_mae"] = float("nan")
        d["skill"] = 1.0 - act_rel / (base_rel + 1e-12)
        vec_b = math.sqrt(float(bm[:3].sum()) / (float(mt[:3].sum()) + 1e-12))
        p_b = math.sqrt(float(bm[3]) / (float(mt[3]) + 1e-12))
        d["pers_step"] = [vec_b, p_b]
        for k in ("_m", "_ms", "_mse_act"):
            d.pop(k, None)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def scalar_summary(per_chunk: list[dict[str, Any]]) -> dict[str, Any] | None:
    rows = [d for d in per_chunk if d.get("cd_true") is not None]
    if not rows:
        return None
    out: dict[str, Any] = {"n": len(rows)}
    for q in ("cd", "cl"):
        t = np.array([d[f"{q}_true"] for d in rows], float)
        p = np.array([d[f"{q}_pred"] for d in rows], float)
        ss = float(((t - t.mean()) ** 2).sum())
        out[q] = {
            "mae": float(np.mean(np.abs(p - t))),
            "rel_err": float(np.mean(np.abs(p - t) / (np.abs(t) + 1e-3))),
            "r2": float(1 - ((p - t) ** 2).sum() / ss) if ss > 0 else float("nan"),
            "spearman": _spearman(t, p),
            "true": t.tolist(), "pred": p.tolist(),
        }
    return out


@torch.no_grad()
def evaluate(model, chunks, stats, device, amp: bool = False, log_every: int = 20):
    from .diagnostics import WALL_BAND_LABELS, summarise  # noqa: F401  (shared aggregation)
    device = torch.device(device)
    model.eval()
    stats = stats.to(device)
    use_amp = amp and device.type == "cuda"
    domain = ahmed.domain_of(chunks[0].path)
    per_chunk: list[dict[str, Any]] = []
    for i, (c, ct) in enumerate(core.iter_chunks(chunks, device)):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out_norm = core._forward_chunk(model, ct, stats)
        pred = core.denormalise_residuals(out_norm.float(), stats)
        true = ct.targets
        d = chunk_diagnostics(pred, true, ct, domain)
        d.update(name=c.path.stem, sim=c.sim, geom=c.geometry, chunk=int(c.chunk))
        if domain == "surface":
            try:
                raw = np.load(c.path)
                sc = ahmed.load_scalars(c.path.parent)[ahmed.run_of(c.path)]
                dec = ahmed.decode_fields(pred.cpu().numpy(), "surface")
                cd, cl = ahmed.integrate_forces(raw, dec["p"], dec["vec"])
                d.update(cd_pred=cd, cl_pred=cl, cd_true=sc["cd"], cl_true=sc["cl"])
            except Exception:
                logger.debug("scalar integration failed", exc_info=True)
        per_chunk.append(d)
        if log_every and (i + 1) % log_every == 0:
            logger.info("  evaluated %d/%d cases", i + 1, len(chunks))
    _finalise_baseline(per_chunk)
    metrics, diag = summarise(per_chunk)
    diag["task"] = f"ahmed-{domain}"
    diag["horizon"] = {"rel_l2": diag["horizon"]["rel_l2"][:2], "persistence": diag["horizon"]["persistence"][:2],
                       "labels": ["wss" if domain == "surface" else "u", "p"]}
    diag["component"] = {"labels": ["x", "y", "z"], "rel_l2": diag["component"]["rel_l2"]}
    diag["wall_band"] = {
        "labels": ["front 0–25 %", "25–50 %", "50–75 %", "rear 75–100 %"] if domain == "surface"
        else ["0–25 %", "25–50 %", "50–75 %", "75–100 %"],
        "rel_l2": diag["wall_band"]["rel_l2"],
    }
    diag["by_field"] = {"vec": float(np.nanmean([d["rel_vec"] for d in per_chunk])),
                        "p": float(np.nanmean([d["rel_p"] for d in per_chunk]))}
    sc = scalar_summary(per_chunk)
    if sc:
        diag["scalars"] = sc
    return metrics, diag
