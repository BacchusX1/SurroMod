"""AhmedML-specific report parts: per-case surface figures and the scalar (Cd / Cl) section."""
from __future__ import annotations

import base64
import html
import io
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def render_case_figure(model, chunk, stats, device: str, dark: bool = True, quantity: str = "p") -> bytes:
    """PNG: side view (x–z) of ground truth | prediction | |error| for one surface/volume case."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from src.backend.finite_graph import ahmed, core

    model.to(device).eval()
    st = stats.to(device)
    ct = core.load_chunk(chunk, device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        out = core._forward_chunk(model, ct, st)
    pred = core.denormalise_residuals(out.float(), st).cpu().numpy()
    true = ct.targets.cpu().numpy()
    pos = ct.pos.cpu().numpy()
    if quantity == "p":
        a, b = pred[1, :, 0], true[1, :, 0]
        name = "pressure p"
    else:
        a, b = np.linalg.norm(pred[0], axis=1), np.linalg.norm(true[0], axis=1)
        name = "|wss|" if ahmed.domain_of(chunk.path) == "surface" else "|u|"
    err = np.abs(a - b)
    if ahmed.domain_of(chunk.path) == "volume":                       # a thin slab around the symmetry plane
        sel = np.abs(pos[:, 1]) < np.percentile(np.abs(pos[:, 1]), 5)
    else:
        sel = np.ones(len(pos), bool)
    fg, bg = ("#e6edf3", "#0d1117") if dark else ("#1f2328", "#ffffff")
    vmin, vmax = np.percentile(b[sel], [2, 98])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.1), facecolor=bg)
    for ax, val, ttl, vm, vx, cmap in (
        (axes[0], b, f"ground truth · {name}", vmin, vmax, "turbo"),
        (axes[1], a, f"prediction · {name}", vmin, vmax, "turbo"),
        (axes[2], err, "|error|", 0.0, max(float(np.percentile(err[sel], 98)), 1e-9), "magma"),
    ):
        o = np.argsort(pos[sel][:, 1])                                # far side first
        im = ax.scatter(pos[sel][o, 0], pos[sel][o, 2], c=val[sel][o], s=0.6, cmap=cmap, vmin=vm, vmax=vx, rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(ttl, color=fg, fontsize=9)
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg, labelsize=7)
        for s in ax.spines.values():
            s.set_color(fg)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(colors=fg, labelsize=7)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, facecolor=bg)
    plt.close(fig)
    return buf.getvalue()


def figure_html(png: bytes, label: str) -> str:
    return f'<img alt="{html.escape(label)}" src="data:image/png;base64,{base64.b64encode(png).decode()}">'


def classical_scalar_baselines(inputs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Cd / Cl from the 9 geometry parameters alone (Ridge, GP, gradient boosting, kNN) on the same split."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    from sklearn.linear_model import RidgeCV
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.backend.finite_graph import ahmed

    chunks = list(inputs["train_chunks"]) + list(inputs["val_chunks"])
    test = list(inputs["test_chunks"])
    sc = ahmed.load_scalars(Path(test[0].path).parent)
    run = lambda c: ahmed.run_of(c.path)
    Xtr = np.array([sc[run(c)]["geo"] for c in chunks])
    Xte = np.array([sc[run(c)]["geo"] for c in test])
    makers = {
        "Ridge (geometry→Cd/Cl)": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "GP-RBF (geometry→Cd/Cl)": lambda: make_pipeline(StandardScaler(), GaussianProcessRegressor(
            RBF(np.ones(Xtr.shape[1])) + WhiteKernel(1e-3), normalize_y=True, n_restarts_optimizer=2, random_state=0)),
        "GradBoost (geometry→Cd/Cl)": lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0),
        "kNN-5 (geometry→Cd/Cl)": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(5, weights="distance")),
    }
    out: dict[str, dict[str, Any]] = {}
    for name, mk in makers.items():
        row: dict[str, Any] = {}
        for q in ("cd", "cl"):
            ytr = np.array([sc[run(c)][q] for c in chunks])
            yte = np.array([sc[run(c)][q] for c in test])
            try:
                p = mk().fit(Xtr, ytr).predict(Xte)
            except Exception:
                logger.exception("classical baseline %s failed", name)
                continue
            row[q] = _scalar_stats(yte, p)
        if row:
            out[name] = row
    return out


def _scalar_stats(t: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    ss = float(((t - t.mean()) ** 2).sum())
    ra, rb = np.argsort(np.argsort(t)).astype(float), np.argsort(np.argsort(p)).astype(float)
    return {
        "mae": float(np.mean(np.abs(p - t))), "rel_err": float(np.mean(np.abs(p - t) / (np.abs(t) + 1e-3))),
        "r2": float(1 - ((p - t) ** 2).sum() / ss) if ss > 0 else float("nan"),
        "spearman": float(np.corrcoef(ra, rb)[0, 1]) if len(t) > 2 else float("nan"),
        "true": t.tolist(), "pred": p.tolist(),
    }
