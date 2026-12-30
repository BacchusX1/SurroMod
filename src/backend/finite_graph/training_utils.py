"""Small helpers shared by the field regressors (kept out of the nodes)."""
from __future__ import annotations

import logging
from typing import Any

from . import core, diagnostics

logger = logging.getLogger(__name__)


def detailed_eval(model, chunks, stats, device, amp: bool = False):
    """``core.evaluate`` + diagnostics in one pass over the test chunks."""
    return diagnostics.evaluate_detailed(model, chunks, stats, device, amp=amp)


def history_extras(history: dict[str, Any]) -> dict[str, Any]:
    """JSON-friendly extra curves of ``core.train``'s history."""
    def col(rows, key):
        return [float(r[key]) if r and key in r and r[key] is not None else None for r in rows or []]
    return {
        "val_mse": col(history.get("val"), "mse"),
        "val_mae": col(history.get("val"), "mae"),
        "train_rel_l2": col(history.get("train_eval"), "rel_l2"),
        "lr": [float(x) for x in history.get("lr", [])],
        "epoch_seconds": [float(x) for x in history.get("epoch_seconds", [])],
        "grad_norm": [float(x) for x in history.get("grad_norm", [])],
        "elapsed_seconds": [float(x) for x in history.get("elapsed_seconds", [])],
        "stopped_by": history.get("stopped_by"),
    }


def slim_diag(diag: dict[str, Any] | None) -> dict[str, Any] | None:
    """Diagnostics without the (large) per-chunk list, for node results."""
    if not diag:
        return None
    return {k: v for k, v in diag.items() if k != "per_chunk"}


def learning_stats(history: dict[str, Any], diag: dict[str, Any] | None = None) -> dict[str, Any]:
    """Is the training productive? Scalar convergence diagnostics + verdict.

    * ``improvement``   – relative drop of val rel_l2 from epoch 1 to the best epoch
    * ``best_epoch`` / ``epochs_to_90`` – where the best value / 90 % of the gain was reached
    * ``tail_slope``    – mean relative change per epoch over the last ≤5 epochs
      (negative = still improving)
    * ``instability``   – std of the epoch-to-epoch val change over the last ≤5 epochs / mean val
    * ``gap``           – (val − train_eval) / val in the last epoch; large positive = overfitting
    * ``skill``         – 1 − rel_l2 / rel_l2(persistence) on the test set
    """
    import numpy as np

    val = [m["rel_l2"] for m in (history.get("val") or []) if m and m.get("rel_l2") is not None]
    trn = [m["rel_l2"] for m in (history.get("train_eval") or []) if m and m.get("rel_l2") is not None]
    skill = ((diag or {}).get("mean") or {}).get("skill")
    out: dict[str, Any] = {"n_epochs": len(val), "skill": skill, "stopped_by": history.get("stopped_by")}
    if not val:
        out["verdict"], out["verdict_text"] = "unknown", "No validation history (checkpoint reused without summary)."
        return out
    v = np.array(val, dtype=float)
    first, best = float(v[0]), float(v.min())
    best_ep = int(v.argmin()) + 1
    target = first - 0.9 * (first - best)
    e90 = int(np.argmax(v <= target)) + 1 if best < first else 1
    tail = v[-min(5, len(v)):]
    tail_slope = float((tail[-1] - tail[0]) / max(len(tail) - 1, 1) / max(tail[0], 1e-12))
    instab = float(np.std(np.diff(tail)) / max(np.mean(tail), 1e-12)) if len(tail) > 2 else 0.0
    gap = float((v[-1] - trn[-1]) / v[-1]) if trn else None
    el = history.get("elapsed_seconds") or []
    out.update(
        first_val=first, best_val=best, best_epoch=best_ep, epochs_to_90=e90,
        improvement=float((first - best) / max(first, 1e-12)), tail_slope=tail_slope,
        instability=instab, gap=gap, train_seconds=float(el[-1]) if el else None,
        gain_per_min=float((first - best) / (el[-1] / 60.0)) if el and el[-1] > 0 else None,
    )
    if skill is not None and skill <= 0.02:
        verdict, text = "no_learning", "No better than copying the last frame (skill ≤ 2 %)."
    elif gap is not None and gap > 0.25:
        verdict, text = "overfitting", f"Train error is {100 * gap:.0f} % below validation error."
    elif len(v) >= 4 and instab > 0.08:
        verdict, text = "unstable", "Validation error oscillates strongly in the last epochs."
    elif len(v) >= 3 and tail_slope < -0.01 and best_ep >= len(v) - 1:
        verdict, text = "under_trained", f"Still improving ({100 * -tail_slope:.1f} %/epoch) — more epochs would help."
    elif out["improvement"] < 0.05:
        verdict, text = "flat", "Less than 5 % improvement over training."
    else:
        verdict, text = "converged", "Converged / productive training."
    out["verdict"], out["verdict_text"] = verdict, text
    return out
