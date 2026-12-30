"""Benchmark regressors for 3D field prediction.

One generic node implementation for every baseline in
:mod:`src.backend.finite_graph.models.baselines` (DNN, PINN, PointNet, CNN3D,
FNO3D, GraphSAGE, DGCNN, GAT, Transolver). They plug into the canvas exactly
like Finite Graph v4:

    3D Field Digester → Dataset Split (3d_field) → <model> → Flow Forecast Validator
                                                           → Field Slice Video

and are trained with the same loop (:func:`finite_graph.core.train`), loss,
feature normalisation, test split and metrics, so their numbers are directly
comparable. Besides the test metrics the result carries the parameter count,
training time and inference time per chunk.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# Hyperparameters shared by all models (forwarded to ``core.train``).
_TRAIN_KEYS = (
    "epochs", "lr", "weight_decay", "amp", "div_weight", "mom_weight",
    "enstrophy_weight", "warmup_epochs", "early_stopping_patience",
    "progress_every", "seed", "train_nodes_per_step", "max_val_chunks",
    "train_eval_chunks",
)

COMMON_DEFAULTS: dict[str, Any] = {
    "device": "auto",
    "epochs": 50,
    "lr": 5e-4,
    "weight_decay": 1e-5,
    "amp": True,
    "reuse_checkpoint": False,
    "div_weight": 0.0,
    "mom_weight": 0.0,
    "enstrophy_weight": 0.0,
    "warmup_epochs": 0,
    "early_stopping_patience": 0,
    "progress_every": 20,
    "seed": 0,
    "max_val_chunks": 0,
    "train_eval_chunks": 0,     # fixed train chunks evaluated per epoch (generalisation gap)
    "time_budget_min": 0,       # hard wall-clock cap for training, 0 = none
}

# model name → (architecture hyperparameters, train_nodes_per_step, physics overrides)
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "DNN": {"arch": {"hidden": 256, "depth": 6, "dropout": 0.0}, "nodes": 16384},
    "PINN": {
        "arch": {"hidden": 128, "depth": 6, "n_fourier": 32, "fourier_scale": 4.0, "dropout": 0.0},
        "nodes": 0, "extra": {"mom_weight": 0.01, "div_weight": 0.01},
    },
    "PointNet": {"arch": {"hidden": 128, "global_dim": 256, "n_global": 4096, "dropout": 0.0}, "nodes": 8192},
    "CNN3D": {"arch": {"grid": 32, "base": 24, "hidden": 128, "dropout": 0.0}, "nodes": 16384},
    "FNO3D": {"arch": {"grid": 32, "width": 24, "modes": 8, "layers": 4, "hidden": 128, "dropout": 0.0}, "nodes": 16384},
    "GraphSAGE": {"arch": {"hidden": 96, "fanout": 8, "dropout": 0.0}, "nodes": 4096},
    "DGCNN": {"arch": {"hidden": 96, "fanout": 8, "dropout": 0.0}, "nodes": 4096},
    "GAT": {"arch": {"hidden": 96, "fanout": 8, "heads": 4, "dropout": 0.0}, "nodes": 4096},
    "Transolver": {"arch": {"hidden": 128, "layers": 4, "slices": 32, "heads": 4, "dropout": 0.0}, "nodes": 8192},
    # ── extended benchmark (neural operators / transformers / mesh-GNNs) ──
    "GINO": {"arch": {"grid": 32, "enc": 32, "width": 24, "modes": 8, "layers": 4, "hidden": 128, "dropout": 0.0}, "nodes": 16384},
    "UFNO3D": {"arch": {"grid": 32, "enc": 32, "width": 24, "modes": 8, "layers": 4, "hidden": 128, "dropout": 0.0}, "nodes": 16384},
    "AFNO3D": {"arch": {"grid": 32, "enc": 32, "width": 32, "layers": 4, "blocks": 4, "hidden": 128, "dropout": 0.0}, "nodes": 16384},
    "DeepONet": {"arch": {"basis": 64, "hidden": 128, "n_branch": 4096, "dropout": 0.0}, "nodes": 8192},
    "PTv3": {"arch": {"hidden": 96, "layers": 4, "heads": 4, "patch": 256, "dropout": 0.0}, "nodes": 8192},
    "GNOT": {"arch": {"hidden": 96, "layers": 4, "heads": 4, "experts": 2, "dropout": 0.0}, "nodes": 8192},
    "Galerkin": {"arch": {"hidden": 96, "layers": 4, "heads": 4, "dropout": 0.0}, "nodes": 8192},
    "UPT": {"arch": {"hidden": 96, "supernodes": 256, "k": 32, "layers": 4, "heads": 4, "dropout": 0.0}, "nodes": 8192},
    "MeshGraphNet": {"arch": {"hidden": 64, "steps": 4, "fanout": 6, "block": 4096, "dropout": 0.0}, "nodes": 4096},
    "BSMSGNN": {"arch": {"hidden": 64, "levels": 3, "ratio": 8, "fanout": 6, "block": 4096, "dropout": 0.0}, "nodes": 4096},
}


def default_hyperparams(model: str) -> dict[str, Any]:
    spec = MODEL_SPECS[model]
    return {
        **COMMON_DEFAULTS, **spec["arch"],
        "train_nodes_per_step": spec["nodes"], **spec.get("extra", {}),
    }


from src.backend.finite_graph.run_summary import load_run_summary, save_run_summary  # noqa: E402
from src.backend.finite_graph.training_utils import detailed_eval, history_extras, learning_stats, slim_diag as _slim_diag  # noqa: E402


class FieldModelRegressor:
    """Generic trainer node for the field-prediction baselines."""

    # Executor routes this through ``execute(merged_inputs)`` (no X/y branch).
    _train_via_execute: bool = True

    def __init__(
        self, model: str, hyperparams: dict[str, Any] | None = None, seed: int | None = None,
    ) -> None:
        if model not in MODEL_SPECS:
            raise ValueError(f"Unknown field model '{model}'. Known: {sorted(MODEL_SPECS)}")
        self._model_name = model
        merged = {**default_hyperparams(model), **(hyperparams or {})}
        if seed is not None:
            merged["seed"] = int(seed)
        self._hp = merged

    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        import torch

        from src.backend.finite_graph import core as fg_core
        from src.backend.finite_graph.models.baselines import BASELINES

        key, cls = BASELINES[self._model_name]
        task = str(inputs.get("task") or "warped-ifw")
        if task != "warped-ifw":
            key = f"{key}_{task}"            # separate checkpoints / summaries per dataset
            self._hp = {**self._hp, "mom_weight": 0.0, "div_weight": 0.0, "enstrophy_weight": 0.0}

        train_chunks = inputs.get("train_chunks")
        val_chunks = inputs.get("val_chunks")
        test_chunks = inputs.get("test_chunks")
        stats = inputs.get("stats")
        if train_chunks is None or val_chunks is None or test_chunks is None:
            raise ValueError(
                f"{self._model_name}: upstream did not provide train/val/test chunks. "
                "Wire a 3D Field Digester → Dataset Split (3d_field) ahead of this node."
            )
        if stats is None:
            logger.info("%s: no stats from upstream — fitting on train_chunks.", self._model_name)
            stats = fg_core.fit_stats(train_chunks)

        dev_hp = str(self._hp.get("device", "auto")).lower()
        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if dev_hp == "auto" else dev_hp)

        arch = {k: self._hp[k] for k in MODEL_SPECS[self._model_name]["arch"]}
        train_kwargs = {k: self._hp[k] for k in _TRAIN_KEYS}
        train_kwargs["time_budget_s"] = 60.0 * float(self._hp.get("time_budget_min", 0) or 0)
        seed = int(train_kwargs["seed"])
        ckpt_path = fg_core.CKPT_DIR / f"{key}_seed{seed}.pt"

        fg_core.warm_chunk_cache(list(train_chunks) + list(val_chunks) + list(test_chunks))
        history: dict[str, Any] = {}
        t_train = 0.0
        if self._hp.get("reuse_checkpoint") and ckpt_path.exists():
            logger.info("%s: reusing checkpoint %s — skipping training.", self._model_name, ckpt_path)
            model, _ = fg_core.load_ckpt_and_build(ckpt_path, cls, device=device)
            prev = load_run_summary(key, seed)
            if prev:
                history = prev.get("training_history") or {}
                t_train = float(prev.get("train_seconds") or 0.0)
        else:
            torch.manual_seed(seed)
            model = cls(**arch)
            n_params = sum(p.numel() for p in model.parameters())
            logger.info(
                "%s: training on %d chunks (val=%d, test=%d), %d parameters, device=%s",
                self._model_name, len(train_chunks), len(val_chunks), len(test_chunks), n_params, device,
            )
            t0 = time.perf_counter()
            history = fg_core.train(
                model, train_chunks, val_chunks, stats,
                device=device, ckpt_path=ckpt_path, **train_kwargs,
            )
            t_train = time.perf_counter() - t0

        # Best checkpoint → test split
        loaded_stats = fg_core.load_ckpt(ckpt_path, model, device=device)
        model.to(device)
        logger.info("%s: evaluating the best checkpoint on %d test chunks…", self._model_name, len(test_chunks))
        t0 = time.perf_counter()
        test_metrics, diagnostics = detailed_eval(
            model, test_chunks, loaded_stats, device, amp=bool(self._hp["amp"]))
        eval_s = time.perf_counter() - t0
        logger.info(
            "%s: test rel_l2=%.4f mae=%.3f mse=%.3f", self._model_name,
            test_metrics["rel_l2"], test_metrics["mae"], test_metrics["mse"],
        )

        n_params = sum(p.numel() for p in model.parameters())
        infer_ms = 1000.0 * eval_s / max(len(test_chunks), 1)
        save_run_summary(
            ckpt_path, label=self._model_name, model=self._model_name, key=key, seed=seed,
            hyperparams=self._hp, metrics=test_metrics, diagnostics=diagnostics,
            training_history=history, n_params=n_params, train_seconds=t_train,
            infer_ms_per_chunk=infer_ms, task=task, n_train=len(train_chunks), n_val=len(val_chunks),
            n_test=len(test_chunks),
        )
        return {
            **inputs,
            "diagnostics": diagnostics,
            "model_artifact": model,
            "model_key": key,
            "task": task,
            "stats": loaded_stats,
            "metrics": test_metrics,
            "training_history": history,
            "ckpt_path": str(ckpt_path),
            "n_params": sum(p.numel() for p in model.parameters()),
            "train_seconds": t_train,
            "infer_ms_per_chunk": 1000.0 * eval_s / max(len(test_chunks), 1),
        }

    @staticmethod
    def summarize(out: dict[str, Any]) -> dict[str, Any]:
        history = out.get("training_history") or {}
        val = history.get("val") or []
        return {
            "metrics": out.get("metrics"),
            "is_trained": True,
            "diagnostics": _slim_diag(out.get("diagnostics")),
            "learning": learning_stats(out.get("training_history") or {}, out.get("diagnostics")),
            "n_params": int(out.get("n_params", 0)),
            "train_seconds": round(float(out.get("train_seconds", 0.0)), 1),
            "infer_ms_per_chunk": round(float(out.get("infer_ms_per_chunk", 0.0)), 1),
            "training_history": {
                "train_loss": [float(v) for v in history.get("train_loss", [])],
                "val_rel_l2": [float(m["rel_l2"]) if m and "rel_l2" in m else None for m in val],
                **history_extras(history),
            },
        }
