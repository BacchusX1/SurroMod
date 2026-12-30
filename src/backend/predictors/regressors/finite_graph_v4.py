"""
Finite Graph v4 Regressor (SurroMod node wrapper)
==================================================
Pipeline-executable regressor that adapts
:class:`src.backend.finite_graph.models.finite_graph_v4.FiniteGraphModelV4`
to the SurroMod canvas.

Unlike scalar regressors (which receive ``X``/``y`` arrays via
``ModelBase.from_node_data``), this node consumes the chunked dataset
emitted by :class:`ThreeDFieldDigester` and split by
:class:`DatasetSplit` (data_kind ``3d_field``):

    {train_chunks, val_chunks, test_chunks, stats}

The pipeline executor routes regressors with ``_train_via_execute = True``
through their ``execute()`` method instead of the X/y build/compile/train
chain — see ``pipeline_executor._build_executor``.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


from src.backend.finite_graph.run_summary import load_run_summary, save_run_summary  # noqa: E402
from src.backend.finite_graph.training_utils import detailed_eval, history_extras, learning_stats, slim_diag  # noqa: E402


class FiniteGraphV4:
    """SurroMod-side wrapper around FiniteGraphModelV4 + ``core.train``."""

    # Tells the pipeline executor to call execute(merged_inputs) directly
    # rather than going through the X/y build/compile/train path.
    _train_via_execute: bool = True

    DEFAULT_HP: dict[str, Any] = {
        # Device override ("auto" → cuda if available else cpu)
        "device": "auto",
        # Model
        "in_ch": 26,
        "hidden": 192,
        "latent": 192,
        "k1": 24,
        "k2": 12,
        "n_attn_heads": 4,
        "out_heads": 5,
        "out_ch_per_head": 3,
        "shared_weights": False,
        "dropout": 0.05,
        "temporal_hidden": 96,
        # Inference
        "k_pool": 128,
        "inference_batch": 768,
        # Training
        "epochs": 200,
        "lr": 3e-4,
        "weight_decay": 1e-5,
        "amp": True,
        "div_weight": 0.0,
        "mom_weight": 0.01,
        "enstrophy_weight": 0.0,
        "warmup_epochs": 0,
        "early_stopping_patience": 0,
        "progress_every": 20,
        "seed": 0,
        # Points sampled per training step (0 = whole 100k-point chunk, which
        # needs far more than 8 GB of GPU memory) and val chunks per epoch.
        "train_nodes_per_step": 4096,
        "max_val_chunks": 0,
        "train_eval_chunks": 0,     # fixed train chunks evaluated per epoch (generalisation gap)
        "time_budget_min": 0,       # hard wall-clock cap for training, 0 = none
        # True = skip training when this seed's checkpoint exists; load and evaluate it.
        "reuse_checkpoint": False,
    }

    _MODEL_KEYS = (
        "in_ch", "hidden", "latent", "k1", "k2", "n_attn_heads",
        "out_heads", "out_ch_per_head", "shared_weights", "dropout",
        "temporal_hidden",
    )
    _TRAIN_KEYS = (
        "epochs", "lr", "weight_decay", "amp", "div_weight", "mom_weight",
        "enstrophy_weight", "warmup_epochs", "early_stopping_patience",
        "progress_every", "seed", "train_nodes_per_step", "max_val_chunks",
        "train_eval_chunks",
    )

    def __init__(
        self,
        hyperparams: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        merged = {**self.DEFAULT_HP, **(hyperparams or {})}
        if seed is not None:
            merged["seed"] = int(seed)
        self._hp = merged

    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        import torch

        from src.backend.finite_graph import core as fg_core
        from src.backend.finite_graph.models.finite_graph_v4 import (
            FiniteGraphModelV4, FiniteGraphInferenceWrapperV4,
        )

        train_chunks = inputs.get("train_chunks")
        val_chunks = inputs.get("val_chunks")
        test_chunks = inputs.get("test_chunks")
        stats: fg_core.Stats | None = inputs.get("stats")

        if train_chunks is None or val_chunks is None or test_chunks is None:
            raise ValueError(
                "FiniteGraphV4: upstream did not provide train/val/test chunks. "
                "Wire a ThreeDFieldDigester → DatasetSplit (data_kind='3d_field') "
                "ahead of this node."
            )
        if stats is None:
            logger.info("FiniteGraphV4: no stats from upstream — fitting on train_chunks.")
            stats = fg_core.fit_stats(train_chunks)

        dev_hp = str(self._hp.get("device", "auto")).lower()
        if dev_hp == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(dev_hp)

        model_kwargs = {k: self._hp[k] for k in self._MODEL_KEYS}
        train_kwargs = {k: self._hp[k] for k in self._TRAIN_KEYS}
        train_kwargs["time_budget_s"] = 60.0 * float(self._hp.get("time_budget_min", 0) or 0)
        ckpt_path = fg_core.CKPT_DIR / f"finite_graph_v4_seed{train_kwargs['seed']}.pt"

        logger.info(
            "FiniteGraphV4: training on %d chunks (val=%d, test=%d), device=%s",
            len(train_chunks), len(val_chunks), len(test_chunks), device,
        )
        fg_core.warm_chunk_cache(list(train_chunks) + list(val_chunks) + list(test_chunks))
        history: dict[str, Any] = {}
        t_train = 0.0
        if self._hp.get("reuse_checkpoint") and ckpt_path.exists():
            from src.backend.finite_graph.postprocess import load_model
            logger.info("FiniteGraphV4: reusing checkpoint %s — skipping training.", ckpt_path)
            wrapper, _ = load_model("fg4", str(device), ckpt_path=ckpt_path)
            train_chunks = []  # no training pass
            prev = load_run_summary("finite_graph_v4", int(train_kwargs["seed"]))
            if prev:
                history = prev.get("training_history") or {}
                t_train = float(prev.get("train_seconds") or 0.0)
        else:
            model = FiniteGraphModelV4(**model_kwargs)
            wrapper = FiniteGraphInferenceWrapperV4(
                model,
                k_pool=int(self._hp["k_pool"]),
                inference_batch=int(self._hp["inference_batch"]),
            )
            wrapper.set_stats(stats.feat_mean, stats.feat_std)

        # core.train calls wrapper(features, pos, nbrs=..., ...) — only the
        # inference wrapper exposes that signature. The wrapper holds `model`
        # as a submodule so its parameters are updated as expected.
        if train_chunks:
            _t0 = time.perf_counter()
            history = fg_core.train(
                wrapper, train_chunks, val_chunks, stats,
                device=device,
                ckpt_path=ckpt_path,
                **train_kwargs,
            )
            t_train = time.perf_counter() - _t0

        # Reload best checkpoint into the wrapper, evaluate on test split
        loaded_stats = fg_core.load_ckpt(ckpt_path, wrapper, device=device)
        wrapper.set_stats(loaded_stats.feat_mean, loaded_stats.feat_std)
        logger.info("FiniteGraphV4: evaluating the best checkpoint on %d test chunks…", len(test_chunks))
        _t0 = time.perf_counter()
        test_metrics, diagnostics = detailed_eval(
            wrapper, test_chunks, loaded_stats, device, amp=bool(self._hp["amp"]),
        )
        eval_s = time.perf_counter() - _t0

        logger.info(
            "FiniteGraphV4: test rel_l2=%.4f mae=%.3f mse=%.3f",
            test_metrics["rel_l2"], test_metrics["mae"], test_metrics["mse"],
        )

        n_params = sum(p.numel() for p in wrapper.parameters())
        infer_ms = 1000.0 * eval_s / max(len(test_chunks), 1)
        save_run_summary(
            ckpt_path, label="Finite Graph v4", model="FiniteGraphV4", key="finite_graph_v4",
            seed=int(train_kwargs["seed"]), hyperparams=self._hp, metrics=test_metrics,
            diagnostics=diagnostics, training_history=history, n_params=n_params,
            train_seconds=t_train, infer_ms_per_chunk=infer_ms,
            n_val=len(val_chunks), n_test=len(test_chunks),
        )
        return {
            **inputs,
            "model_artifact": wrapper,
            "stats": loaded_stats,
            "metrics": test_metrics,
            "training_history": history,
            "ckpt_path": str(ckpt_path),
            "diagnostics": diagnostics,
            "model_key": "finite_graph_v4",
            "n_params": n_params,
            "train_seconds": t_train,
            "infer_ms_per_chunk": infer_ms,
        }

    @staticmethod
    def summarize(out: dict[str, Any]) -> dict[str, Any]:
        """JSON-safe result for the frontend: test metrics + loss curves."""
        history = out.get("training_history") or {}
        val = history.get("val") or []
        return {
            "metrics": out.get("metrics"),
            "is_trained": True,
            "diagnostics": slim_diag(out.get("diagnostics")),
            "learning": learning_stats(out.get("training_history") or {}, out.get("diagnostics")),
            "n_params": int(out.get("n_params", 0)),
            "train_seconds": round(float(out.get("train_seconds", 0.0)), 1),
            "infer_ms_per_chunk": round(float(out.get("infer_ms_per_chunk", 0.0)), 1),
            "training_history": {
                "train_loss": [float(v) for v in history.get("train_loss", [])],
                "val_rel_l2": [
                    float(m["rel_l2"]) if m and "rel_l2" in m else None for m in val
                ],
                **history_extras(history),
            },
        }
