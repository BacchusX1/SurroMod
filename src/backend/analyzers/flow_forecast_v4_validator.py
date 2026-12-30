"""
Flow Forecast v4 Validator
==========================
Lightweight validator that re-evaluates a trained
:class:`FiniteGraphInferenceWrapperV4` on the test_chunks emitted by
``DatasetSplit`` and reports the canonical ``rel_l2`` / ``mae`` / ``mse``
metrics.

If the upstream regressor already exposes ``metrics`` (its own test-split
evaluation) they are reused; otherwise the model is re-evaluated. Upstream
outputs are forwarded so postprocessing nodes can be chained after it.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class FlowForecastV4Validator:
    """Validate a trained Finite Graph v4 model on the test chunks."""

    # Pipeline executor passes merged upstream outputs (not model entries).
    _consumes_upstream_dict: bool = True

    def __init__(
        self,
        hyperparams: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        self._hp = hyperparams or {}

    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        # If the regressor already evaluated the test split (the v4 wrapper
        # does this internally), surface those metrics directly.
        upstream_metrics = inputs.get("metrics")

        test_chunks = inputs.get("test_chunks")
        wrapper = inputs.get("model_artifact")
        stats = inputs.get("stats")

        metric_table: dict[str, float]
        recomputed = False

        if upstream_metrics is not None:
            metric_table = dict(upstream_metrics)
        elif test_chunks and wrapper is not None and stats is not None:
            import torch

            from src.backend.finite_graph import core as fg_core

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            from src.backend.finite_graph.diagnostics import evaluate_detailed

            metric_table, diag = evaluate_detailed(wrapper, test_chunks, stats, device)
            inputs = {**inputs, "diagnostics": diag}
            recomputed = True
        else:
            raise ValueError(
                "FlowForecastV4Validator: need either upstream `metrics` or "
                "(`test_chunks` + `model_artifact` + `stats`) to evaluate."
            )

        logger.info(
            "FlowForecastV4Validator: rel_l2=%.4f mae=%.3f mse=%.3f%s",
            metric_table.get("rel_l2", float("nan")),
            metric_table.get("mae", float("nan")),
            metric_table.get("mse", float("nan")),
            " (recomputed)" if recomputed else "",
        )

        return {
            **inputs,
            "metric_table": metric_table,
            "validator_meta": {
                "recomputed": recomputed,
                "n_test_chunks": len(test_chunks) if test_chunks else 0,
            },
        }

    @staticmethod
    def summarize(out: dict[str, Any]) -> dict[str, Any]:
        """JSON-safe result for the frontend."""
        hist = out.get("training_history") or {}
        from src.backend.finite_graph.training_utils import history_extras, learning_stats

        return {
            "kind": "flow_forecast",
            "metrics": out["metric_table"],
            "diagnostics": out.get("diagnostics"),       # incl. per-chunk rows
            "learning": learning_stats(hist, out.get("diagnostics")),
            "n_params": out.get("n_params"),
            "train_seconds": out.get("train_seconds"),
            "infer_ms_per_chunk": out.get("infer_ms_per_chunk"),
            "training_history": {
                "train_loss": [float(v) for v in hist.get("train_loss", [])],
                "val_rel_l2": [float(m["rel_l2"]) if m and "rel_l2" in m else None for m in hist.get("val", [])],
                **history_extras(hist),
            },
            **out["validator_meta"],
        }
