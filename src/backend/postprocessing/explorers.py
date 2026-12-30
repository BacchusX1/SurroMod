"""Interactive explorer nodes.

The heavy lifting happens in the frontend inspector, which loads the run
summaries stored next to the checkpoints (``GET /api/field-models/summaries``)
and the slice frames (``POST /api/postprocess/field-slice-frames``). The
backend node only validates the wiring and reports which models are attached,
so the explorers work after a normal Run *and* straight after loading a
workflow (last training is detected from disk).
"""

from __future__ import annotations

from typing import Any


class _Explorer:
    _consumes_regressors = True
    kind = "explorer"

    def __init__(self, hyperparams: dict[str, Any] | None = None) -> None:
        self._hp = hyperparams or {}

    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        models = inputs.get("models") or []
        if not models:
            raise ValueError(f"{self.kind}: connect at least one trained regressor to this node.")
        return {
            "explorer": self.kind,
            "models": [m["label"] for m in models],
            "model_keys": [m["model_key"] for m in models],
        }


class TrainingExplorer(_Explorer):
    kind = "training_explorer"


class ErrorExplorer(_Explorer):
    kind = "error_explorer"


class SliceExplorer(_Explorer):
    kind = "slice_explorer"
