"""
Field Slice Video
=================
Render a side-by-side ground-truth / prediction / |error| animation of a
velocity-field slice for one test-set chunk, using
:func:`src.backend.finite_graph.postprocess.render_case_video`.

Hyperparams: ``case_index``, ``plane``, ``slice_idx``, ``quantity``.
The ``.gif`` lands in ``proj_dir/finite_graph_reports/`` and its file name is
returned as ``video_file`` so the frontend can fetch it via
``GET /api/reports/{video_file}``.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class FieldSliceVideo:
    """Render a slice video for a chosen test chunk."""

    def __init__(self, hyperparams: dict[str, Any] | None = None) -> None:
        hp = hyperparams or {}
        self._case_index: int = int(hp.get("case_index", 0))
        self._plane: str = str(hp.get("plane", "xz"))
        self._slice_idx: int = int(hp.get("slice_idx", 1))
        self._quantity: str = str(hp.get("quantity", "velocity_magnitude"))
        self._theme: str = str(hp.get("theme", "dark"))
        self._layout: str = str(hp.get("layout", "row"))

    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        import torch

        from src.backend.finite_graph import postprocess as fg_pp

        test_chunks = inputs.get("test_chunks")
        if not test_chunks:
            raise ValueError(
                "Field Slice Video: no test chunks upstream — connect it after a "
                "Dataset Split (3D field) and a trained Finite Graph v4 regressor."
            )
        ckpt_path = inputs.get("ckpt_path")
        if not ckpt_path:
            raise ValueError(
                "Field Slice Video: no trained checkpoint upstream — connect the "
                "Finite Graph v4 regressor (or its validator) to this node."
            )

        idx = max(0, min(self._case_index, len(test_chunks) - 1))
        chunk_path = test_chunks[idx].path
        case = chunk_path.stem
        device = "cuda" if torch.cuda.is_available() else "cpu"

        video_path = fg_pp.render_case_video(
            str(inputs.get("model_key") or "fg4"),
            case,
            plane=self._plane,
            slice_idx=self._slice_idx,
            quantity=self._quantity,
            device=device,
            ckpt_path=ckpt_path,
            fmt="gif",
            data_dir=chunk_path.parent,
            theme=self._theme,
            layout=self._layout,
        )
        logger.info("Field Slice Video: rendered %s", video_path)
        return {
            "video_file": video_path.name,
            "case": case,
            "video_version": int(video_path.stat().st_mtime),
        }
