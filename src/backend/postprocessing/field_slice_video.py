"""
Field Slice Video
=================
Render a side-by-side ground-truth/prediction/error video of a velocity
field slice for one test-set simulation chunk, using the rendering helpers
in :mod:`src.backend.finite_graph.postprocess`.

Configurable via hyperparams (`case_index`, `plane`, `slice_idx`,
`quantity`). The output ``.gif`` lands under
``proj_dir/finite_graph_reports/`` and the path is forwarded as
``field_slice_video_path``.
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
        self._model_name: str = str(hp.get("model_name", "fg4"))

    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        from src.backend.finite_graph import postprocess as fg_pp

        test_chunks = inputs.get("test_chunks")
        if not test_chunks:
            raise ValueError(
                "FieldSliceVideo: no `test_chunks` upstream — wire after a "
                "DatasetSplit (data_kind='3d_field') and a trained regressor."
            )

        idx = max(0, min(self._case_index, len(test_chunks) - 1))
        case = test_chunks[idx].path.stem

        ckpt_path = inputs.get("ckpt_path")
        device = "cuda"
        try:
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
        except ImportError:
            device = "cpu"

        try:
            video_path = fg_pp.render_case_video(
                self._model_name,
                case,
                plane=self._plane,
                slice_idx=self._slice_idx,
                quantity=self._quantity,
                device=device,
                ckpt_path=ckpt_path,
            )
        except TypeError:
            # render_case_video may not accept ckpt_path in older signatures.
            video_path = fg_pp.render_case_video(
                self._model_name,
                case,
                plane=self._plane,
                slice_idx=self._slice_idx,
                quantity=self._quantity,
                device=device,
            )

        logger.info("FieldSliceVideo: rendered %s", video_path)
        return {
            **inputs,
            "field_slice_video_path": str(video_path),
        }
