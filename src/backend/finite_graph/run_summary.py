"""Persist / load a regressor's run summary next to its checkpoint.

``<ckpt>.json`` holds label, hyper-parameters, test metrics, diagnostics and
the training history, so explorers and the benchmark report can show the last
training without re-running the pipeline.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from . import core


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if hasattr(o, "item"):
        try:
            return _clean(o.item())
        except Exception:
            return None
    if isinstance(o, (int, str, bool)) or o is None:
        return o
    return str(o)


def summary_path(ckpt_path: Path | str) -> Path:
    return Path(ckpt_path).with_suffix(".json")


def save_run_summary(ckpt_path: Path | str, **fields: Any) -> None:
    if "training_history" in fields and "learning" not in fields:
        from .training_utils import learning_stats
        fields["learning"] = learning_stats(fields["training_history"] or {}, fields.get("diagnostics"))
    data = _clean({**fields, "saved_at": time.time()})
    summary_path(ckpt_path).write_text(json.dumps(data), encoding="utf-8")


def load_run_summary(key: str, seed: int | None = None) -> dict[str, Any] | None:
    """Newest ``<key>_seed*.json`` (or the given seed)."""
    pat = f"{key}_seed{seed}.json" if seed is not None else f"{key}_seed*.json"
    files = [p for p in core.CKPT_DIR.glob(pat) if "_ep" not in p.stem]
    if not files:
        return None
    p = max(files, key=lambda f: f.stat().st_mtime)
    return json.loads(p.read_text(encoding="utf-8"))
