"""Smoke tests for the Finite Graph v4 pipeline plumbing.

Verifies that:
1. All four new node modules import and instantiate via the pipeline executor.
2. The ThreeDFieldDigester → DatasetSplit pair runs end-to-end on the real
   ``data/warped-ifw/`` dataset and emits the expected keys
   (``train_chunks``, ``val_chunks``, ``test_chunks``, ``stats``).

These are intentionally cheap — the actual model training is too heavy for
a unit test (real meshes have ~10K+ nodes per chunk). End-to-end training
is verified manually via the reference workflow ``Finite-Graph-v4.pkl``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data" / "warped-ifw"


@pytest.fixture(scope="module")
def warped_ifw_or_skip() -> Path:
    if not DATA_DIR.is_dir() or not list(DATA_DIR.glob("*.npz")):
        pytest.skip(f"data/warped-ifw/ not found or empty at {DATA_DIR}")
    return DATA_DIR


def test_v4_node_dispatch() -> None:
    """All four new nodes resolve through _build_executor."""
    from src.backend.pipeline_executor import _build_executor

    digester = _build_executor(
        {"category": "input", "inputKind": "3d_field",
         "hyperparams": {"format_mode": "Warped-IFW"}},
        seed=0,
    )
    assert type(digester).__name__ == "ThreeDFieldDigester"

    regressor = _build_executor(
        {"category": "regressor", "model": "FiniteGraphV4", "hyperparams": {}},
        seed=0,
    )
    assert type(regressor).__name__ == "FiniteGraphV4"
    assert regressor._train_via_execute is True

    validator = _build_executor(
        {"category": "validator", "validatorKind": "flow_forecast_v4_validator",
         "hyperparams": {}},
        seed=0,
    )
    assert type(validator).__name__ == "FlowForecastV4Validator"
    assert validator._consumes_upstream_dict is True

    postproc = _build_executor(
        {"category": "postprocessing", "postprocessingKind": "field_slice_video",
         "hyperparams": {}},
        seed=0,
    )
    assert type(postproc).__name__ == "FieldSliceVideo"


def test_digester_and_split(warped_ifw_or_skip) -> None:
    """ThreeDFieldDigester → DatasetSplit emits chunked train/val/test + stats."""
    from src.backend.data_digester.three_d_data_digester import ThreeDFieldDigester
    from src.backend.feature_engineering.dataset_split import DatasetSplit

    digester = ThreeDFieldDigester({
        "hyperparams": {
            "format_mode": "Warped-IFW",
            "data_dir": str(warped_ifw_or_skip),
        },
    })
    digest_out = digester.execute()

    assert digest_out["data_kind"] == "3d_field"
    assert digest_out["n_chunks"] > 0
    assert digest_out["n_simulations"] > 0
    chunks = digest_out["chunks"]
    assert len(chunks) == digest_out["n_chunks"]

    splitter = DatasetSplit({
        "data_kind": "3d_field",
        "n_train": 2,
        "n_val": 1,
        "n_test": 1,
        "random_seed": 0,
        "stratify_by_geometry": False,
        "fit_stats": True,
    })
    split_out = splitter.execute(digest_out)

    for key in ("train_chunks", "val_chunks", "test_chunks", "stats",
                "train_sims", "val_sims", "test_sims"):
        assert key in split_out, f"DatasetSplit did not emit {key}"

    assert len(split_out["train_sims"]) >= 2
    assert len(split_out["val_sims"]) >= 1
    assert len(split_out["test_sims"]) >= 1
    # Sim-level disjointness
    assert not (set(split_out["train_sims"]) & set(split_out["test_sims"]))
    assert not (set(split_out["train_sims"]) & set(split_out["val_sims"]))
    # Stats are real torch tensors
    stats = split_out["stats"]
    assert hasattr(stats, "feat_mean")
    assert hasattr(stats, "feat_std")
