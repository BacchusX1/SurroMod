"""
Dataset Split
=============
Feature-engineering node that partitions data into
train / validation / test subsets.

Two ``data_kind`` modes:

* **scalar** (default) — splits ``X`` and ``y`` arrays row-wise, producing
  ``X_holdout`` / ``y_holdout`` for a held-out test set.

* **3d_field** — splits the ``ChunkRef`` list emitted by
  :class:`ThreeDFieldDigester` into ``train_chunks``, ``val_chunks``,
  ``test_chunks``. Splits at simulation level (all chunks of a given sim
  go to the same set), stratified by geometry. Also fits the feature
  normaliser on the train chunks and forwards it as ``stats``.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class DatasetSplit:
    """Dataset splitting node.

    Hyperparams
    -----------
    data_kind    : ``"scalar"`` | ``"3d_field"``  (default ``"scalar"``)
    split_mode   : ``"random"`` | ``"sequential"``
    train_ratio  : float (default 0.7 for 3d_field, 0.8 for scalar)
    val_ratio    : float
    test_ratio   : float
    random_seed  : int   (default 42)
    shuffle      : bool  (default True)

    3d_field-specific
    -----------------
    n_train      : int (default -1, use all sims not in val/test)
    n_val        : int (default 0 — derived from val_ratio)
    n_test       : int (default 0 — derived from test_ratio)
    stratify_by_geometry : bool (default True)
    fit_stats    : bool (default True) — call ``finite_graph.core.fit_stats``
                   on the train chunks and forward the result as ``stats``.
    """

    def __init__(
        self,
        hyperparams: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        hp = hyperparams or {}
        self._data_kind: str = str(hp.get("data_kind", "scalar"))
        self._split_mode: str = str(hp.get("split_mode", "random"))
        self._train_ratio: float = float(hp.get("train_ratio", 0.8))
        self._val_ratio: float = float(hp.get("val_ratio", 0.0))
        self._test_ratio: float = float(hp.get("test_ratio", 0.2))
        self._random_seed: int = int(hp.get("random_seed", seed or 42))
        self._shuffle: bool = bool(hp.get("shuffle", True))

        # 3d_field-specific
        self._n_train: int = int(hp.get("n_train", -1))
        self._n_val: int = int(hp.get("n_val", 0))
        self._n_test: int = int(hp.get("n_test", 0))
        self._stratify_by_geometry: bool = bool(hp.get("stratify_by_geometry", True))
        self._fit_stats: bool = bool(hp.get("fit_stats", True))

        self._seed = seed

    # ── public API ───────────────────────────────────────────────────────

    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        if self._data_kind == "3d_field":
            return self._split_3d_field(inputs)
        if self._data_kind == "scalar":
            return self._split_scalar(inputs)
        raise ValueError(
            f"DatasetSplit: data_kind '{self._data_kind}' is not supported."
        )

    # ── scalar mode ──────────────────────────────────────────────────────

    def _split_scalar(self, inputs: dict[str, Any]) -> dict[str, Any]:
        X = np.asarray(inputs["X"], dtype=np.float32)
        y = (
            np.asarray(inputs["y"], dtype=np.float32)
            if inputs.get("y") is not None
            else None
        )

        n = X.shape[0]
        train_idx, val_idx, test_idx = self._compute_split_indices(n)

        if len(val_idx) > 0:
            train_idx = np.concatenate([train_idx, val_idx])

        X_train = X[train_idx]
        X_holdout = X[test_idx]

        result: dict[str, Any] = {
            **inputs,
            "X": X_train,
            "X_holdout": X_holdout,
        }

        if y is not None:
            result["y"] = y[train_idx]
            result["y_holdout"] = y[test_idx]

        logger.info(
            "DatasetSplit[scalar]: %d samples → %d train + %d holdout (%.0f%%)",
            n, len(train_idx), len(test_idx), self._test_ratio * 100,
        )
        return result

    # ── 3d_field mode ────────────────────────────────────────────────────

    def _split_3d_field(self, inputs: dict[str, Any]) -> dict[str, Any]:
        chunks = inputs.get("chunks")
        if not chunks:
            raise ValueError(
                "DatasetSplit[3d_field]: upstream did not provide `chunks` — "
                "wire after a ThreeDFieldDigester (Warped-IFW)."
            )

        # Resolve target counts. Ratios drive the split unless explicit
        # n_train/n_val/n_test are given.
        n_sims_total = len({c.sim for c in chunks})
        if self._n_val > 0 or self._n_test > 0:
            n_val = self._n_val
            n_test = self._n_test
            n_train = self._n_train if self._n_train >= 0 else (n_sims_total - n_val - n_test)
        else:
            n_val = max(1, int(round(n_sims_total * self._val_ratio)))
            n_test = max(1, int(round(n_sims_total * self._test_ratio)))
            n_train = -1  # take everything else

        train_sims, val_sims, test_sims = self._split_simulations(
            chunks,
            n_train=n_train,
            n_val=n_val,
            n_test=n_test,
            stratify=self._stratify_by_geometry,
            seed=self._random_seed,
        )

        train_chunks = [c for c in chunks if c.sim in set(train_sims)]
        val_chunks = [c for c in chunks if c.sim in set(val_sims)]
        test_chunks = [c for c in chunks if c.sim in set(test_sims)]

        logger.info(
            "DatasetSplit[3d_field]: %d sims → train=%d (%d chunks) "
            "val=%d (%d) test=%d (%d)",
            n_sims_total,
            len(train_sims), len(train_chunks),
            len(val_sims), len(val_chunks),
            len(test_sims), len(test_chunks),
        )

        result: dict[str, Any] = {
            **inputs,
            "train_chunks": train_chunks,
            "val_chunks": val_chunks,
            "test_chunks": test_chunks,
            "train_sims": train_sims,
            "val_sims": val_sims,
            "test_sims": test_sims,
        }

        if self._fit_stats:
            from src.backend.finite_graph import core as fg_core
            stats = fg_core.fit_stats(train_chunks)
            result["stats"] = stats
            logger.info("DatasetSplit[3d_field]: feature stats fitted on train chunks.")

        return result

    @staticmethod
    def _split_simulations(
        chunks: list,
        *,
        n_train: int,
        n_val: int,
        n_test: int,
        stratify: bool,
        seed: int,
    ) -> tuple[list[str], list[str], list[str]]:
        """Sim-level split, optionally stratified by geometry prefix.

        Driven by the chunks the digester actually produced, so it works with
        subsampled runs, geometry filters, etc.
        """
        import random

        sims = sorted({c.sim for c in chunks})

        # Group by geometry for stratification
        geom_of = {c.sim: c.geometry for c in chunks}
        by_geom: dict[str, list[str]] = {}
        for s in sims:
            by_geom.setdefault(geom_of.get(s, s.split("_")[0]), []).append(s)

        rng = random.Random(seed)
        for lst in by_geom.values():
            rng.shuffle(lst)

        full_mode = n_train < 0
        total_needed = n_val + n_test if full_mode else (n_train + n_val + n_test)

        picked: list[str] = []
        if stratify:
            geom_keys = sorted(by_geom.keys())
            rng.shuffle(geom_keys)
            idx = {g: 0 for g in geom_keys}
            while len(picked) < total_needed:
                progressed = False
                for g in geom_keys:
                    if len(picked) >= total_needed:
                        break
                    i = idx[g]
                    if i < len(by_geom[g]):
                        picked.append(by_geom[g][i])
                        idx[g] += 1
                        progressed = True
                if not progressed:
                    break
        else:
            shuffled = list(sims)
            rng.shuffle(shuffled)
            picked = shuffled[:total_needed]

        if len(picked) < total_needed:
            raise RuntimeError(
                f"DatasetSplit[3d_field]: only {len(picked)} sims available, "
                f"need {total_needed}."
            )

        if full_mode:
            val = picked[:n_val]
            test = picked[n_val : n_val + n_test]
            held = set(val) | set(test)
            train = [s for s in sims if s not in held]
        else:
            train = picked[:n_train]
            val = picked[n_train : n_train + n_val]
            test = picked[n_train + n_val : n_train + n_val + n_test]
        return train, val, test

    # ── shared helpers ───────────────────────────────────────────────────

    def _compute_split_indices(
        self, n: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (train_idx, val_idx, test_idx) index arrays."""
        total = self._train_ratio + self._val_ratio + self._test_ratio
        if abs(total - 1.0) > 0.01:
            logger.warning(
                "DatasetSplit: ratios sum to %.3f — normalising.", total,
            )
        tr = self._train_ratio / total
        vr = self._val_ratio / total

        n_train = max(1, int(round(n * tr)))
        n_val = max(0, int(round(n * vr)))
        n_test = n - n_train - n_val
        if n_test < 0:
            n_val += n_test
            n_test = 0

        if self._split_mode == "random":
            rng = np.random.RandomState(self._random_seed)
            order = np.arange(n)
            if self._shuffle:
                rng.shuffle(order)
        elif self._split_mode == "sequential":
            order = np.arange(n)
        else:
            raise ValueError(f"Unknown split_mode: {self._split_mode}")

        train_idx = order[:n_train]
        val_idx = order[n_train : n_train + n_val]
        test_idx = order[n_train + n_val :]

        return train_idx, val_idx, test_idx
