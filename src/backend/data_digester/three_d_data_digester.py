"""
Three-D Field Digester
======================
General 3D-field input node. Dispatches by ``format_mode`` hyperparam to
load whichever dataset the node was configured against.

Currently the only supported format is ``"Warped-IFW"``. Extra formats
plug in as new branches without changing the node-level contract.

Output dict keys
----------------
* ``chunks``         — list of :class:`finite_graph.core.ChunkRef`
* ``data_kind``      — ``"3d_field"`` (drives downstream ``DatasetSplit``)
* ``format_mode``    — echoed for downstream introspection
* ``data_dir``       — absolute path resolved at digest time
* ``n_chunks`` / ``n_simulations`` / ``geometries`` — summary stats
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.backend.data_digester import DataDigester

logger = logging.getLogger(__name__)


class ThreeDFieldDigester(DataDigester):
    """Digester for 3D point-cloud field data (volumetric flow simulations)."""

    DEFAULT_FORMAT = "Warped-IFW"

    def __init__(self, node_data: dict[str, Any]) -> None:
        super().__init__(node_data)
        hp = node_data.get("hyperparams", {}) or {}
        self._format_mode: str = str(hp.get("format_mode", self.DEFAULT_FORMAT))
        self._data_dir: str = str(hp.get("data_dir", ""))

    def execute(self, inputs: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._format_mode == "Warped-IFW":
            return self._execute_warped_ifw()
        if self._format_mode in ("AhmedML-Surface", "AhmedML-Volume"):
            return self._execute_ahmedml(self._format_mode.split("-")[1].lower())
        raise ValueError(
            f"ThreeDFieldDigester: format_mode '{self._format_mode}' "
            f"is not supported."
        )

    def _execute_warped_ifw(self) -> dict[str, Any]:
        from src.backend.finite_graph import core as fg_core

        data_dir = Path(self._data_dir).expanduser() if self._data_dir else fg_core.DATA_DIR
        if not data_dir.is_absolute():
            data_dir = (fg_core.SURROMOD_ROOT / data_dir).resolve()
        if not data_dir.is_dir():
            raise FileNotFoundError(
                f"ThreeDFieldDigester[Warped-IFW]: data directory not found: {data_dir}"
            )

        chunks = fg_core.list_chunks(data_dir)
        if not chunks:
            raise RuntimeError(
                f"ThreeDFieldDigester[Warped-IFW]: no .npz chunks found in {data_dir}."
            )

        sims = sorted({c.sim for c in chunks})
        geometries = sorted({c.geometry for c in chunks})

        logger.info(
            "ThreeDFieldDigester[Warped-IFW]: %d chunks across %d sims (%d geometries) from %s",
            len(chunks), len(sims), len(geometries), data_dir,
        )

        return {
            "chunks": chunks,
            "data_kind": "3d_field",
            "format_mode": self._format_mode,
            "data_dir": str(data_dir),
            "n_chunks": len(chunks),
            "n_simulations": len(sims),
            "geometries": geometries,
        }

    def _execute_ahmedml(self, domain: str) -> dict[str, Any]:
        """AhmedML: one chunk per CFD case (``run_<i>_<domain>.npz``, see finite_graph.ahmed)."""
        from src.backend.finite_graph import ahmed, core as fg_core

        data_dir = Path(self._data_dir).expanduser() if self._data_dir else fg_core.SURROMOD_ROOT / "data" / "ahmedml"
        if not data_dir.is_absolute():
            data_dir = (fg_core.SURROMOD_ROOT / data_dir).resolve()
        if not (data_dir / "scalars.csv").is_file():
            raise FileNotFoundError(
                f"ThreeDFieldDigester[AhmedML]: {data_dir}/scalars.csv missing — run "
                "`python scripts/ahmedml_fetch.py scalars` and `... surface --runs 1-150` first."
            )
        chunks = ahmed.list_ahmed_chunks(data_dir, domain)
        if not chunks:
            raise RuntimeError(
                f"ThreeDFieldDigester[AhmedML-{domain}]: no run_*_{domain}.npz in {data_dir} "
                f"(`python scripts/ahmedml_fetch.py {domain} --runs 1-150`)."
            )
        geoms = sorted({c.geometry for c in chunks})
        logger.info("ThreeDFieldDigester[AhmedML-%s]: %d cases, slant bins %s", domain, len(chunks), geoms)
        return {
            "chunks": chunks, "data_kind": "3d_field", "format_mode": self._format_mode,
            "task": f"ahmed-{domain}", "data_dir": str(data_dir), "n_chunks": len(chunks),
            "n_simulations": len(chunks), "geometries": geoms,
        }

    @staticmethod
    def read_structure(path: str) -> dict[str, Any]:
        return {"format": "directory", "path": path}
