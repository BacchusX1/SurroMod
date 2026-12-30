"""Download AhmedML (HuggingFace ``neashton/ahmedml``) and convert it to compact npz files.

Layout verified against the repo: ``run_<i>/boundary_<i>.vtp`` (~83 MB, 1.1 M surface cells),
``run_<i>/boundary_cell_area_<i>.npy``, ``run_<i>/volume_<i>.vtu`` (~5.6 GB, 24 M points, raw base64),
and the global ``geo_parameters_all.csv`` / ``force_mom_all.csv`` (Cd, Cl).

Every raw file is deleted after conversion. Output (``data/ahmedml/``):

* ``scalars.csv``               run + 9 geometry parameters + cd + cl
* ``run_<i>_surface.npz``       pos (M,3) normal (M,3) area (M,) p (M,) wss (M,3)  [+ full-mesh sums]
* ``run_<i>_volume.npz``        pos (M,3) u (M,3) p (M,) wall_dist (M,)

Examples::

    python scripts/ahmedml_fetch.py scalars
    python scripts/ahmedml_fetch.py surface --runs 1-500
    python scripts/ahmedml_fetch.py volume  --runs 1-20
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = "neashton/ahmedml"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "ahmedml"
N_SURFACE = 200_000     # stored cells per surface case (random subset of 1.1 M)
N_VOLUME = 400_000      # stored points per volume case (of 24 M)


def parse_runs(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _dl(filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, filename, repo_type="dataset", local_dir=str(local_dir)))


def fetch_scalars() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        geo = _dl("geo_parameters_all.csv", Path(td))
        frc = _dl("force_mom_all.csv", Path(td))
        g = list(csv.DictReader(open(geo)))
        f = {int(r["run"]): r for r in csv.DictReader(open(frc))}
        f = {k: {kk.strip(): vv for kk, vv in v.items()} for k, v in f.items()}
        cols = [c for c in g[0].keys() if c != "run"]
        dst = OUT / "scalars.csv"
        with open(dst, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run", *cols, "cd", "cl"])
            for r in g:
                k = int(r["run"])
                if k not in f:
                    continue
                w.writerow([k, *[r[c] for c in cols], f[k]["cd"], f[k]["cl"]])
    print(f"wrote {dst}")
    return dst


def convert_surface(vtp: Path, area_npy: Path, dst: Path, seed: int) -> None:
    import pyvista as pv
    m = pv.XMLPolyDataReader(str(vtp)).read()
    area = np.load(area_npy).astype(np.float32)
    centers = np.asarray(m.cell_centers().points, np.float32)
    normals = np.asarray(m.compute_normals(cell_normals=True, point_normals=False,
                                           auto_orient_normals=False)
                         .cell_data["Normals"], np.float32)
    p = np.asarray(m.cell_data["pMean"], np.float32)
    wss = np.asarray(m.cell_data["wallShearStressMean"], np.float32)
    if not (len(area) == len(p) == len(centers)):
        raise RuntimeError(f"cell count mismatch: {len(area)} {len(p)} {len(centers)}")
    # full-mesh integrals (kinematic units) so the stored subset can be sanity-checked
    force_p = -(p[:, None] * normals * area[:, None]).sum(0)
    force_wss = (wss * area[:, None]).sum(0)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(p), size=min(N_SURFACE, len(p)), replace=False))
    scale = len(p) / len(idx)
    np.savez_compressed(
        dst, pos=centers[idx], normal=normals[idx], area=area[idx] * scale,
        p=p[idx], wss=wss[idx], force_p=force_p.astype(np.float64),
        force_wss=force_wss.astype(np.float64), n_full=np.int64(len(p)),
        bounds=np.asarray(m.bounds, np.float64),
    )


def run_surface(runs: list[int], seed: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for r in runs:
        dst = OUT / f"run_{r}_surface.npz"
        if dst.exists():
            continue
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            td = Path(td)
            try:
                vtp = _dl(f"run_{r}/boundary_{r}.vtp", td)
                area = _dl(f"run_{r}/boundary_cell_area_{r}.npy", td)
                tmp = OUT / f".run_{r}_surface.tmp.npz"
                convert_surface(vtp, area, tmp, seed + r)
                tmp.replace(dst)
                print(f"[surface] run {r} ok", flush=True)
            except Exception as e:  # keep going; failed runs are retried on the next call
                print(f"[surface] run {r} FAILED: {e!r}", file=sys.stderr, flush=True)


def run_volume(runs: list[int], seed: int) -> None:
    from ahmedml_vtu import convert_volume  # streaming parser, same folder
    OUT.mkdir(parents=True, exist_ok=True)
    for r in runs:
        dst = OUT / f"run_{r}_volume.npz"
        if dst.exists():
            continue
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            td = Path(td)
            try:
                vtu = _dl(f"run_{r}/volume_{r}.vtu", td)
                surf = OUT / f"run_{r}_surface.npz"
                tmp = OUT / f".run_{r}_volume.tmp.npz"
                convert_volume(vtu, surf if surf.exists() else None, tmp, N_VOLUME, seed + r)
                tmp.replace(dst)
                print(f"[volume] run {r} ok", flush=True)
            except Exception as e:
                print(f"[volume] run {r} FAILED: {e!r}", file=sys.stderr, flush=True)
            finally:
                shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["scalars", "surface", "volume"])
    ap.add_argument("--runs", default="1-20")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.what == "scalars":
        fetch_scalars()
    elif a.what == "surface":
        run_surface(parse_runs(a.runs), a.seed)
    else:
        run_volume(parse_runs(a.runs), a.seed)
