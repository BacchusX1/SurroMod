"""Generate the two benchmark canvases (all applicable models, reuse_checkpoint on, 2-column grid).

    workflows/001_Warped_Dataset.pkl    Warped-IFW transient flow: Finite Graph v4 + 19 field models
    workflows/002_AhmedML_Dataset.pkl   AhmedML surface p / wall shear (+ integrated Cd, Cl): 19 field models

    PYTHONPATH=. python workflows/build_workflows.py [--epochs N] [--seed 42] [--no-reuse]

Both canvases use the same 3D Field Digester node (``format_mode`` selects the dataset) → Dataset Split →
regressors → Benchmark Report + Training / Error Explorer (+ Slice Explorer for the transient data).
New models are appended to ``WARPED_NEW`` / ``MODELS`` below and then simply regenerated.
Budgets assume an RTX 4060 (8 GB): per-model wall-clock caps (``time_budget_min``) bound the run.
"""
import argparse
import pickle
from pathlib import Path

from src.backend.predictors.regressors.field_models import MODEL_SPECS, default_hyperparams

ROOT = Path(__file__).resolve().parent
LABEL = {
    "FiniteGraphV4": "Finite Graph v4", "DNN": "DNN (point-wise MLP)", "PINN": "PINN (Fourier-feature net)",
    "PointNet": "PointNet", "CNN3D": "CNN 3D (voxel U-Net)", "FNO3D": "FNO 3D", "GraphSAGE": "GraphSAGE",
    "DGCNN": "DGCNN (EdgeConv)", "GAT": "Graph Attention (GAT)", "Transolver": "Transolver",
    "GINO": "GINO (geometry-informed operator)", "UFNO3D": "U-FNO 3D", "AFNO3D": "AFNO 3D",
    "DeepONet": "DeepONet", "PTv3": "Point Transformer v3", "GNOT": "GNOT", "Galerkin": "Galerkin Transformer",
    "UPT": "UPT (supernode transformer)", "MeshGraphNet": "MeshGraphNet", "BSMSGNN": "BSMS multiscale GNN",
}
OLD9 = ["DNN", "PINN", "PointNet", "CNN3D", "FNO3D", "GraphSAGE", "DGCNN", "GAT", "Transolver"]
NEW10 = ["GINO", "UFNO3D", "AFNO3D", "DeepONet", "PTv3", "GNOT", "Galerkin", "UPT", "MeshGraphNet", "BSMSGNN"]

FG4_HP = {
    "device": "auto", "hidden": 56, "latent": 56, "epochs": 12, "lr": 0.0005, "k1": 12, "k2": 6,
    "n_attn_heads": 2, "temporal_hidden": 32, "shared_weights": False, "dropout": 0.05,
    "weight_decay": 1e-05, "k_pool": 64, "inference_batch": 2048, "amp": True, "mom_weight": 0.0,
    "div_weight": 0.0, "enstrophy_weight": 0.0, "warmup_epochs": 0, "early_stopping_patience": 0,
    "progress_every": 20, "seed": 42, "train_nodes_per_step": 4096, "max_val_chunks": 8,
    "train_eval_chunks": 2, "time_budget_min": 100,
}

# Larger architectures, measured on the 8 GB GPU (peak VRAM <= 3.1 GB, step <= 0.4 s, 100k-200k points):
# (architecture overrides, centre points per training step)
BIG = {
    "DNN": (dict(hidden=384, depth=8), 32768),
    "PINN": (dict(hidden=192, depth=8, n_fourier=64), 16384),
    "PointNet": (dict(hidden=192, global_dim=384, n_global=8192), 16384),
    "CNN3D": (dict(grid=48, base=24, hidden=192), 32768),
    "FNO3D": (dict(grid=48, width=32, modes=12, layers=4, hidden=192), 32768),
    "GraphSAGE": (dict(hidden=128, fanout=12), 8192),
    "DGCNN": (dict(hidden=128, fanout=12), 8192),
    "GAT": (dict(hidden=128, fanout=12, heads=4), 8192),
    "Transolver": (dict(hidden=192, layers=6, slices=48, heads=6), 16384),
    "GINO": (dict(grid=48, enc=48, width=32, modes=12, layers=4, hidden=192), 32768),
    "UFNO3D": (dict(grid=48, enc=48, width=32, modes=12, layers=4, hidden=192), 32768),
    "AFNO3D": (dict(grid=48, enc=48, width=64, layers=6, blocks=8, hidden=192), 32768),
    "DeepONet": (dict(basis=128, hidden=256, n_branch=8192), 16384),
    "PTv3": (dict(hidden=128, layers=6, heads=4, patch=512), 16384),
    "GNOT": (dict(hidden=128, layers=6, heads=4, experts=3), 16384),
    "Galerkin": (dict(hidden=128, layers=6, heads=4), 16384),
    "UPT": (dict(hidden=128, supernodes=512, k=32, layers=6, heads=4), 16384),
    "MeshGraphNet": (dict(hidden=96, steps=6, fanout=8, block=8192), 8192),
    "BSMSGNN": (dict(hidden=96, levels=3, ratio=8, fanout=8, block=8192), 8192),
}
# Warped, per-step budget (565 train chunks/epoch): old nine keep their existing architecture so that their
# trained checkpoints are reused; the ten new models use BIG but with caps that keep a from-scratch run ~6 h
# (FG4 100 + PINN 35 + 7x10 + 10x10 min + ~45 min eval/videos). With checkpoints reused it is ~1.5 h.
WARPED_BUDGET = {
    "PINN": dict(epochs=22, time_budget_min=35, max_val_chunks=20, train_eval_chunks=4),
}
WARPED_LIGHT = dict(epochs=45, time_budget_min=10, max_val_chunks=24, train_eval_chunks=6)
WARPED_NEWCAP = dict(epochs=30, time_budget_min=10, max_val_chunks=24, train_eval_chunks=6)
AHMED = dict(epochs=80, time_budget_min=10, max_val_chunks=0, train_eval_chunks=8)  # 1 step / case / epoch


def _node(nid, kind, x, y, label, **data):
    return {"id": nid, "type": kind, "position": {"x": x, "y": y}, "data": {"label": label, "category": kind, **data}}


def build(name: str, task: str, epochs, seed: int, reuse: bool) -> dict:
    ahmed = task == "ahmed"
    models = OLD9 + NEW10 if ahmed else ["FiniteGraphV4"] + OLD9 + NEW10
    fmt = "AhmedML-Surface" if ahmed else "Warped-IFW"
    ncols, dx, dy, x0 = 2, 380, 150, 800
    rows = (len(models) + ncols - 1) // ncols
    mid = (rows - 1) * dy / 2
    nodes = [
        _node("digester", "input", 0, mid, f"3D Field Digester  [{fmt}]", inputKind="3d_field", source="",
              fileName="", columns=[], features=[], labels=[],
              hyperparams={"format_mode": fmt, "data_dir": "data/ahmedml" if ahmed else "data/warped-ifw"}),
        _node("split", "feature_engineering", 340, mid + 20, "Dataset Split  [70/15/15]", method="DatasetSplit",
              hyperparams={"data_kind": "3d_field", "train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15,
                           "stratify_by_geometry": True, "fit_stats": True}),
    ]
    edges = [{"id": "e_dig", "source": "digester", "target": "split", "sourceHandle": None, "targetHandle": None}]
    ex = x0 + ncols * dx + 60
    post = [
        ("report", "Benchmark Report", "benchmark_report", {
            "title": "AhmedML surface benchmark" if ahmed else "3D field model benchmark",
            "samples": "0, 5, 10" if ahmed else "1, 50, 80", "plane": "xz", "slice_idx": 1,
            "quantity": "velocity_magnitude", "report_theme": "dark", "video_layout": "row", "embed_media": True}),
        ("train_exp", "Training Explorer", "training_explorer", {}),
        ("err_exp", "Error Explorer", "error_explorer", {}),
    ]
    if not ahmed:
        post.append(("slice_exp", "Slice Explorer", "slice_explorer", {
            "case_index": 0, "plane": "xz", "resolution": 3, "slice_idx": 1,
            "quantity": "velocity_magnitude", "time_step": 4}))
    for k, (pid, lab, kind, hp) in enumerate(post):
        nodes.append(_node(pid, "postprocessing", ex, mid - 150 + k * 200, lab, postprocessingKind=kind, hyperparams=hp))
    for i, m in enumerate(models):
        if m == "FiniteGraphV4":
            hp = dict(FG4_HP)
        else:
            hp = dict(default_hyperparams(m))
            if ahmed:
                arch, n = BIG[m]
                hp.update(arch, train_nodes_per_step=n, **AHMED, mom_weight=0.0, div_weight=0.0, enstrophy_weight=0.0)
            elif m in NEW10:
                arch, n = BIG[m]
                hp.update(arch, train_nodes_per_step=n, **WARPED_NEWCAP)
            else:
                hp.update(WARPED_BUDGET.get(m, WARPED_LIGHT))
        hp.update(seed=seed, device="auto", reuse_checkpoint=reuse)
        if epochs:                                       # quick-test override
            hp.update(epochs=epochs, time_budget_min=0)
        nid = f"reg_{m.lower()}"
        nodes.append(_node(nid, "regressor", x0 + (i % ncols) * dx, (i // ncols) * dy, LABEL[m],
                           model=m, role="final", hyperparams=hp))
        edges.append({"id": f"e_s_{nid}", "source": "split", "target": nid, "sourceHandle": None, "targetHandle": None})
        for pid, _, kind, _ in post:
            edges.append({"id": f"e_{nid}_{pid}", "source": nid, "target": pid, "sourceHandle": None, "targetHandle": None})
    return {"name": name, "nodes": nodes, "edges": edges, "data_files": {}}


# Long CNN3D run on AhmedML. Derived from the 80-epoch benchmark run (grid 48, lr 5e-4): it was still improving
# when the 10 min cap stopped it after 29 epochs (val 0.2034 -> 0.0754, train_eval > val, i.e. under-fitted, not
# over-fitted), so: same architecture, higher lr with warm-up, no time cap, cosine over the full horizon,
# early stopping as safety net. A new seed gives a new checkpoint key and leaves the 80-epoch run untouched.
LONG_CNN3D = dict(epochs=6000, lr=1e-3, weight_decay=1e-4, warmup_epochs=100, early_stopping_patience=800,
                  time_budget_min=0, max_val_chunks=12, train_eval_chunks=4, progress_every=100,
                  reuse_checkpoint=False, seed=43)


# Long FNO3D run (~20 h). 80-epoch run: 56.7 M params, best val 0.0740 at epoch 24 then flat/rising (0.0742 -> 0.0753),
# train_eval < val (gap +0.09) => capacity is not the limit, over-fitting is. So: lower lr (spectral weights),
# much stronger weight decay + dropout, long cosine; ~14 s/epoch with the reduced validation -> 5000 epochs ~ 20 h.
LONG_FNO3D = dict(epochs=5000, lr=3e-4, weight_decay=1e-3, dropout=0.1, warmup_epochs=100,
                  early_stopping_patience=600, time_budget_min=0, max_val_chunks=12, train_eval_chunks=4,
                  progress_every=100, reuse_checkpoint=False, seed=43)


def build_long_cnn3d(name: str, model: str = "CNN3D", hp: dict | None = None, title: str | None = None) -> dict:
    hp = hp or LONG_CNN3D
    rid = f"reg_{model.lower()}"
    wf = build(name, "ahmed", None, 43, False)
    keep = {"digester", "split", rid, "report", "train_exp", "err_exp"}
    wf["nodes"] = [n for n in wf["nodes"] if n["id"] in keep]
    wf["edges"] = [e for e in wf["edges"] if e["source"] in keep and e["target"] in keep]
    mid = 0
    for n in wf["nodes"]:
        if n["id"] == rid:
            n["position"] = {"x": 800, "y": mid}
            n["data"]["hyperparams"].update(hp)
        elif n["id"] == "report":
            n["data"]["hyperparams"]["title"] = title or "CNN3D long run (AhmedML surface)"
            n["position"] = {"x": 1200, "y": -150}
        elif n["id"] in ("train_exp", "err_exp"):
            n["position"] = {"x": 1200, "y": 50 if n["id"] == "train_exp" else 250}
        elif n["id"] == "digester":
            n["position"] = {"x": 0, "y": mid}
        elif n["id"] == "split":
            n["position"] = {"x": 340, "y": mid + 20}
    return wf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None, help="override epochs of every model (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-reuse", action="store_true")
    ap.add_argument("--outdir", default=str(ROOT))
    a = ap.parse_args()
    for fname, task in (("001_Warped_Dataset", "warped"), ("002_AhmedML_Dataset", "ahmed")):
        out = Path(a.outdir) / f"{fname}.pkl"
        wf = build(fname, task, a.epochs, a.seed, not a.no_reuse)
        with open(out, "wb") as fh:
            pickle.dump(wf, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print("wrote", out, f"({sum(n['type'] == 'regressor' for n in wf['nodes'])} models)")
    out = Path(a.outdir) / "003_CNN3D_Long.pkl"
    with open(out, "wb") as fh:
        pickle.dump(build_long_cnn3d("003_CNN3D_Long"), fh, protocol=pickle.HIGHEST_PROTOCOL)
    print("wrote", out, "(CNN3D long run)")
    out = Path(a.outdir) / "004_FNO3D_Long.pkl"
    with open(out, "wb") as fh:
        pickle.dump(build_long_cnn3d("004_FNO3D_Long", "FNO3D", LONG_FNO3D, "FNO3D long run (AhmedML surface)"), fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    print("wrote", out, "(FNO3D long run)")
