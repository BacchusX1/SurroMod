"""GRaM challenge postprocess: generate slice-video reports for a trained model.

Given a checkpoint (CNN / Graph / NO), loads a test chunk, runs inference,
and renders side-by-side isoplot videos (ground truth | prediction | |error|)
in the same style as data/analyze_data.ipynb.

Usage
-----
    python postprocess.py --model cnn  --case 1021_13-0
    python postprocess.py --model graph --case 1021_13-0 --plane xz
    python postprocess.py --model no    --case 1021_13-0 --quantity velocity_y

The output video is written to ./reports/<model>_<case>_<plane>_<quantity>.mp4.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.path import Path as MplPath
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from . import core
from .models.finite_graph_v4 import FiniteGraphModelV4, FiniteGraphInferenceWrapperV4


REPORTS_DIR = core.SURROMOD_ROOT / "proj_dir" / "finite_graph_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

_PLANE_AXES = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
_AX_NAMES = ["x", "y", "z"]


# ---------------------------------------------------------------------------
# Helpers (adapted from analyze_data.ipynb for visual parity)
# ---------------------------------------------------------------------------

def _slice_positions(pos: np.ndarray, axis: int, n: int) -> np.ndarray:
    lo, hi = float(pos[:, axis].min()), float(pos[:, axis].max())
    return np.linspace(lo, hi, n + 2)[1:-1]


def _body_polygons(
    pos: np.ndarray, idcs_airfoil: np.ndarray, mask: np.ndarray,
    ax_h: int, ax_v: int,
) -> list[tuple[MplPath, np.ndarray]]:
    """Cluster airfoil points in the slab and return convex hulls."""
    af_mask = mask & np.isin(np.arange(len(pos)), idcs_airfoil)
    if af_mask.sum() < 10:
        return []
    pts = np.column_stack([pos[af_mask, ax_h], pos[af_mask, ax_v]])
    nn = NearestNeighbors(n_neighbors=2).fit(pts)
    d1 = nn.kneighbors(pts)[0][:, 1]
    eps = float(np.median(d1) * 15)
    labels = DBSCAN(eps=eps, min_samples=5).fit_predict(pts)
    out = []
    for lab in sorted(set(labels) - {-1}):
        cluster = pts[labels == lab]
        if len(cluster) < 10:
            continue
        hull = ConvexHull(cluster)
        hull_pts = cluster[hull.vertices]
        hull_pts = np.vstack([hull_pts, hull_pts[:1]])
        out.append((MplPath(hull_pts), hull_pts))
    return out


def _scalar_field(vel: np.ndarray, quantity: str) -> np.ndarray:
    if quantity == "velocity_magnitude":
        return np.linalg.norm(vel, axis=-1)
    if quantity == "velocity_x":
        return vel[..., 0]
    if quantity == "velocity_y":
        return vel[..., 1]
    if quantity == "velocity_z":
        return vel[..., 2]
    raise ValueError(quantity)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    "fg4":   (FiniteGraphModelV4, "finite_graph_v4.pt"),
}


def load_model(
    name: str, device: str, ckpt_path: Path | str | None = None,
) -> tuple[torch.nn.Module, core.Stats]:
    cls, default_ckpt = MODEL_REGISTRY[name]
    if ckpt_path is None:
        ckpt_path = core.CKPT_DIR / default_ckpt
    model, stats = core.load_ckpt_and_build(ckpt_path, cls, device=device)
    if cls is FiniteGraphModelV4:
        model = FiniteGraphInferenceWrapperV4(model)
        model.set_stats(stats.feat_mean, stats.feat_std)
        model.to(device)
    model.eval()
    return model, stats


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _render_frame(
    grid_h, grid_v, field_gt, field_pred, body_mask, bodies,
    title: str, levels, err_levels, axname_h: str, axname_v: str,
    quantity: str,
):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    gts = [field_gt.copy(), field_pred.copy(), np.abs(field_pred - field_gt)]
    labels = ["ground truth", "prediction", "|error|"]
    cmaps = ["turbo", "turbo", "coolwarm"]
    lvls_list = [levels, levels, err_levels]

    for ax, data, label, cmap, lvls in zip(axes, gts, labels, cmaps, lvls_list):
        data[body_mask] = np.nan
        im = ax.contourf(grid_h, grid_v, data, levels=lvls, cmap=cmap, extend="both")
        for _, hull in bodies:
            ax.fill(hull[:, 0], hull[:, 1], color="white", zorder=3)
            ax.plot(hull[:, 0], hull[:, 1], "k-", lw=0.8, zorder=4)
        ax.set_xlabel(axname_h)
        ax.set_ylabel(axname_v)
        ax.set_title(f"{label} [{quantity}]")
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle(title, fontsize=11)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    frame = iio.imread(buf)
    h, w = frame.shape[:2]
    # pad to macro-block-16 multiple for mp4 encoders
    nh = (h + 15) // 16 * 16
    nw = (w + 15) // 16 * 16
    if (nh, nw) != (h, w):
        padded = np.zeros((nh, nw, frame.shape[2]), dtype=frame.dtype)
        padded[:h, :w] = frame
        frame = padded
    return frame


def render_case_video(
    model_name: str,
    case: str,
    *,
    plane: str = "xz",
    slice_idx: int = 1,           # 0-based index into slice_positions
    resolution: int = 3,          # number of slices
    quantity: str = "velocity_magnitude",
    iso_grid_res: int = 500,
    iso_levels: int = 20,
    fps: int = 4,
    fmt: str = "mp4",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    out_dir: Path = REPORTS_DIR,
    ckpt_path: Path | str | None = None,
) -> Path:
    """Render a single-case comparison video and return the output path."""
    # Locate the chunk
    chunks = core.list_chunks()
    want = f"{case}.npz" if not case.endswith(".npz") else case
    try:
        cref = next(c for c in chunks if c.path.name == want)
    except StopIteration:
        raise SystemExit(f"Chunk '{case}' not found in {core.DATA_DIR}")

    # Inference
    model, stats = load_model(model_name, device, ckpt_path=ckpt_path)
    v_pred_t, v_true_t = core.predict_chunk(model, cref, stats, device=device)
    v_pred = v_pred_t.numpy()                             # (5, N, 3)
    v_true = v_true_t.numpy()

    raw = dict(np.load(cref.path))
    pos = raw["pos"]
    idcs_airfoil = raw["idcs_airfoil"]
    t = raw["t"]

    # Forecast window only: 5 predicted vs. 5 ground-truth output steps.
    gt_series = v_true                                    # (5, N, 3)
    pred_series = v_pred                                  # (5, N, 3)
    n_frames = gt_series.shape[0]
    t_offset = t.shape[0] - n_frames                      # forecast starts here

    ax_h, ax_v, ax_n = _PLANE_AXES[plane]
    positions = _slice_positions(pos, ax_n, resolution)
    slice_val = float(positions[slice_idx])
    slab = (pos[:, ax_n].max() - pos[:, ax_n].min()) * 0.02
    mask = np.abs(pos[:, ax_n] - slice_val) < slab
    if mask.sum() < 50:
        raise SystemExit(f"Slice has only {mask.sum()} points")

    pts_h = pos[mask, ax_h]
    pts_v = pos[mask, ax_v]
    hi_h = np.linspace(pts_h.min(), pts_h.max(), iso_grid_res)
    hi_v = np.linspace(pts_v.min(), pts_v.max(), iso_grid_res)
    grid_h, grid_v = np.meshgrid(hi_h, hi_v)
    xy = np.column_stack([pts_h, pts_v])

    bodies = _body_polygons(pos, idcs_airfoil, mask, ax_h, ax_v)
    body_mask = np.zeros(grid_h.shape, dtype=bool)
    gpts = np.column_stack([grid_h.ravel(), grid_v.ravel()])
    for bp, _ in bodies:
        body_mask |= bp.contains_points(gpts).reshape(grid_h.shape)

    # Consistent colour scales across time
    gt_scal_all = _scalar_field(gt_series, quantity)
    pred_scal_all = _scalar_field(pred_series, quantity)
    vmin = float(min(gt_scal_all.min(), pred_scal_all.min()))
    vmax = float(max(gt_scal_all.max(), pred_scal_all.max()))
    levels = np.linspace(vmin, vmax, iso_levels)
    # Fixed error scale 0..5 with a blue-to-red diverging colormap so error
    # magnitudes are directly comparable across cases and models.
    err_levels = np.linspace(0.0, 5.0, iso_levels)

    frames = []
    for ti in range(n_frames):
        gt_vals = _scalar_field(gt_series[ti], quantity)[mask]
        pd_vals = _scalar_field(pred_series[ti], quantity)[mask]
        fgt = griddata(xy, gt_vals, (grid_h, grid_v), method="linear")
        fpd = griddata(xy, pd_vals, (grid_h, grid_v), method="linear")
        global_step = ti + t_offset
        title = (
            f"{model_name.upper()}  |  {case}  |  "
            f"{plane}-plane @ {_AX_NAMES[ax_n]}={slice_val:.3f}  |  "
            f"t={float(t[global_step]):.4f}  "
            f"[forecast  step {ti+1}/{n_frames}]"
        )
        frames.append(_render_frame(
            grid_h, grid_v, fgt, fpd, body_mask, bodies,
            title, levels, err_levels,
            _AX_NAMES[ax_h], _AX_NAMES[ax_v], quantity,
        ))

    ext = fmt.lstrip(".").lower()
    if ext not in ("mp4", "gif"):
        raise ValueError(f"unsupported fmt {fmt!r} (use 'mp4' or 'gif')")
    out = Path(out_dir) / f"{model_name}_{case}_{plane}_{quantity}.{ext}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if ext == "gif":
        iio.imwrite(str(out), frames, duration=int(1000 / fps), loop=0)
    else:
        iio.imwrite(str(out), frames, fps=fps)
    print(f"  saved: {out}  ({len(frames)} frames)")
    return out


# ---------------------------------------------------------------------------
# Per-model evaluation summary
# ---------------------------------------------------------------------------

def report(
    model_name: str,
    *,
    n_train: int = 10, n_val: int = 5, n_test: int = 5,
    case: str | None = None,
    plane: str = "xz",
    slice_idx: int = 1,
    quantity: str = "velocity_magnitude",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Compute aggregated test metrics and render a sample video."""
    _, _, test_sims = core.split_simulations(n_train, n_val, n_test)
    test_chunks = core.chunks_for_sims(test_sims)

    model, stats = load_model(model_name, device)
    m = core.evaluate(model, test_chunks, stats, torch.device(device))
    print(
        f"[{model_name}] test  rel_l2={m['rel_l2']:.4f}  "
        f"mae={m['mae']:.3f}  mse={m['mse']:.3f}"
    )

    if case is None:
        case = test_chunks[0].path.stem
    render_case_video(
        model_name, case,
        plane=plane, slice_idx=slice_idx, quantity=quantity, device=device,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_REGISTRY), default="cnn")
    ap.add_argument("--case", default=None, help="e.g. 1021_13-0 (without .npz)")
    ap.add_argument("--plane", choices=list(_PLANE_AXES), default="xz")
    ap.add_argument("--slice-idx", type=int, default=1)
    ap.add_argument(
        "--quantity",
        choices=["velocity_magnitude", "velocity_x", "velocity_y", "velocity_z"],
        default="velocity_magnitude",
    )
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-val", type=int, default=5)
    ap.add_argument("--n-test", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    report(
        args.model,
        n_train=args.n_train, n_val=args.n_val, n_test=args.n_test,
        case=args.case, plane=args.plane, slice_idx=args.slice_idx,
        quantity=args.quantity, device=args.device,
    )


if __name__ == "__main__":
    main()
