"""Finite Graph postprocessing: render ground-truth / prediction / |error|
slice videos for one warped-ifw chunk with a trained checkpoint.

Used by the *Field Slice Video* pipeline node
(:mod:`src.backend.postprocessing.field_slice_video`). Output files are
written to ``proj_dir/finite_graph_reports/``.
"""
from __future__ import annotations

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
    cls, default_ckpt = MODEL_REGISTRY.get(name, MODEL_REGISTRY["fg4"])
    if ckpt_path is None:
        ckpt_path = core.CKPT_DIR / default_ckpt
    if ckpt_path is not None and Path(ckpt_path).is_file():
        from .models.baselines import CLASS_BY_NAME
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("model_class")
        if saved in CLASS_BY_NAME:
            model, stats = core.load_ckpt_and_build(ckpt_path, CLASS_BY_NAME[saved], device=device)
            model.eval()
            return model, stats
    if cls is FiniteGraphModelV4:
        # Checkpoints are saved from the inference wrapper: its config holds the
        # model kwargs plus wrapper kwargs, and its weights carry a "model." prefix.
        import inspect
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = dict(ckpt.get("model_config", {}))
        model_keys = set(inspect.signature(FiniteGraphModelV4.__init__).parameters) - {"self"}
        inner = FiniteGraphModelV4(**{k: v for k, v in cfg.items() if k in model_keys})
        wrapper_kw = {k: v for k, v in cfg.items() if k in ("k_pool", "inference_batch")}
        model = FiniteGraphInferenceWrapperV4(inner, **wrapper_kw)
        sd = ckpt["state_dict"]
        if not any(k.startswith("model.") for k in sd):
            sd = {f"model.{k}": v for k, v in sd.items()}
        model.load_state_dict(sd)
        s = ckpt["stats"]
        stats = core.Stats(s["feat_mean"], s["feat_std"], s["resid_mean"], s["resid_std"])
        model.set_stats(stats.feat_mean, stats.feat_std)
        model.to(device)
    else:
        model, stats = core.load_ckpt_and_build(ckpt_path, cls, device=device)
    model.eval()
    return model, stats


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

# Figure palettes. "dark" matches the app's dark theme (--surface / --text).
_THEMES = {
    "dark": {
        "bg": "#111827", "fg": "#e2e8f0", "grid": "#475569",
        "body_fill": "#0b1120", "body_edge": "#e2e8f0",
    },
    "light": {
        "bg": "#ffffff", "fg": "#111111", "grid": "#888888",
        "body_fill": "#ffffff", "body_edge": "#000000",
    },
}


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _render_frame(
    grid_h, grid_v, field_gt, field_pred, body_mask, bodies,
    title: str, levels, err_levels, axname_h: str, axname_v: str,
    quantity: str, theme: str = "dark", layout: str = "row",
):
    pal = _THEMES.get(theme, _THEMES["dark"])
    rc = {
        "figure.facecolor": pal["bg"], "axes.facecolor": pal["bg"],
        "savefig.facecolor": pal["bg"], "text.color": pal["fg"],
        "axes.labelcolor": pal["fg"], "axes.edgecolor": pal["grid"],
        "xtick.color": pal["fg"], "ytick.color": pal["fg"],
    }
    with plt.rc_context(rc):
        return _render_frame_themed(
            grid_h, grid_v, field_gt, field_pred, body_mask, bodies,
            title, levels, err_levels, axname_h, axname_v, quantity, pal, layout,
        )


def _render_frame_themed(
    grid_h, grid_v, field_gt, field_pred, body_mask, bodies,
    title, levels, err_levels, axname_h, axname_v, quantity, pal, layout,
):
    if layout == "column":
        fig, axes = plt.subplots(3, 1, figsize=(7.5, 15), constrained_layout=True)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    gts = [field_gt.copy(), field_pred.copy(), np.abs(field_pred - field_gt)]
    labels = ["ground truth", "prediction", "|error|"]
    cmaps = ["turbo", "turbo", "coolwarm"]
    lvls_list = [levels, levels, err_levels]

    for ax, data, label, cmap, lvls in zip(axes, gts, labels, cmaps, lvls_list):
        data[body_mask] = np.nan
        im = ax.contourf(grid_h, grid_v, data, levels=lvls, cmap=cmap, extend="both")
        for _, hull in bodies:
            ax.fill(hull[:, 0], hull[:, 1], color=pal["body_fill"], zorder=3)
            ax.plot(hull[:, 0], hull[:, 1], "-", color=pal["body_edge"], lw=0.8, zorder=4)
        ax.set_xlabel(axname_h)
        ax.set_ylabel(axname_v)
        ax.set_title(f"{label} [{quantity}]")
        ax.set_aspect("equal")
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.outline.set_edgecolor(pal["grid"])
        cb.ax.yaxis.set_tick_params(color=pal["fg"], labelcolor=pal["fg"])

    fig.suptitle(title, fontsize=11, color=pal["fg"])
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
        padded = np.empty((nh, nw, frame.shape[2]), dtype=frame.dtype)
        padded[:] = (*_hex_rgb(pal["bg"]), 255)[: frame.shape[2]]
        padded[:h, :w] = frame
        frame = padded
    return frame


_PRED_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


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
    data_dir: Path | str = core.DATA_DIR,
    theme: str = "dark",
    layout: str = "row",
    use_cache: bool = False,
    frame_indices: list[int] | None = None,
    return_frames: bool = False,
) -> Path | list[np.ndarray]:
    """Render a single-case comparison video and return the output path.

    ``theme`` is ``"dark"`` or ``"light"``; ``layout`` is ``"row"`` (panels side
    by side) or ``"column"`` (stacked). With ``use_cache`` an existing file that
    is newer than the checkpoint is returned without re-rendering.
    """
    if theme not in _THEMES:
        raise ValueError(f"unknown theme {theme!r}")
    if layout not in ("row", "column"):
        raise ValueError(f"unknown layout {layout!r}")
    ext0 = fmt.lstrip(".").lower()
    out0 = Path(out_dir) / f"{model_name}_{case}_{plane}_s{slice_idx}_{quantity}_{theme}_{layout}.{ext0}"
    if use_cache and not return_frames and out0.is_file() and ckpt_path and out0.stat().st_mtime > Path(ckpt_path).stat().st_mtime:
        return out0

    # Locate the chunk
    chunks = core.list_chunks(data_dir)
    want = f"{case}.npz" if not case.endswith(".npz") else case
    try:
        cref = next(c for c in chunks if c.path.name == want)
    except StopIteration:
        raise ValueError(f"Chunk '{case}' not found in {data_dir}")

    # Inference
    cache_key = (str(ckpt_path), Path(ckpt_path).stat().st_mtime if ckpt_path else 0.0, cref.path.name)
    if cache_key in _PRED_CACHE:                          # interactive explorers re-render often
        v_pred, v_true = _PRED_CACHE[cache_key]
    else:
        model, stats = load_model(model_name, device, ckpt_path=ckpt_path)
        v_pred_t, v_true_t = core.predict_chunk(model, cref, stats, device=device)
        v_pred = v_pred_t.numpy()                         # (5, N, 3)
        v_true = v_true_t.numpy()
        del model
        _PRED_CACHE[cache_key] = (v_pred, v_true)
        while len(_PRED_CACHE) > 8:
            _PRED_CACHE.pop(next(iter(_PRED_CACHE)))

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
        raise ValueError(f"Slice has only {mask.sum()} points")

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
    for ti in (frame_indices if frame_indices is not None else range(n_frames)):
        ti = max(0, min(int(ti), n_frames - 1))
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
            _AX_NAMES[ax_h], _AX_NAMES[ax_v], quantity, theme, layout,
        ))

    if return_frames:
        return frames
    ext = fmt.lstrip(".").lower()
    if ext not in ("mp4", "gif"):
        raise ValueError(f"unsupported fmt {fmt!r} (use 'mp4' or 'gif')")
    out = out0
    out.parent.mkdir(parents=True, exist_ok=True)
    if ext == "gif":
        iio.imwrite(str(out), frames, duration=int(1000 / fps), loop=0)
    else:
        iio.imwrite(str(out), frames, fps=fps)
    return out
