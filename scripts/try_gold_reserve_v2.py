"""
Load the pre-trained SurroMod GFF v6 model and run predictions on
warped-ifw data, producing animated GIFs that show ground truth,
prediction, and absolute error side-by-side (like the FieldSliceVideo
node in SurroMod).

Usage:
    python gram_repo/try_gold_reserve.py [--data-dir DATA_DIR] [--num-samples N] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import torch

# ── Make the gram_repo/models importable ─────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import SurromodGffEpoch20 as SurromodGffEpoch10  # noqa: E402


# ── Visualisation helpers (self-contained, adapted from FieldSlicePlot) ──────

def _detect_body_polygons(pts_2d, airfoil_local_mask):
    from matplotlib.path import Path as MplPath
    from scipy.spatial import ConvexHull
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors

    af_pts = pts_2d[airfoil_local_mask]
    if len(af_pts) < 10:
        return []
    nn = NearestNeighbors(n_neighbors=2).fit(af_pts)
    d1 = nn.kneighbors(af_pts)[0][:, 1]
    eps = float(np.median(d1) * 15)
    labels = DBSCAN(eps=eps, min_samples=5).fit_predict(af_pts)
    bodies = []
    for lab in sorted(set(labels) - {-1}):
        cluster = af_pts[labels == lab]
        if len(cluster) < 10:
            continue
        try:
            hull = ConvexHull(cluster)
        except Exception:
            continue
        hull_pts = cluster[hull.vertices]
        hull_pts_closed = np.vstack([hull_pts, hull_pts[:1]])
        bodies.append((MplPath(hull_pts_closed), hull_pts_closed))
    return bodies


def _apply_body_mask(grid_h, grid_v, bodies):
    grid_pts = np.column_stack([grid_h.ravel(), grid_v.ravel()])
    mask = np.zeros(grid_h.shape, dtype=bool)
    for body_path, _ in bodies:
        mask |= body_path.contains_points(grid_pts).reshape(grid_h.shape)
    return mask


def _render_mesh_faithful(ax, pts_2d, values, bodies, body_mask, grid_h,
                          grid_v, vmin, vmax, cmap, contour_levels=20,
                          body_outline_lw=1.0):
    from scipy.interpolate import griddata

    grid_vals = griddata(pts_2d, values, (grid_h, grid_v), method="linear")
    grid_vals[body_mask] = np.nan
    if np.any(np.isnan(grid_vals)):
        nearest = griddata(pts_2d, values, (grid_h, grid_v), method="nearest")
        grid_vals = np.where(np.isnan(grid_vals), nearest, grid_vals)
        grid_vals[body_mask] = np.nan

    levels = np.linspace(vmin, vmax, max(contour_levels, 2))
    mappable = ax.contourf(grid_h, grid_v, grid_vals, levels=levels,
                           cmap=cmap, extend="both")
    for _, hull_pts_closed in bodies:
        ax.fill(hull_pts_closed[:, 0], hull_pts_closed[:, 1],
                color="white", zorder=3)
        ax.plot(hull_pts_closed[:, 0], hull_pts_closed[:, 1],
                "k-", linewidth=body_outline_lw, zorder=4)
    ax.set_aspect("equal")
    return mappable


def _extract_magnitude(vel):
    return np.linalg.norm(vel, axis=-1)


def render_sample_gif(pos, pred_vel, tgt_vel, idcs_airfoil, title_prefix,
                      out_path, slice_plane="xz", slice_quantile=0.5,
                      grid_res=400, colormap="turbo", error_colormap="hot",
                      fps=2):
    """Render an animated GIF comparing ground truth, prediction, error."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    # Axis mapping
    plane_map = {"xy": ((0, 1), 2), "yz": ((1, 2), 0), "xz": ((0, 2), 1)}
    (ax0, ax1), slice_axis = plane_map.get(slice_plane, ((0, 2), 1))
    ax_labels = {"xy": ("x", "y"), "yz": ("y", "z"), "xz": ("x", "z")}[slice_plane]

    # Determine slice coord
    slice_coord = float(np.quantile(pos[:, slice_axis], slice_quantile))
    span = pos[:, slice_axis].max() - pos[:, slice_axis].min()
    tol = max(span * 0.02, 1e-6)
    mask = np.abs(pos[:, slice_axis] - slice_coord) < tol
    if mask.sum() < 50:
        mask = np.abs(pos[:, slice_axis] - slice_coord) < tol * 3
    if mask.sum() < 10:
        print(f"  WARNING: only {mask.sum()} points in slice, skipping.")
        return None

    pts_2d = pos[mask][:, [ax0, ax1]]

    # Airfoil local mask
    if idcs_airfoil is not None and len(idcs_airfoil) > 0:
        af_set = set(int(i) for i in idcs_airfoil)
        local_idcs = np.where(mask)[0]
        airfoil_local = np.array([i in af_set for i in local_idcs])
    else:
        airfoil_local = np.zeros(mask.sum(), dtype=bool)

    bodies = _detect_body_polygons(pts_2d, airfoil_local)
    xi = np.linspace(pts_2d[:, 0].min(), pts_2d[:, 0].max(), grid_res)
    yi = np.linspace(pts_2d[:, 1].min(), pts_2d[:, 1].max(), grid_res)
    grid_h, grid_v = np.meshgrid(xi, yi)
    body_mask_grid = _apply_body_mask(grid_h, grid_v, bodies)

    T_out = pred_vel.shape[0]

    # Global colour range
    all_gt = np.concatenate([_extract_magnitude(tgt_vel[t][mask]) for t in range(T_out)])
    all_pr = np.concatenate([_extract_magnitude(pred_vel[t][mask]) for t in range(T_out)])
    all_err = np.abs(all_gt - all_pr)
    vmin = float(np.nanmin([np.nanmin(all_gt), np.nanmin(all_pr)]))
    vmax = float(np.nanmax([np.nanmax(all_gt), np.nanmax(all_pr)]))
    emax = float(np.nanmax(all_err)) or 1e-6

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colorbars_added = [False]

    def _render_frame(frame):
        for ax in axes:
            ax.cla()
        gt_vals = _extract_magnitude(tgt_vel[frame][mask])
        pr_vals = _extract_magnitude(pred_vel[frame][mask])
        err_vals = np.abs(gt_vals - pr_vals)

        for ax, vals, title, vm, vx, cmap in zip(
            axes,
            [gt_vals, pr_vals, err_vals],
            ["Ground Truth", "Prediction", "Absolute Error"],
            [vmin, vmin, 0.0],
            [vmax, vmax, emax],
            [colormap, colormap, error_colormap],
        ):
            mp = _render_mesh_faithful(ax, pts_2d, vals, bodies, body_mask_grid,
                                       grid_h, grid_v, vm, vx, cmap)
            ax.set_xlabel(ax_labels[0])
            ax.set_ylabel(ax_labels[1])
            ax.set_title(title, fontsize=11)
            if not colorbars_added[0]:
                plt.colorbar(mp, ax=ax, shrink=0.8)

        colorbars_added[0] = True
        phase = "INPUT" if frame == 0 else "FORECAST"
        phase_color = "steelblue" if frame == 0 else "firebrick"
        fig.suptitle(f"{title_prefix}  |  t={frame+1}/{T_out}  [{phase}]",
                     fontsize=12, color=phase_color)
        plt.tight_layout()
        return []

    # Save individual frames as PNGs
    pic_dir = Path(out_path).parent / "pictures"
    pic_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(out_path).stem
    for frame in range(T_out):
        _render_frame(frame)
        frame_path = pic_dir / f"{stem}_t{frame+1}.png"
        fig.savefig(str(frame_path), dpi=150, bbox_inches="tight")
    print(f"  Saved {T_out} frame(s) to {pic_dir}/")

    # Save animated GIF
    _render_frame(0)
    anim = FuncAnimation(fig, _render_frame, frames=T_out, interval=500, blit=False)
    anim.save(str(out_path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    return str(out_path)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run GFF v6 on warped-ifw and produce comparison GIFs")
    parser.add_argument("--data-dir", type=str,
                        default=str(_REPO_ROOT / "data" / "warped-ifw" / "gold_reserve_test"),
                        help="Directory containing .npz files")
    parser.add_argument("--num-samples", type=int, default=3,
                        help="Number of random samples to visualise")
    parser.add_argument("--out-dir", type=str,
                        default=str(Path(__file__).resolve().parent),
                        help="Output directory for GIFs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-res", type=int, default=400,
                        help="Contourf grid resolution")
    parser.add_argument("--fps", type=int, default=2,
                        help="Frames per second in GIF")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover data files
    data_dir = Path(args.data_dir)
    npz_files = sorted(data_dir.glob("*.npz"))
    if not npz_files:
        print(f"ERROR: no .npz files found in {data_dir}")
        sys.exit(1)
    print(f"Found {len(npz_files)} samples in {data_dir}")

    # Pick random subset
    rng = np.random.RandomState(args.seed)
    chosen_idx = rng.choice(len(npz_files), size=min(args.num_samples, len(npz_files)), replace=False)
    chosen_files = [npz_files[i] for i in chosen_idx]

    # Load model
    print("Loading SurromodGffEpoch10 model ...")
    model = SurromodGffEpoch10()
    print(f"  Model on device: {model._device}")

    # Run inference + render for each sample
    gif_paths = []
    for fi, fpath in enumerate(chosen_files):
        fname = fpath.stem  # e.g. "1025_22-1"
        print(f"\n[{fi+1}/{len(chosen_files)}] Processing {fname} ...")

        data = np.load(str(fpath))
        pos = data["pos"].astype(np.float32)             # (N, 3)
        vel_in = data["velocity_in"].astype(np.float32)   # (T_in, N, 3)
        vel_out = data["velocity_out"].astype(np.float32) # (T_out, N, 3)
        idcs_airfoil = data["idcs_airfoil"].astype(np.int64)
        t_grid = data["t"].astype(np.float32)             # (10,)

        N = pos.shape[0]
        print(f"  N={N}, T_in={vel_in.shape[0]}, T_out={vel_out.shape[0]}, "
              f"airfoil={len(idcs_airfoil)}")

        # Prepare batched inputs (B=1)
        pos_t = torch.from_numpy(pos).unsqueeze(0)            # (1, N, 3)
        vel_in_t = torch.from_numpy(vel_in).unsqueeze(0)      # (1, T_in, N, 3)
        t_t = torch.from_numpy(t_grid).unsqueeze(0)           # (1, 10)
        af_t = [torch.from_numpy(idcs_airfoil)]               # list of (K,)

        print("  Running inference ...")
        pred = model(t_t, pos_t, af_t, vel_in_t)  # (1, T_out, N, 3)
        pred_np = pred[0].numpy().astype(np.float32)  # (T_out, N, 3)

        # Compute global metrics
        mag_gt = np.linalg.norm(vel_out, axis=-1)   # (T_out, N)
        mag_pr = np.linalg.norm(pred_np, axis=-1)
        mae = np.mean(np.abs(mag_gt - mag_pr))
        rmse = np.sqrt(np.mean((mag_gt - mag_pr) ** 2))
        print(f"  MAE={mae:.4f}  RMSE={rmse:.4f}")

        # Parse sim_id and window_id from filename
        parts = fname.split("-")
        window_id = parts[-1] if len(parts) > 1 else "0"
        sim_id = parts[0] if len(parts) > 1 else fname

        # Render GIF
        uid = uuid.uuid4().hex[:8]
        gif_path = out_dir / f"gold_reserve_{fname}_{uid}.gif"
        print(f"  Rendering GIF → {gif_path}")
        result = render_sample_gif(
            pos=pos,
            pred_vel=pred_np,
            tgt_vel=vel_out,
            idcs_airfoil=idcs_airfoil,
            title_prefix=f"sim={sim_id} win={window_id}",
            out_path=gif_path,
            grid_res=args.grid_res,
            fps=args.fps,
        )
        if result:
            gif_paths.append(result)
            print(f"  ✓ Saved {gif_path}")
        else:
            print(f"  ✗ Skipped (insufficient slice points)")

    print(f"\nDone. Generated {len(gif_paths)} GIF(s) in {out_dir}/")
    for p in gif_paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
