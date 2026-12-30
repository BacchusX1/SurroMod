"""Streaming reader for the AhmedML ``volume_<i>.vtu`` files (5.6 GB, raw base64, no compression).

The files are written by a non-standard writer: the ``Points`` DataArray holds the point array
*and* the (untagged) connectivity block back to back. Loading them with VTK needs >10 GB RAM, so
this module memory-maps the file and decodes only what it needs (~1.2 GB peak):

    points (P,3) f32 | connectivity (sum of cell sizes) i32 | offsets (C,) i32 | cell arrays
    (nutMean, pMean, static(p)_coeffMean, UMean (C,3), UPrime2Mean (C,6)) -- all *cell* data.

``convert_volume`` samples ``n`` cells uniformly (grid cells are small near the body, so this
concentrates points where the flow is interesting), computes the cell centres from their vertices
and stores ``pos, u, p, wall_dist`` (distance to the stored surface sample, if available).
"""
from __future__ import annotations

import base64
import mmap
import re
from pathlib import Path

import numpy as np

_CHUNK = 48 * 1024 * 1024  # base64 chars per decode step (multiple of 4)


def _b64_decode_into(mm, start: int, n_bytes_total: int) -> np.ndarray:
    """Decode ``n_bytes_total`` raw bytes of base64 text starting at ``start`` (chunked)."""
    out = np.empty(n_bytes_total, np.uint8)
    n_chars = 4 * ((n_bytes_total + 2) // 3)
    pos, w = start, 0
    while pos < start + n_chars:
        end = min(pos + _CHUNK, start + n_chars)
        raw = base64.b64decode(mm[pos:end])
        out[w:w + len(raw)] = np.frombuffer(raw, np.uint8)
        w += len(raw)
        pos = end
    return out


def read_block(mm, start: int, dtype) -> tuple[np.ndarray, int]:
    """Read one ``[uint64 nbytes][payload]`` block; returns (array, char offset after the block)."""
    head = base64.b64decode(mm[start:start + 12])  # 9 raw bytes -> 8-byte header (+1 data byte)
    nbytes = int(np.frombuffer(head[:8], np.uint64)[0])
    raw = _b64_decode_into(mm, start, 8 + nbytes)[8:]
    n_chars = 4 * ((8 + nbytes + 2) // 3)
    return raw.view(dtype), start + n_chars


def _tag_blocks(mm) -> dict[str, tuple[int, str, int]]:
    """name -> (char offset of the base64 body, numpy dtype str, components)."""
    out = {}
    tmap = {"Float32": "<f4", "Int32": "<i4", "UInt8": "u1", "Float64": "<f8", "Int64": "<i8"}
    for m in re.finditer(rb"<DataArray type='(\w+)' Name='([^']+)'(?: NumberOfComponents='(\d+)')?[^>]*>\n?", mm):
        out[m.group(2).decode()] = (m.end(), tmap[m.group(1).decode()], int(m.group(3) or 1))
    return out


def convert_volume(vtu: Path, surface_npz: Path | None, dst: Path, n: int, seed: int) -> None:
    f = open(vtu, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        tags = _tag_blocks(mm)
        off_pts, _, _ = tags["Points"]
        pts_flat, nxt = read_block(mm, off_pts, np.float32)
        points = pts_flat.reshape(-1, 3)
        conn, _ = read_block(mm, nxt, np.int32)             # untagged second block
        offsets, _ = read_block(mm, tags["offsets"][0], np.int32)
        n_cells = len(offsets)
        if int(offsets[-1]) != len(conn):
            raise RuntimeError(f"connectivity size {len(conn)} != offsets[-1] {offsets[-1]}")

        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_cells, size=min(n, n_cells), replace=False))
        starts = np.concatenate([[0], offsets[:-1]])[idx].astype(np.int64)
        sizes = (offsets[idx] - starts).astype(np.int64)
        centres = np.empty((len(idx), 3), np.float32)
        for k in np.unique(sizes):                           # vectorised per cell size
            sel = np.flatnonzero(sizes == k)
            vid = conn[starts[sel][:, None] + np.arange(k)[None, :]]
            centres[sel] = points[vid].mean(axis=1)
        del conn, points, pts_flat

        def cell_array(name: str) -> np.ndarray:
            body, dt, comp = tags[name]
            a, _ = read_block(mm, body, np.dtype(dt))
            a = a.reshape(-1, comp) if comp > 1 else a
            if len(a) != n_cells:
                raise RuntimeError(f"{name}: {len(a)} values for {n_cells} cells")
            return np.array(a[idx])

        p = cell_array("pMean")
        u = cell_array("UMean")
        dist = np.zeros(len(idx), np.float32)
        if surface_npz is not None and Path(surface_npz).exists():
            from scipy.spatial import cKDTree
            sp = np.load(surface_npz)["pos"]
            dist = cKDTree(sp).query(centres, workers=4)[0].astype(np.float32)
        np.savez_compressed(dst, pos=centres, u=u.astype(np.float32), p=p.astype(np.float32),
                            wall_dist=dist, n_cells=np.int64(n_cells))
    finally:
        mm.close()
        f.close()
