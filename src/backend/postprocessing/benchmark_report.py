"""
Benchmark Report
================
Compare several trained 3D-field regressors in one self-contained HTML page.

Connect any number of regressor nodes (Finite Graph v4, DNN, PINN, PointNet,
CNN3D, FNO3D, GraphSAGE, DGCNN, GAT, Transolver) that were fed by the *same*
Dataset Split. The report contains

a) scalar test metrics incl. skill vs. a persistence baseline, parameters,
   train / inference time,
b) a *learning-productivity* analysis (convergence, generalisation gap,
   stability, verdict) with training curves over epochs and wall-clock time,
c) accuracy breakdowns (forecast horizon, velocity component, wall-distance
   band, geometry), the per-chunk error distribution and paired significance
   tests (win-rate, bootstrap CI of the mean difference),
d) efficiency (Pareto plots), physical consistency (energy, divergence,
   vorticity) and the hyper-parameters, and
e) for each requested test sample a Field Slice Video of every model with the
   per-sample rel_l2 next to it.

Hyperparams
-----------
``samples``     comma/space separated indices into the test chunk list,
                e.g. ``"1, 50, 80"``
``plane``, ``slice_idx``, ``quantity``  slice settings (see Field Slice Video)
``report_theme`` ``dark`` | ``light`` – used for the videos *and* the page
``video_layout`` ``row`` | ``column`` – panel layout inside each video
``embed_media`` embed the gifs as base64 so the .html is one portable file
``title``       page heading

The page is written to ``proj_dir/finite_graph_reports/`` and served via
``GET /api/reports/{report_file}``.
"""

from __future__ import annotations

import base64
import html
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def parse_samples(value: Any) -> list[int]:
    """``"1, 50 80"`` → ``[1, 50, 80]`` (order kept, duplicates dropped)."""
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        items = re.split(r"[,\s;]+", str(value or "").strip())
    out: list[int] = []
    for it in items:
        if it == "":
            continue
        try:
            n = int(float(it))
        except ValueError:
            raise ValueError(f"Benchmark Report: invalid sample index {it!r}") from None
        if n not in out:
            out.append(n)
    return out or [0]


_PALETTE = ["#38bdf8", "#f472b6", "#a3e635", "#fbbf24", "#c084fc", "#fb7185", "#2dd4bf", "#fb923c", "#818cf8", "#e2e8f0", "#22c55e", "#f97316", "#06b6d4", "#e879f9", "#facc15", "#60a5fa", "#f87171", "#34d399", "#a78bfa", "#94a3b8"]

_CSS = """
:root{--bg:#0b1120;--panel:#111827;--fg:#e2e8f0;--mut:#94a3b8;--line:#1f2937;--acc:#38bdf8;--good:#a3e635;--bad:#f87171;--warn:#fbbf24}
.light{--bg:#f8fafc;--panel:#ffffff;--fg:#0f172a;--mut:#475569;--line:#e2e8f0;--acc:#0369a1;--good:#15803d;--bad:#b91c1c;--warn:#b45309}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}
main{max-width:1560px;margin:0 auto;padding:20px 24px 80px}
nav{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 24px;display:flex;gap:16px;flex-wrap:wrap;font-size:13px}
nav a{color:var(--mut);text-decoration:none}nav a:hover{color:var(--acc)}
h1{font-size:24px;margin:14px 0 4px}h2{font-size:17px;margin:38px 0 4px;border-bottom:1px solid var(--line);padding-bottom:6px;scroll-margin-top:50px}
.sub{color:var(--mut);font-size:12.5px;margin-top:4px}.lead{color:var(--mut);margin:4px 0 12px;max-width:1100px}
table{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-variant-numeric:tabular-nums}
th,td{padding:6px 11px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--mut);font-weight:600;font-size:12px;cursor:pointer;user-select:none}th:hover{color:var(--fg)}
td.best{color:var(--good);font-weight:700}tr.base td{color:var(--mut);font-style:italic}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:14px;margin-top:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.card h3{margin:0 0 6px;font-size:13px;color:var(--mut);font-weight:600}
svg.chart text{fill:var(--mut);font-size:10.5px}svg.chart .grid{stroke:var(--line);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--mut);margin-top:4px}
.legend i{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:middle;border-radius:2px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}
.grid img{width:100%;display:block;border-radius:6px;background:var(--bg)}
.cap{display:flex;justify-content:space-between;margin-bottom:6px;font-weight:600}
.cap span:last-child{color:var(--mut);font-weight:400;font-variant-numeric:tabular-nums}
.err{color:var(--bad);font-size:12px}
.pill{display:inline-block;padding:1px 9px;border-radius:99px;font-size:12px;font-weight:600;border:1px solid}
.v-converged{color:var(--good)}.v-under_trained,.v-flat,.v-unstable{color:var(--warn)}.v-overfitting,.v-no_learning{color:var(--bad)}
details{margin-top:10px}summary{cursor:pointer;color:var(--mut)}
.hpgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px;margin-top:8px}
.hpgrid pre{margin:0;font-size:11.5px;white-space:pre-wrap;color:var(--mut)}
"""

_JS = """
document.querySelectorAll('table.sortable').forEach(t=>{
 t.querySelectorAll('th').forEach((th,ci)=>th.addEventListener('click',()=>{
  const rows=[...t.tBodies[0].rows].filter(r=>!r.classList.contains('base')),asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
  const v=r=>{const x=r.cells[ci].dataset.v;return x===undefined?r.cells[ci].textContent:parseFloat(x)};
  rows.sort((a,b)=>{const x=v(a),y=v(b);return (typeof x==='number'&&!isNaN(x)&&!isNaN(y)?x-y:String(x).localeCompare(String(y)))*(asc?1:-1)});
  rows.forEach(r=>t.tBodies[0].appendChild(r));}));});
"""


def _fmt(v: float | None, spec: str = ".4g") -> str:
    return "–" if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(v, spec)


def _nz(v: Any) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


class BenchmarkReport:
    """Build a comparison HTML for all upstream regressors."""

    # Executor passes ``{"models": [...], **shared_inputs}`` instead of a merged dict.
    _consumes_regressors = True

    def __init__(self, hyperparams: dict[str, Any] | None = None) -> None:
        hp = hyperparams or {}
        self._samples = parse_samples(hp.get("samples", "0"))
        self._plane = str(hp.get("plane", "xz"))
        self._slice_idx = int(hp.get("slice_idx", 1))
        self._quantity = str(hp.get("quantity", "velocity_magnitude"))
        self._theme = str(hp.get("report_theme", "dark"))
        self._layout = str(hp.get("video_layout", "row"))
        self._embed = bool(hp.get("embed_media", True))
        self._title = str(hp.get("title", "3D field model benchmark"))
        self._videos = bool(hp.get("render_videos", True))

    # ------------------------------------------------------------------ run
    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        import torch

        from src.backend.finite_graph import core as fg_core
        from src.backend.finite_graph import postprocess as fg_pp
        from src.backend.finite_graph.run_summary import load_run_summary
        from src.backend.finite_graph.training_utils import learning_stats

        models: list[dict[str, Any]] = inputs.get("models") or []
        if not models:
            raise ValueError(
                "Benchmark Report: connect at least one trained regressor "
                "(Finite Graph v4, DNN, PINN, …) to this node."
            )
        test_chunks = inputs.get("test_chunks")
        if not test_chunks:
            raise ValueError("Benchmark Report: no test chunks from upstream (needs a Dataset Split).")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        n_test = len(test_chunks)
        self._task = str(inputs.get("task") or "warped-ifw")
        self._ahmed = self._task.startswith("ahmed")

        seen: dict[str, int] = {}
        for i, m in enumerate(models):
            base = m["label"]
            seen[base] = seen.get(base, 0) + 1
            if seen[base] > 1:
                m["label"] = f"{base} #{seen[base]}"
            m["color"] = _PALETTE[i % len(_PALETTE)]
            if not m.get("diagnostics"):                    # reused / older run → disk summary
                prev = load_run_summary(m["model_key"])
                if prev:
                    m["diagnostics"] = prev.get("diagnostics")
                    m["hyperparams"] = m.get("hyperparams") or prev.get("hyperparams")
            m["learning"] = learning_stats(m.get("training_history") or {}, m.get("diagnostics"))

        idxs = self._resolve_samples(models, test_chunks, n_test)

        per_sample: dict[tuple[int, int], float | None] = {}
        videos: dict[tuple[int, int], tuple[str | None, str | None]] = {}
        t0 = time.perf_counter()
        for mi, m in enumerate(models):
            ckpt, key = m["ckpt_path"], m["model_key"]
            try:
                net, stats = fg_pp.load_model(key, device, ckpt_path=ckpt)
            except Exception as exc:
                logger.exception("Benchmark Report: cannot load %s", m["label"])
                for ci in idxs:
                    videos[(mi, ci)] = (None, f"load failed: {exc}")
                continue
            for ci in idxs:
                ref = test_chunks[ci]
                try:
                    vp, vt = fg_core.predict_chunk(net, ref, stats, device=device)
                    per_sample[(mi, ci)] = float(((vp - vt).norm() / vt.norm().clamp_min(1e-12)).item())
                except Exception:
                    logger.exception("Benchmark Report: prediction failed (%s, %s)", m["label"], ref.path.stem)
                    per_sample[(mi, ci)] = None
                if not self._videos:
                    videos[(mi, ci)] = (None, "videos disabled")
                    continue
                if self._ahmed:
                    try:
                        from . import ahmed_report
                        png = ahmed_report.render_case_figure(net, ref, stats, device, dark=self._theme != "light",
                                                              quantity="p")
                        videos[(mi, ci)] = (ahmed_report.figure_html(png, m["label"]), None)
                    except Exception as exc:
                        logger.exception("Benchmark Report: figure failed (%s, %s)", m["label"], ref.path.stem)
                        videos[(mi, ci)] = (None, str(exc))
                    continue
                try:
                    vpath = fg_pp.render_case_video(
                        key, ref.path.stem, plane=self._plane, slice_idx=self._slice_idx,
                        quantity=self._quantity, device=device, ckpt_path=ckpt, fmt="gif",
                        data_dir=ref.path.parent, theme=self._theme, layout=self._layout,
                    )
                    videos[(mi, ci)] = (str(vpath), None)
                    logger.info("Benchmark Report: %s · %s done", m["label"], ref.path.stem)
                except Exception as exc:
                    logger.exception("Benchmark Report: video failed (%s, %s)", m["label"], ref.path.stem)
                    videos[(mi, ci)] = (None, str(exc))
            del net
            if device == "cuda":
                torch.cuda.empty_cache()

        page = self._render_html(models, idxs, test_chunks, per_sample, videos, inputs)
        name = f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.html"
        (fg_pp.REPORTS_DIR / name).write_text(page, encoding="utf-8")
        logger.info("Benchmark Report: %s (%.0f kB, %.0fs)", name, len(page) / 1024, time.perf_counter() - t0)
        return {
            "report_file": name,
            "report_version": int(time.time()),
            "samples": idxs,
            "cases": [test_chunks[i].path.stem for i in idxs],
            "models": [m["label"] for m in models],
            "table": [{
                "label": m["label"], "rel_l2": (m.get("metrics") or {}).get("rel_l2"),
                "mae": (m.get("metrics") or {}).get("mae"), "mse": (m.get("metrics") or {}).get("mse"),
                "n_params": m.get("n_params"), "train_s": m.get("train_seconds"),
                "infer_ms": m.get("infer_ms_per_chunk"),
                "skill": (m["learning"] or {}).get("skill"), "verdict": (m["learning"] or {}).get("verdict"),
            } for m in models],
        }

    def _scalar_section(self, models, diag, rc, dot, inputs) -> str:
        """Cd / Cl integrated from each model's predicted surface field vs. CFD, plus geometry-only baselines."""
        e = html.escape
        rows, parity = [], {"cd": [], "cl": []}
        entries: list[tuple[str, str, dict]] = [(dot(m), m["color"], (diag[i].get("scalars") or {})) for i, m in enumerate(models) if diag[i].get("scalars")]
        base = {}
        try:
            from . import ahmed_report
            base = ahmed_report.classical_scalar_baselines(inputs)
        except Exception:
            logger.exception("Benchmark Report: classical scalar baselines failed")
        for j, (name, row) in enumerate(base.items()):
            entries.append((f'<span class="dot" style="background:#94a3b8"></span>{e(name)}', "#94a3b8", row))
        best = {q: min((r[q]["mae"] for _, _, r in entries if r.get(q)), default=None) for q in ("cd", "cl")}
        for label, color, r in entries:
            tds = [f"<td>{label}</td>"]
            for q in ("cd", "cl"):
                x = r.get(q) or {}
                mae = x.get("mae")
                tds.append(f'<td{" class=best" if mae is not None and mae == best[q] else ""}>{_fmt(mae, ".4f")}</td>'
                           f'<td>{_fmt(None if x.get("rel_err") is None else 100 * x["rel_err"], ".1f")} %</td>'
                           f'<td>{_fmt(x.get("r2"), ".3f")}</td><td>{_fmt(x.get("spearman"), ".3f")}</td>')
            rows.append("<tr>" + "".join(tds) + "</tr>")
            for q in ("cd", "cl"):
                x = r.get(q)
                if x:
                    parity[q].append((label, color, x))
        head = ("<tr><th rowspan=2>Method</th><th colspan=4>Cd</th><th colspan=4>Cl</th></tr><tr>"
                + "<th>MAE</th><th>rel. err</th><th>R²</th><th>Spearman</th>" * 2 + "</tr>")
        charts = []
        for q, nm in (("cd", "Cd"), ("cl", "Cl")):
            pts = []
            for label, color, x in parity[q]:
                for t, p in zip(x["true"], x["pred"]):
                    pts.append({"label": re.sub("<[^>]+>", "", label), "color": color, "x": t, "y": p})
            charts.append(rc.card(f"{nm}: predicted vs. CFD (test cases)", rc.parity(pts, f"{nm} CFD", f"{nm} predicted"),
                                  "Diagonal = perfect. Field models integrate pressure + wall shear over their predicted surface field; grey = geometry-only regressors."))
        return (
            "<h2 id=scalars>Cd / Cl — integral quantities</h2>"
            '<p class="lead">Design decisions usually need the integral coefficients, not the point-wise field. Each field model\'s prediction is '
            'integrated over the surface (pressure force + wall shear) and compared with the CFD coefficient on the held-out cases. '
            'The grey rows regress Cd/Cl directly from the 9 geometry parameters (train+val cases) — a field model that cannot beat them '
            'adds no value for coefficient prediction. <b>Spearman</b> = does the model rank designs correctly?</p>'
            f'<table><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'
            f'<div class="charts">{"".join(charts)}</div>'
        )

    def _resolve_samples(self, models, test_chunks, n_test) -> list[int]:
        """Clamp the requested indices; ``-1`` / ``hard`` style picks come from the diagnostics."""
        idxs: list[int] = []
        for s in self._samples:
            c = max(0, min(s, n_test - 1))
            if c != s:
                logger.warning("Benchmark Report: sample %d out of range (0..%d) → using %d", s, n_test - 1, c)
            if c not in idxs:
                idxs.append(c)
        return idxs

    # ----------------------------------------------------------- statistics
    @staticmethod
    def _chunk_table(models) -> tuple[list[str], dict[int, dict[str, float]]]:
        """name list common to all models + {model → {chunk name → rel_l2}}."""
        per = {}
        for mi, m in enumerate(models):
            d = (m.get("diagnostics") or {}).get("per_chunk") or []
            per[mi] = {c["name"]: c["rel_l2"] for c in d if c.get("rel_l2") is not None}
        have = [set(v) for v in per.values() if v]
        common = sorted(set.intersection(*have)) if have else []
        return common, per

    @staticmethod
    def _pairwise(models, common, per):
        import numpy as np
        rng = np.random.default_rng(0)
        n = len(models)
        win = [[None] * n for _ in range(n)]
        diff = [[None] * n for _ in range(n)]
        for a in range(n):
            for b in range(n):
                if a == b or not common or not per.get(a) or not per.get(b):
                    continue
                d = np.array([per[a][c] - per[b][c] for c in common])
                win[a][b] = float((d < 0).mean() + 0.5 * (d == 0).mean())
                boots = rng.choice(d, size=(2000, len(d)), replace=True).mean(axis=1)
                diff[a][b] = (float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
        ranks = None
        if common and all(per.get(i) for i in range(n)):
            mat = np.array([[per[i][c] for c in common] for i in range(n)])
            ranks = (mat.argsort(axis=0).argsort(axis=0) + 1).mean(axis=1)
        return win, diff, ranks

    # ----------------------------------------------------------------- html
    def _render_html(self, models, idxs, test_chunks, per_sample, videos, inputs) -> str:
        from . import report_charts as rc

        e = html.escape
        N = len(models)
        common, per = self._chunk_table(models)
        win, diff, ranks = self._pairwise(models, common, per)
        diag = [m.get("diagnostics") or {} for m in models]
        dmean = [d.get("mean") or {} for d in diag]
        L = [m["learning"] for m in models]
        hist = [m.get("training_history") or {} for m in models]
        pers_ref = next((x for x in dmean if x.get("pers_rel_l2") is not None), {})
        ahm = getattr(self, "_ahmed", False)
        base_name = "constant-field baseline" if ahm else "persistence"

        def best_idx(vals, lower=True):
            ok = [(v, i) for i, v in enumerate(vals) if v is not None and math.isfinite(v)]
            return (min if lower else max)(ok)[1] if ok else None

        def dot(m):
            return f'<span class="dot" style="background:{m["color"]}"></span>{e(m["label"])}'

        # ---------------- 1. scalar summary table
        cols = [  # key, header, getter, fmt, lower-is-better
            ("rel_l2", "rel_l2", lambda i: _nz((models[i].get("metrics") or {}).get("rel_l2")), ".4f", True),
            ("skill", "Skill vs baseline" if ahm else "Skill vs persistence", lambda i: _nz(dmean[i].get("skill")), ".3f", False),
            ("med", "Median chunk rel_l2", lambda i: _nz(diag[i].get("median_rel_l2")), ".4f", True),
            ("p90", "P90 chunk rel_l2", lambda i: _nz(diag[i].get("p90_rel_l2")), ".4f", True),
            ("rank", "Avg rank", lambda i: float(ranks[i]) if ranks is not None else None, ".2f", True),
            ("mae", "MAE", lambda i: _nz((models[i].get("metrics") or {}).get("mae")), ".4g", True),
            ("mse", "MSE", lambda i: _nz((models[i].get("metrics") or {}).get("mse")), ".4g", True),
            ("params", "Parameters", lambda i: _nz(models[i].get("n_params")), ",.0f", True),
            ("train", "Train [min]", lambda i: (_nz(models[i].get("train_seconds")) or 0) / 60 if models[i].get("train_seconds") is not None else None, ".1f", True),
            ("infer", "Inference [ms/chunk]", lambda i: _nz(models[i].get("infer_ms_per_chunk")), ".1f", True),
        ]
        bests = {k: best_idx([g(i) for i in range(N)], lower) for k, _, g, _, lower in cols}
        head = "<tr><th>Model</th>" + "".join(f"<th>{e(h)}</th>" for _, h, _, _, _ in cols) + "</tr>"
        rows = []
        for i, m in enumerate(models):
            tds = [f'<td data-v="{e(m["label"])}">{dot(m)}</td>']
            for k, _, g, spec, _ in cols:
                v = g(i)
                if v is None:
                    tds.append('<td data-v="nan">–</td>')
                else:
                    tds.append(f'<td{" class=best" if bests[k] == i else ""} data-v="{v}">{format(v, spec)}</td>')
            rows.append("<tr>" + "".join(tds) + "</tr>")
        if pers_ref:
            rows.append(f'<tr class="base"><td>{"Constant field (test mean)" if ahm else "Persistence (v(t₄) repeated)"}</td>' + "".join(
                f'<td>{format(v, spec) if v is not None else "–"}</td>' for v, spec in [
                    (pers_ref.get("pers_rel_l2"), ".4f"), (0.0, ".3f"), (None, ""), (None, ""), (None, ""),
                    (pers_ref.get("pers_mae"), ".4g"), (pers_ref.get("pers_mse"), ".4g"), (0, ",.0f"), (0.0, ".1f"), (0.0, ".1f")]
            ) + "</tr>")
        s_summary = (
            "<h2 id=summary>1 · Scalar test metrics</h2>"
            '<p class="lead">All numbers on the identical held-out test chunks. <b>rel_l2</b> = √(MSE / mean v²) averaged over chunks. ' +
            ('<b>Skill</b> = 1 − rel_l2 / rel_l2(constant field): 0 means no better than predicting one constant value per channel, 1 is perfect. ' if ahm else '<b>Skill</b> = 1 − rel_l2 / rel_l2(persistence): 0 means no better than copying the last observed frame, 1 is perfect. ') +
            '<b>Avg rank</b> ranks the models on every chunk separately, then averages (robust against a few hard chunks).</p>'
            f'<table class="sortable"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'
            '<div class="sub">Best value in green. Click a header to sort.</div>'
        )

        # ---------------- 2. learning productivity
        vrows = []
        for i, m in enumerate(models):
            l = L[i]
            if not l.get("n_epochs"):
                vrows.append(f'<tr><td>{dot(m)}</td><td colspan="9" style="text-align:left">{e(l.get("verdict_text", "no history"))}</td></tr>')
                continue
            v = l.get("verdict", "")
            vrows.append(
                f'<tr><td>{dot(m)}</td><td>{l["n_epochs"]}</td><td>{_fmt(l.get("first_val"), ".4f")}</td>'
                f'<td>{_fmt(l.get("best_val"), ".4f")} <span class="sub">(ep {l.get("best_epoch")})</span></td>'
                f'<td>{100 * l.get("improvement", 0):.1f} %</td><td>{l.get("epochs_to_90")}</td>'
                f'<td>{_fmt(None if l.get("tail_slope") is None else 100 * l["tail_slope"], "+.2f")} %/ep</td>'
                f'<td>{_fmt(None if l.get("gap") is None else 100 * l["gap"], ".1f")}{"" if l.get("gap") is None else " %"}</td>'
                f'<td>{_fmt(None if l.get("instability") is None else 100 * l["instability"], ".1f")} %</td>'
                f'<td style="text-align:left"><span class="pill v-{v}">{e(v.replace("_", " "))}</span> <span class="sub">{e(l.get("verdict_text", ""))}</span></td></tr>')
        s_learn = (
            "<h2 id=learning>2 · Is the training productive?</h2>"
            '<p class="lead">Diagnoses from the validation history. <b>Improvement</b> = drop of val rel_l2 from epoch 1 to the best epoch; '
            '<b>ep→90 %</b> = epochs needed for 90 % of that gain; <b>tail trend</b> = relative change per epoch over the last ≤5 epochs '
            '(negative = still improving → under-trained); <b>gap</b> = (val − train)/val on a fixed train subset (large = overfitting); '
            '<b>instability</b> = std of epoch-to-epoch change / mean val.</p>'
            "<table><thead><tr><th>Model</th><th>Epochs</th><th>val ep 1</th><th>val best</th><th>Improvement</th><th>ep→90 %</th>"
            "<th>Tail trend</th><th>Gap</th><th>Instability</th><th style='text-align:left'>Verdict</th></tr></thead>"
            f'<tbody>{"".join(vrows)}</tbody></table>'
        )

        def series(getter, xmode="epoch", scale=1.0):
            out = []
            for i, m in enumerate(models):
                ys = getter(i)
                if not ys:
                    continue
                if xmode == "time":
                    el = hist[i].get("elapsed_seconds") or []
                    xs = [t / 60 for t in el[:len(ys)]] if len(el) >= len(ys) else list(range(1, len(ys) + 1))
                else:
                    xs = list(range(1, len(ys) + 1))
                out.append({"label": m["label"], "color": m["color"], "x": xs, "y": [None if y is None else y * scale for y in ys]})
            return out

        def vcol(i, key):
            return [(r or {}).get(key) for r in hist[i].get("val", [])]

        gap_series = []
        for i, m in enumerate(models):
            v = vcol(i, "rel_l2")
            t = [(r or {}).get("rel_l2") for r in hist[i].get("train_eval", [])]
            if v:
                gap_series.append({"label": m["label"] + " · val", "color": m["color"], "x": list(range(1, len(v) + 1)), "y": v})
            if any(x is not None for x in t):
                gap_series.append({"label": m["label"] + " · train", "color": m["color"], "x": list(range(1, len(t) + 1)), "y": t, "dash": True})
        charts_train = [
            rc.card("Validation rel_l2 per epoch", rc.line_chart(series(lambda i: vcol(i, "rel_l2")), "epoch", "val rel_l2", ylog=True)),
            rc.card("Validation rel_l2 over wall-clock time", rc.line_chart(series(lambda i: vcol(i, "rel_l2"), "time"), "training time [min]", "val rel_l2", ylog=True),
                    "Equal-compute comparison: who is best after N minutes?"),
            rc.card("Training loss per epoch", rc.line_chart(series(lambda i: hist[i].get("train_loss")), "epoch", "train loss (weighted L1/L2, normalised)", ylog=True)),
            rc.card("Generalisation gap (solid = val, dashed = train subset)", rc.line_chart(gap_series, "epoch", "rel_l2", ylog=True)),
            rc.card("Validation MAE per epoch", rc.line_chart(series(lambda i: vcol(i, "mae")), "epoch", "val MAE", ylog=True)),
            rc.card("Validation MSE per epoch", rc.line_chart(series(lambda i: vcol(i, "mse")), "epoch", "val MSE", ylog=True)),
            rc.card("Learning-rate schedule", rc.line_chart(series(lambda i: hist[i].get("lr")), "epoch", "learning rate")),
            rc.card("Gradient norm (pre-clip, mean per epoch)", rc.line_chart(series(lambda i: hist[i].get("grad_norm")), "epoch", "‖g‖", ylog=True),
                    "Spikes or a collapse towards 0 signal instability or vanishing updates."),
            rc.card("Seconds per epoch (incl. validation)", rc.line_chart(series(lambda i: hist[i].get("epoch_seconds")), "epoch", "s / epoch")),
            rc.card("Relative val error vs. best (convergence shape)", rc.line_chart(
                [{**s, "y": [None if y is None else y / min(v for v in s["y"] if v is not None) for y in s["y"]]} for s in series(lambda i: vcol(i, "rel_l2")) if any(v is not None for v in s["y"])],
                "epoch", "val rel_l2 / best", ylog=True), "Curves reaching 1.0 early have converged; late arrival = under-trained."),
        ]
        s_curves = ("<h2 id=curves>3 · Training behaviour</h2>"
                    f'<div class="charts">{"".join(charts_train)}</div>')

        # ---------------- 4. accuracy breakdown
        hz_series = []
        hz_labels = next(((d.get("horizon") or {}).get("labels") for d in diag if (d.get("horizon") or {}).get("labels")), None)
        for i, m in enumerate(models):
            h = (diag[i].get("horizon") or {}).get("rel_l2")
            if h:
                hz_series.append({"label": m["label"], "color": m["color"], "x": list(range(1, len(h) + 1)), "y": h})
        pers_h = next(((d.get("horizon") or {}).get("persistence") for d in diag if (d.get("horizon") or {}).get("persistence")), None)
        if pers_h:
            hz_series.append({"label": base_name, "color": "#94a3b8", "x": list(range(1, len(pers_h) + 1)), "y": pers_h, "dash": True})
        comp = [{"label": m["label"], "color": m["color"], "values": (diag[i].get("component") or {}).get("rel_l2") or []} for i, m in enumerate(models)]
        comp = [c for c in comp if c["values"]]
        band_labels = next(((d.get("wall_band") or {}).get("labels") for d in diag if d.get("wall_band")), [])
        bands = [{"label": m["label"], "color": m["color"], "values": (diag[i].get("wall_band") or {}).get("rel_l2") or []} for i, m in enumerate(models)]
        bands = [b for b in bands if b["values"]]
        charts_acc = [
            (rc.card("Error per predicted field", rc.grouped_bars(hz_labels, [{"label": m["label"], "color": m["color"], "values": (diag[i].get("horizon") or {}).get("rel_l2") or []} for i, m in enumerate(models) if (diag[i].get("horizon") or {}).get("rel_l2")], "rel_l2"), "Relative error of each predicted field (wall shear / velocity vs. pressure).") if hz_labels else
             rc.card("Error vs. forecast horizon", rc.line_chart(hz_series, "forecast step", "rel_l2"), "Error normally grows with the horizon; a flat curve close to persistence at t+1 is a bad sign.")),
            rc.card("Error per vector component", rc.grouped_bars(next(((d.get("component") or {}).get("labels") for d in diag if (d.get("component") or {}).get("labels")), ["vx", "vy", "vz"]), comp, "rel_l2")),
            rc.card("Error by region (along the flow axis)" if ahm else "Error by wall distance (fluid points, per-chunk quantile bands)", rc.grouped_bars(band_labels, bands, "rel_l2"), "Left = front of the body, right = wake / base." if ahm else "Left = boundary layer, right = far field."),
            rc.card("Distribution of rel_l2 over test chunks", rc.box_plot(
                [{"label": m["label"], "color": m["color"], "values": [per[i].get(c) for c in common]} for i, m in enumerate(models) if per.get(i)], "rel_l2 per chunk"),
                f"{len(common)} chunks · box = IQR, thick line = median, whiskers = 5–95 %."),
        ]
        geoms = sorted({g for d in diag for g in (d.get("by_geometry") or {})})
        s_geo = ""
        if geoms:
            allv = [(d.get("by_geometry") or {}).get(g, {}).get("rel_l2") for d in diag for g in geoms]
            allv = [v for v in allv if v is not None]
            lo, hi = (min(allv), max(allv)) if allv else (0, 1)
            gh = "<tr><th>Model</th>" + "".join(f"<th>{e(g)}</th>" for g in geoms) + "</tr>"
            gr = []
            for i, m in enumerate(models):
                gr.append(f"<tr><td>{dot(m)}</td>" + "".join(
                    f'<td style="background:{rc.heat_color((diag[i].get("by_geometry") or {}).get(g, {}).get("rel_l2"), lo, hi)}">{_fmt((diag[i].get("by_geometry") or {}).get(g, {}).get("rel_l2"), ".4f")}</td>' for g in geoms) + "</tr>")
            counts = next((d.get("by_geometry") for d in diag if d.get("by_geometry")), {})
            s_geo = (f'<h3 style="margin:22px 0 6px;font-size:14px">rel_l2 per geometry (test chunks: '
                     + ", ".join(f"{e(g)}: {counts.get(g, {}).get('n', 0)}" for g in geoms) + ")</h3>"
                     f'<table><thead>{gh}</thead><tbody>{"".join(gr)}</tbody></table>'
                     '<div class="sub">Colour scale: green = lowest, red = highest error in this table. Reveals models that fail on unseen geometry families.</div>')
        s_acc = f'<h2 id=accuracy>4 · Accuracy breakdown</h2><div class="charts">{"".join(charts_acc)}</div>{s_geo}'

        # ---------------- 5. paired comparison
        s_pair = ""
        if common and N > 1:
            ph = "<tr><th>row vs column</th>" + "".join(f"<th>{dot(m)}</th>" for m in models) + "</tr>"
            pr = []
            for a, ma in enumerate(models):
                tds = [f"<td>{dot(ma)}</td>"]
                for b in range(N):
                    if a == b or win[a][b] is None:
                        tds.append('<td style="color:var(--mut)">·</td>')
                        continue
                    mean_d, lo, hi = diff[a][b]
                    sig = lo > 0 or hi < 0
                    bg = rc.heat_color(1 - win[a][b], 0.0, 1.0)
                    tds.append(f'<td style="background:{bg}" title="mean Δrel_l2 {mean_d:+.4f} [{lo:+.4f}, {hi:+.4f}]">'
                               f'{100 * win[a][b]:.0f} %{"<b> *</b>" if sig else ""}<div class="sub">{mean_d:+.4f}</div></td>')
                pr.append("<tr>" + "".join(tds) + "</tr>")
            s_pair = (
                "<h2 id=pairwise>5 · Head-to-head comparison</h2>"
                f'<p class="lead">Share of the {len(common)} test chunks on which the <b>row</b> model has the lower rel_l2 than the <b>column</b> model; '
                'below it the mean paired difference Δ (row − column; negative = row better). <b>*</b> = the 95 % bootstrap interval of Δ excludes 0 '
                '(2000 resamples over chunks) — only starred cells are statistically meaningful differences.</p>'
                f'<table><thead>{ph}</thead><tbody>{"".join(pr)}</tbody></table>'
            )

        # ---------------- 6. efficiency + physics
        pts = lambda xf: [{"label": m["label"], "color": m["color"], "x": xf(i), "y": _nz((m.get("metrics") or {}).get("rel_l2"))} for i, m in enumerate(models)]
        charts_eff = [
            rc.card("Accuracy vs. inference cost", rc.scatter(pts(lambda i: _nz(models[i].get("infer_ms_per_chunk"))), "inference [ms / chunk]", "test rel_l2", xlog=True), "Dashed line = Pareto front (lower-left is better)."),
            rc.card("Accuracy vs. model size", rc.scatter(pts(lambda i: _nz(models[i].get("n_params"))), "parameters", "test rel_l2", xlog=True)),
            rc.card("Accuracy vs. training time", rc.scatter(pts(lambda i: (_nz(models[i].get("train_seconds")) or 0) / 60 or None), "training time [min]", "test rel_l2", xlog=True)),
            rc.card("Skill vs. baseline" if ahm else "Skill vs. persistence", rc.hbars([(m["label"], _nz(dmean[i].get("skill")), m["color"]) for i, m in enumerate(models)], ".3f")),
        ]
        ph_rows = []
        for i, m in enumerate(models):
            d = dmean[i]
            dr = (d.get("div_pred") / d.get("div_true")) if d.get("div_pred") and d.get("div_true") else None
            ph_rows.append(
                f'<tr><td>{dot(m)}</td><td>{_fmt(d.get("ke_ratio"), ".3f")}</td><td>{_fmt(d.get("mag_bias"), "+.3f")}</td>'
                f'<td>{_fmt(dr, ".2f")}</td><td>{_fmt(d.get("vort_ratio"), ".3f")}</td><td>{_fmt(d.get("err_p95"), ".3f")}</td></tr>')
        s_eff = (
            "<h2 id=efficiency>6 · Efficiency and physical consistency</h2>"
            f'<div class="charts">{"".join(charts_eff)}</div>'
            '<h3 style="margin:22px 0 6px;font-size:14px">Physical consistency of the predicted fields (test mean)</h3>'
            "<table><thead><tr><th>Model</th><th>Kinetic-energy ratio (1 = ideal)</th><th>Speed bias (0 = ideal)</th>"
            "<th>RMS ∇·v vs. truth (1 = ideal)</th><th>Vorticity ratio (1 = ideal)</th><th>P95 point error / RMS v</th></tr></thead>"
            f'<tbody>{"".join(ph_rows)}</tbody></table>'
            '<div class="sub">Ratios &lt; 1 mean the model smooths the flow (loses energy / vorticity); ∇·v ratio ≫ 1 means unphysical compressibility. '
            'The ground-truth divergence itself is not exactly 0 (kNN estimator), hence the ratio.</div>'
        )

        # ---------------- 6b. scalar quantities (AhmedML surface: integrated Cd / Cl)
        s_scal = ""
        if any((d.get("scalars") for d in diag)):
            s_scal = self._scalar_section(models, diag, rc, dot, inputs)

        # ---------------- 7. hyper-parameters
        hp_cards = []
        for i, m in enumerate(models):
            hp = m.get("hyperparams") or {}
            keep = {k: v for k, v in hp.items() if k not in ("device", "progress_every", "reuse_checkpoint")}
            hp_cards.append(f'<div class="card"><h3>{dot(m)}</h3><pre>' + e("\n".join(f"{k}: {v}" for k, v in keep.items())) + "</pre></div>")
        s_hp = f'<h2 id=hparams>7 · Hyper-parameters</h2><details open><summary>per model</summary><div class="hpgrid">{"".join(hp_cards)}</div></details>'

        # ---------------- 8. samples
        hard = ""
        if common and N:
            mean_by = {c: sum(per[i][c] for i in range(N) if per.get(i)) / max(sum(1 for i in range(N) if per.get(i)), 1) for c in common}
            order = sorted(common, key=lambda c: mean_by[c])
            names = [c.path.stem for c in test_chunks]
            pick = lambda c: names.index(c) if c in names else None
            hard = ("Suggested sample indices (by mean error over all models) — easiest: "
                    f"#{pick(order[0])} ({order[0]}), median: #{pick(order[len(order) // 2])}, hardest: #{pick(order[-1])} ({order[-1]}).")
        sample_head = "<tr><th>Model</th>" + "".join(f"<th>#{i} · {e(test_chunks[i].path.stem)}</th>" for i in idxs) + "</tr>"
        sample_rows = []
        for mi, m in enumerate(models):
            tds = [f"<td>{dot(m)}</td>"]
            for ci in idxs:
                col = [per_sample.get((j, ci)) for j in range(N) if per_sample.get((j, ci)) is not None]
                v = per_sample.get((mi, ci))
                tds.append(f'<td{" class=best" if v is not None and col and v == min(col) else ""}>{_fmt(v, ".4f")}</td>')
            sample_rows.append("<tr>" + "".join(tds) + "</tr>")
        sections = []
        for ci in idxs:
            cells = []
            for mi, m in enumerate(models):
                path, err = videos.get((mi, ci), (None, "not rendered"))
                cap = f'<div class="cap"><span>{dot(m)}</span><span>rel_l2 {_fmt(per_sample.get((mi, ci)), ".4f")}</span></div>'
                if path and self._ahmed:
                    img = path
                elif path:
                    if self._embed:
                        img = f'<img alt="{e(m["label"])}" src="data:image/gif;base64,{base64.b64encode(Path(path).read_bytes()).decode()}">'
                    else:
                        img = f'<img alt="{e(m["label"])}" src="{e(Path(path).name)}">'
                else:
                    img = f'<div class="err">video unavailable: {e(str(err))}</div>'
                cells.append(f'<div class="card">{cap}{img}</div>')
            sections.append(
                f'<h3 style="margin:26px 0 4px;font-size:15px">Sample #{ci} · {e(test_chunks[ci].path.stem)}</h3>'
                f'<div class="sub">{"side view (x–z), pressure — ground truth · prediction · |error|" if self._ahmed else f"{e(self._plane)} plane, slice {self._slice_idx}, {e(self._quantity)} — ground truth · prediction · |error|"}</div>'
                f'<div class="grid" style="margin-top:10px">{"".join(cells)}</div>')
        s_samples = (
            "<h2 id=samples>8 · Selected samples</h2>"
            f'<p class="lead">{e(hard)}</p>'
            f"<table><thead>{sample_head}</thead><tbody>{''.join(sample_rows)}</tbody></table>{''.join(sections)}")

        n = lambda k: len(inputs.get(k) or [])
        info = (f"{N} models · train/val/test chunks {n('train_chunks')}/{n('val_chunks')}/{n('test_chunks')} · "
                f"generated {time.strftime('%Y-%m-%d %H:%M')}")
        cls = "light" if self._theme == "light" else ""
        nav = "".join(f'<a href="#{a}">{t}</a>' for a, t in [
            ("summary", "Metrics"), *([("scalars", "Cd / Cl")] if s_scal else []), ("learning", "Learning"), ("curves", "Training curves"), ("accuracy", "Accuracy"),
            ("pairwise", "Head-to-head"), ("efficiency", "Efficiency"), ("hparams", "Hyper-parameters"), ("samples", "Samples")])
        return (
            f'<!DOCTYPE html><html class="{cls}"><head><meta charset="utf-8"><title>{e(self._title)}</title>'
            f'<style>{_CSS}</style></head><body class="{cls}"><nav>{nav}</nav><main>'
            f'<h1>{e(self._title)}</h1><div class="sub">{e(info)}</div>'
            f"{s_summary}{s_scal}{s_learn}{s_curves}{s_acc}{s_pair}{s_eff}{s_hp}{s_samples}"
            f"</main><script>{_JS}</script></body></html>"
        )
