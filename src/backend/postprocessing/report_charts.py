"""Dependency-free inline-SVG charts for the Benchmark Report (theme via CSS vars)."""

from __future__ import annotations

import html
import math
from typing import Sequence

W, H = 520, 270
PL, PR, PT, PB = 52, 12, 10, 34


def _esc(s: str) -> str:
    return html.escape(str(s))


def _nice(lo: float, hi: float, log: bool) -> tuple[float, float]:
    if log:
        lo = max(lo, 1e-12)
        return 10 ** math.floor(math.log10(lo)), 10 ** math.ceil(math.log10(max(hi, lo * 1.0001)))
    span = (hi - lo) or abs(hi) or 1.0
    return lo - 0.04 * span, hi + 0.04 * span


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    return f"{v:.3g}" if 1e-3 <= a < 1e5 else f"{v:.1e}"


def _ticks(lo: float, hi: float, log: bool, n: int = 5) -> list[float]:
    if log:
        a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        step = max(1, (b - a) // 6)
        return [10.0 ** e for e in range(a, b + 1, step)]
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


class _Axes:
    def __init__(self, xlo, xhi, ylo, yhi, xlog=False, ylog=False, w=W, h=H):
        self.xlo, self.xhi = _nice(xlo, xhi, xlog) if xlog else (xlo, xhi)
        self.ylo, self.yhi = _nice(ylo, yhi, ylog)
        self.xlog, self.ylog, self.w, self.h = xlog, ylog, w, h

    def x(self, v: float) -> float:
        if self.xlog:
            f = (math.log10(max(v, 1e-12)) - math.log10(self.xlo)) / ((math.log10(self.xhi) - math.log10(self.xlo)) or 1)
        else:
            f = (v - self.xlo) / ((self.xhi - self.xlo) or 1)
        return PL + f * (self.w - PL - PR)

    def y(self, v: float) -> float:
        if self.ylog:
            f = (math.log10(max(v, 1e-12)) - math.log10(self.ylo)) / ((math.log10(self.yhi) - math.log10(self.ylo)) or 1)
        else:
            f = (v - self.ylo) / ((self.yhi - self.ylo) or 1)
        return PT + (1 - f) * (self.h - PT - PB)

    def frame(self, xlabel: str, ylabel: str, xticks: Sequence[float] | None = None) -> str:
        o = []
        for t in _ticks(self.ylo, self.yhi, self.ylog):
            if self.ylo <= t <= self.yhi * 1.0001:
                o.append(f'<line x1="{PL}" x2="{self.w - PR}" y1="{self.y(t):.1f}" y2="{self.y(t):.1f}" class="grid"/>'
                         f'<text x="{PL - 5}" y="{self.y(t) + 4:.1f}" text-anchor="end">{_fmt(t)}</text>')
        for t in (xticks if xticks is not None else _ticks(self.xlo, self.xhi, self.xlog)):
            o.append(f'<text x="{self.x(t):.1f}" y="{self.h - PB + 14}" text-anchor="middle">{_fmt(t)}</text>')
        o.append(f'<text x="{(PL + self.w - PR) / 2:.0f}" y="{self.h - 4}" text-anchor="middle">{_esc(xlabel)}</text>')
        o.append(f'<text x="11" y="{(PT + self.h - PB) / 2:.0f}" text-anchor="middle" transform="rotate(-90 11 {(PT + self.h - PB) / 2:.0f})">{_esc(ylabel)}</text>')
        return "".join(o)


def _svg(body: str, w=W, h=H) -> str:
    return f'<svg viewBox="0 0 {w} {h}" width="100%" class="chart">{body}</svg>'


def legend(items: Sequence[tuple[str, str, bool]]) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{c};{"opacity:.55;" if dash else ""}"></i>{_esc(l)}</span>' for l, c, dash in items
    ) + "</div>"


def card(title: str, inner: str, note: str = "") -> str:
    n = f'<div class="sub">{note}</div>' if note else ""
    return f'<div class="card"><h3>{_esc(title)}</h3>{inner}{n}</div>'


def line_chart(series: Sequence[dict], xlabel: str, ylabel: str, ylog: bool = False, xlog: bool = False) -> str:
    """series: {label, color, x, y, dash?}. Points with None y are skipped."""
    pts = [(x, y) for s in series for x, y in zip(s["x"], s["y"]) if y is not None and math.isfinite(y) and (not ylog or y > 0)]
    if len(pts) < 2:
        return '<div class="sub">no data</div>'
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax = _Axes(min(xs), max(xs), min(ys), max(ys), xlog=xlog, ylog=ylog)
    body = [ax.frame(xlabel, ylabel)]
    for s in series:
        p = [(ax.x(x), ax.y(y)) for x, y in zip(s["x"], s["y"]) if y is not None and math.isfinite(y) and (not ylog or y > 0)]
        if not p:
            continue
        dash = ' stroke-dasharray="5 4" opacity=".7"' if s.get("dash") else ""
        body.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2"{dash} points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in p)}"><title>{_esc(s["label"])}</title></polyline>')
        if len(p) <= 12:
            body += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.6" fill="{s["color"]}"><title>{_esc(s["label"])}</title></circle>' for a, b in p]
    return _svg("".join(body)) + legend([(s["label"], s["color"], bool(s.get("dash"))) for s in series])


def grouped_bars(cats: Sequence[str], series: Sequence[dict], ylabel: str) -> str:
    """series: {label, color, values (per category)}."""
    vals = [v for s in series for v in s["values"] if v is not None and math.isfinite(v)]
    if not vals or not cats:
        return '<div class="sub">no data</div>'
    ax = _Axes(0, len(cats), 0, max(vals) * 1.08, w=W, h=H)
    body = [ax.frame("", ylabel, xticks=[])]
    gw = (W - PL - PR) / len(cats)
    bw = gw * 0.8 / max(len(series), 1)
    for ci, cat in enumerate(cats):
        body.append(f'<text x="{PL + gw * (ci + .5):.1f}" y="{H - PB + 14}" text-anchor="middle">{_esc(cat)}</text>')
        for si, s in enumerate(series):
            v = s["values"][ci]
            if v is None or not math.isfinite(v):
                continue
            x0 = PL + gw * ci + gw * 0.1 + bw * si
            body.append(f'<rect x="{x0:.1f}" y="{ax.y(v):.1f}" width="{bw * .92:.1f}" height="{max(ax.y(0) - ax.y(v), .5):.1f}" fill="{s["color"]}"><title>{_esc(s["label"])}: {_fmt(v)}</title></rect>')
    return _svg("".join(body)) + legend([(s["label"], s["color"], False) for s in series])


def box_plot(groups: Sequence[dict], ylabel: str, ylog: bool = False) -> str:
    """groups: {label, color, values} → box (IQR), median, whiskers (5–95 %), jittered points."""
    import numpy as np
    allv = [v for g in groups for v in g["values"] if v is not None and math.isfinite(v)]
    if not allv:
        return '<div class="sub">no data</div>'
    ax = _Axes(0, len(groups), min(allv), max(allv), ylog=ylog)
    body = [ax.frame("", ylabel, xticks=[])]
    gw = (W - PL - PR) / len(groups)
    rng = np.random.default_rng(0)
    for i, g in enumerate(groups):
        v = np.array([x for x in g["values"] if x is not None and math.isfinite(x)])
        if not len(v):
            continue
        cx = PL + gw * (i + .5)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        lo, hi = np.percentile(v, [5, 95])
        for x in v:
            body.append(f'<circle cx="{cx + rng.uniform(-gw * .28, gw * .28):.1f}" cy="{ax.y(x):.1f}" r="1.8" fill="{g["color"]}" opacity=".35"/>')
        body.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{ax.y(lo):.1f}" y2="{ax.y(hi):.1f}" stroke="{g["color"]}" stroke-width="1.5"/>')
        body.append(f'<rect x="{cx - gw * .22:.1f}" y="{ax.y(q3):.1f}" width="{gw * .44:.1f}" height="{max(ax.y(q1) - ax.y(q3), 1):.1f}" fill="{g["color"]}" fill-opacity=".25" stroke="{g["color"]}" stroke-width="1.5"><title>{_esc(g["label"])}: median {_fmt(med)}, IQR {_fmt(q1)}–{_fmt(q3)}</title></rect>')
        body.append(f'<line x1="{cx - gw * .22:.1f}" x2="{cx + gw * .22:.1f}" y1="{ax.y(med):.1f}" y2="{ax.y(med):.1f}" stroke="{g["color"]}" stroke-width="3"/>')
        short = g["label"] if len(g["label"]) <= 11 else g["label"][:10] + "…"
        body.append(f'<text x="{cx:.1f}" y="{H - PB + 14}" text-anchor="middle">{_esc(short)}</text>')
    return _svg("".join(body))


def scatter(points: Sequence[dict], xlabel: str, ylabel: str, xlog=False, ylog=False, front: bool = True) -> str:
    """points: {label, color, x, y}; marks the Pareto front (lower-left is better)."""
    pts = [p for p in points if p["x"] is not None and p["y"] is not None and p["x"] > 0]
    if not pts:
        return '<div class="sub">no data</div>'
    ax = _Axes(min(p["x"] for p in pts), max(p["x"] for p in pts), min(p["y"] for p in pts), max(p["y"] for p in pts), xlog=xlog, ylog=ylog)
    body = [ax.frame(xlabel, ylabel)]
    if front:
        fr = sorted([p for p in pts if not any(q is not p and q["x"] <= p["x"] and q["y"] <= p["y"] and (q["x"] < p["x"] or q["y"] < p["y"]) for q in pts)], key=lambda p: p["x"])
        if len(fr) > 1:
            body.append(f'<polyline fill="none" stroke="currentColor" opacity=".35" stroke-dasharray="4 4" points="{" ".join(f"{ax.x(p["x"]):.1f},{ax.y(p["y"]):.1f}" for p in fr)}"/>')
    for p in pts:
        body.append(f'<circle cx="{ax.x(p["x"]):.1f}" cy="{ax.y(p["y"]):.1f}" r="6" fill="{p["color"]}"><title>{_esc(p["label"])}: ({_fmt(p["x"])}, {_fmt(p["y"])})</title></circle>'
                    f'<text x="{ax.x(p["x"]) + 9:.1f}" y="{ax.y(p["y"]) + 4:.1f}">{_esc(p["label"][:14])}</text>')
    return _svg("".join(body))


def hbars(rows: Sequence[tuple[str, float | None, str]], fmt: str = ".4g") -> str:
    vals = [(l, v, c) for l, v, c in rows if v is not None and math.isfinite(v)]
    if not vals:
        return '<div class="sub">no data</div>'
    hi = max(v for _, v, _ in vals) or 1.0
    rh, lw, w = 24, 130, 520
    out = [f'<svg viewBox="0 0 {w} {rh * len(vals) + 6}" width="100%" class="chart">']
    for i, (lab, v, col) in enumerate(sorted(vals, key=lambda t: t[1])):
        bw = max(2.0, v / hi * (w - lw - 70))
        y = 3 + i * rh
        out.append(f'<text x="0" y="{y + 15}">{_esc(lab[:20])}</text><rect x="{lw}" y="{y + 3}" width="{bw:.1f}" height="{rh - 8}" rx="3" fill="{col}"/>'
                   f'<text x="{lw + bw + 6:.1f}" y="{y + 15}">{format(v, fmt)}</text>')
    out.append("</svg>")
    return "".join(out)


def heat_color(v: float | None, lo: float, hi: float) -> str:
    """Green (good, low) → amber → red (bad, high) as an rgba background."""
    if v is None or not math.isfinite(v) or hi <= lo:
        return "transparent"
    f = min(max((v - lo) / (hi - lo), 0.0), 1.0)
    hue = 130 - 130 * f
    return f"hsla({hue:.0f},65%,45%,.38)"


def parity(points: Sequence[dict], xlabel: str, ylabel: str) -> str:
    """Predicted-vs-true scatter with the y = x diagonal. points: {label, color, x, y}."""
    pts = [p for p in points if p["x"] is not None and p["y"] is not None]
    if not pts:
        return '<div class="sub">no data</div>'
    lo = min(min(p["x"] for p in pts), min(p["y"] for p in pts))
    hi = max(max(p["x"] for p in pts), max(p["y"] for p in pts))
    ax = _Axes(lo, hi, lo, hi, xlog=False, ylog=False)
    body = [ax.frame(xlabel, ylabel),
            f'<line x1="{ax.x(lo):.1f}" y1="{ax.y(lo):.1f}" x2="{ax.x(hi):.1f}" y2="{ax.y(hi):.1f}" stroke="currentColor" opacity=".4" stroke-dasharray="4 4"/>']
    for p in pts:
        body.append(f'<circle cx="{ax.x(p["x"]):.1f}" cy="{ax.y(p["y"]):.1f}" r="3.2" fill="{p["color"]}" fill-opacity=".75">'
                    f'<title>{_esc(p["label"])}: CFD {_fmt(p["x"])} → {_fmt(p["y"])}</title></circle>')
    return _svg("".join(body))
