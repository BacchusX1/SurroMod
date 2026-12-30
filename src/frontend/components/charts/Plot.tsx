import { useMemo, useState } from 'react';

/** Dependency-free SVG charts that follow the app theme (CSS variables). */

export const PALETTE = ["#38bdf8", "#f472b6", "#a3e635", "#fbbf24", "#c084fc", "#fb7185", "#2dd4bf", "#fb923c", "#818cf8", "#e2e8f0", "#22c55e", "#f97316", "#06b6d4", "#e879f9", "#facc15", "#60a5fa", "#f87171", "#34d399", "#a78bfa", "#94a3b8"];

export interface Series {
  id: string;
  label: string;
  color: string;
  x: number[];
  y: (number | null | undefined)[];
  dash?: boolean;
}

const PL = 54, PR = 14, PT = 12, PB = 36;

const fmt = (v: number) => {
  if (v === 0) return '0';
  const a = Math.abs(v);
  return a >= 1e-3 && a < 1e5 ? Number(v.toPrecision(3)).toString() : v.toExponential(1);
};

function ticks(lo: number, hi: number, log: boolean, n = 5): number[] {
  if (log) {
    const a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi));
    const step = Math.max(1, Math.floor((b - a) / 6));
    const out: number[] = [];
    for (let e = a; e <= b; e += step) out.push(10 ** e);
    return out;
  }
  return Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1));
}

function scale(lo: number, hi: number, log: boolean, a: number, b: number) {
  if (log) {
    const l0 = Math.log10(lo), l1 = Math.log10(hi);
    return (v: number) => a + ((Math.log10(Math.max(v, 1e-30)) - l0) / (l1 - l0 || 1)) * (b - a);
  }
  return (v: number) => a + ((v - lo) / (hi - lo || 1)) * (b - a);
}

function domain(vals: number[], log: boolean, pad = 0.05): [number, number] {
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (!isFinite(lo)) return [0, 1];
  if (log) {
    lo = Math.max(lo, 1e-12);
    return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(Math.max(hi, lo * 1.0001)))];
  }
  const span = hi - lo || Math.abs(hi) || 1;
  return [lo - span * pad, hi + span * pad];
}

interface Frame {
  w: number; h: number; xs: (v: number) => number; ys: (v: number) => number;
  xd: [number, number]; yd: [number, number]; xlog: boolean; ylog: boolean;
}

function Axes({ f, xLabel, yLabel, xTicks }: { f: Frame; xLabel?: string; yLabel?: string; xTicks?: number[] }) {
  const yt = ticks(f.yd[0], f.yd[1], f.ylog).filter((t) => t >= f.yd[0] * 0.9999 && t <= f.yd[1] * 1.0001);
  const xt = xTicks ?? ticks(f.xd[0], f.xd[1], f.xlog);
  return (
    <g className="plot__axes">
      {yt.map((t) => (
        <g key={`y${t}`}>
          <line x1={PL} x2={f.w - PR} y1={f.ys(t)} y2={f.ys(t)} className="plot__grid" />
          <text x={PL - 6} y={f.ys(t) + 4} textAnchor="end">{fmt(t)}</text>
        </g>
      ))}
      {xt.map((t) => (
        <text key={`x${t}`} x={f.xs(t)} y={f.h - PB + 15} textAnchor="middle">{fmt(t)}</text>
      ))}
      {xLabel && <text x={(PL + f.w - PR) / 2} y={f.h - 4} textAnchor="middle">{xLabel}</text>}
      {yLabel && (
        <text x={12} y={(PT + f.h - PB) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(PT + f.h - PB) / 2})`}>{yLabel}</text>
      )}
    </g>
  );
}

export function Legend({ items }: { items: { label: string; color: string; dash?: boolean }[] }) {
  return (
    <div className="plot__legend">
      {items.map((it) => (
        <span key={it.label}>
          <i style={{ background: it.color, opacity: it.dash ? 0.55 : 1 }} />
          {it.label}
        </span>
      ))}
    </div>
  );
}

/** Multi-series line chart with a hover read-out of the nearest x. */
export function LineChart({
  series, xLabel, yLabel, logY = false, logX = false, height = 300, hoverFormat,
}: {
  series: Series[]; xLabel?: string; yLabel?: string; logY?: boolean; logX?: boolean; height?: number;
  hoverFormat?: (x: number) => string;
}) {
  const w = 720, h = height;
  const [hx, setHx] = useState<number | null>(null);
  const pts = useMemo(
    () => series.flatMap((s) => s.x.map((x, i) => [x, s.y[i]] as const)).filter(([x, y]) => y != null && isFinite(y as number) && (!logY || (y as number) > 0) && (!logX || x > 0)),
    [series, logY, logX],
  );
  if (pts.length < 2) return <p className="muted">No data for this view yet.</p>;
  const xd = domain(pts.map((p) => p[0]), logX, 0);
  const yd = domain(pts.map((p) => p[1] as number), logY);
  const f: Frame = { w, h, xd, yd, xlog: logX, ylog: logY, xs: scale(xd[0], xd[1], logX, PL, w - PR), ys: scale(yd[0], yd[1], logY, h - PB, PT) };
  const allX = Array.from(new Set(pts.map((p) => p[0]))).sort((a, b) => a - b);

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * w;
    let best = allX[0], bd = Infinity;
    for (const x of allX) { const d = Math.abs(f.xs(x) - px); if (d < bd) { bd = d; best = x; } }
    setHx(best);
  };
  const hover = hx == null ? [] : series
    .map((s) => { const i = s.x.indexOf(hx); return i >= 0 && s.y[i] != null ? { s, y: s.y[i] as number } : null; })
    .filter((v): v is { s: Series; y: number } => v != null)
    .sort((a, b) => a.y - b.y);

  return (
    <div className="plot">
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" onMouseMove={onMove} onMouseLeave={() => setHx(null)}>
        <Axes f={f} xLabel={xLabel} yLabel={yLabel} />
        {series.map((s) => {
          const p = s.x.map((x, i) => [x, s.y[i]] as const).filter(([, y]) => y != null && isFinite(y as number) && (!logY || (y as number) > 0));
          if (!p.length) return null;
          return (
            <g key={s.id}>
              <polyline fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dash ? '5 4' : undefined} opacity={s.dash ? 0.75 : 1}
                points={p.map(([x, y]) => `${f.xs(x).toFixed(1)},${f.ys(y as number).toFixed(1)}`).join(' ')} />
              {p.length <= 30 && p.map(([x, y]) => <circle key={x} cx={f.xs(x)} cy={f.ys(y as number)} r={2.4} fill={s.color} />)}
            </g>
          );
        })}
        {hx != null && <line x1={f.xs(hx)} x2={f.xs(hx)} y1={PT} y2={h - PB} className="plot__cursor" />}
        {hover.map(({ s, y }) => <circle key={s.id} cx={f.xs(hx!)} cy={f.ys(y)} r={4} fill={s.color} stroke="var(--surface)" strokeWidth={1.5} />)}
      </svg>
      {hx != null && hover.length > 0 && (
        <div className="plot__tip">
          <b>{hoverFormat ? hoverFormat(hx) : `${xLabel ?? 'x'} ${fmt(hx)}`}</b>
          {hover.map(({ s, y }) => (
            <div key={s.id}><i style={{ background: s.color }} />{s.label}<span>{fmt(y)}</span></div>
          ))}
        </div>
      )}
    </div>
  );
}

export interface BarSeries { id: string; label: string; color: string; values: (number | null | undefined)[] }

export function GroupedBars({ cats, series, yLabel, height = 250 }: { cats: string[]; series: BarSeries[]; yLabel?: string; height?: number }) {
  const w = 720, h = height;
  const vals = series.flatMap((s) => s.values).filter((v): v is number => v != null && isFinite(v));
  if (!vals.length) return <p className="muted">No data.</p>;
  const yd: [number, number] = [0, Math.max(...vals) * 1.08];
  const f: Frame = { w, h, xd: [0, cats.length], yd, xlog: false, ylog: false, xs: scale(0, cats.length, false, PL, w - PR), ys: scale(yd[0], yd[1], false, h - PB, PT) };
  const gw = (w - PL - PR) / cats.length, bw = (gw * 0.8) / series.length;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%">
      <Axes f={f} yLabel={yLabel} xTicks={[]} />
      {cats.map((c, ci) => (
        <g key={c}>
          <text x={PL + gw * (ci + 0.5)} y={h - PB + 15} textAnchor="middle" className="plot__axes">{c}</text>
          {series.map((s, si) => {
            const v = s.values[ci];
            if (v == null || !isFinite(v)) return null;
            return (
              <rect key={s.id} x={PL + gw * ci + gw * 0.1 + bw * si} y={f.ys(v)} width={bw * 0.92} height={Math.max(f.ys(0) - f.ys(v), 0.5)} fill={s.color}>
                <title>{`${s.label}: ${fmt(v)}`}</title>
              </rect>
            );
          })}
        </g>
      ))}
    </svg>
  );
}

export interface Point { id: string; label: string; color: string; x: number; y: number; r?: number; onClick?: () => void; selected?: boolean }

/** Scatter plot with optional y = x reference line. */
export function Scatter({
  points, xLabel, yLabel, logX = false, logY = false, diagonal = false, height = 320,
}: { points: Point[]; xLabel?: string; yLabel?: string; logX?: boolean; logY?: boolean; diagonal?: boolean; height?: number }) {
  const w = 720, h = height;
  const pts = points.filter((p) => isFinite(p.x) && isFinite(p.y) && (!logX || p.x > 0) && (!logY || p.y > 0));
  if (!pts.length) return <p className="muted">No data.</p>;
  const all = diagonal ? [...pts.map((p) => p.x), ...pts.map((p) => p.y)] : null;
  const xd = domain(all ?? pts.map((p) => p.x), logX), yd = domain(all ?? pts.map((p) => p.y), logY);
  const f: Frame = { w, h, xd, yd, xlog: logX, ylog: logY, xs: scale(xd[0], xd[1], logX, PL, w - PR), ys: scale(yd[0], yd[1], logY, h - PB, PT) };
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%">
      <Axes f={f} xLabel={xLabel} yLabel={yLabel} />
      {diagonal && <line x1={f.xs(xd[0])} y1={f.ys(yd[0])} x2={f.xs(xd[1])} y2={f.ys(yd[1])} className="plot__diag" />}
      {pts.map((p) => (
        <circle key={p.id} cx={f.xs(p.x)} cy={f.ys(p.y)} r={p.selected ? 7 : p.r ?? 4} fill={p.color} opacity={p.selected ? 1 : 0.7}
          stroke={p.selected ? 'var(--text)' : 'none'} strokeWidth={2} style={{ cursor: p.onClick ? 'pointer' : undefined }} onClick={p.onClick}>
          <title>{`${p.label}\n${xLabel ?? 'x'}: ${fmt(p.x)}   ${yLabel ?? 'y'}: ${fmt(p.y)}`}</title>
        </circle>
      ))}
    </svg>
  );
}

/** Histogram lines of several samples over shared bins. */
export function histogram(groups: { id: string; label: string; color: string; values: number[] }[], bins = 20, log = false): Series[] {
  const all = groups.flatMap((g) => g.values).filter((v) => isFinite(v) && (!log || v > 0));
  if (!all.length) return [];
  const t = (v: number) => (log ? Math.log10(v) : v);
  const lo = Math.min(...all.map(t)), hi = Math.max(...all.map(t));
  const step = (hi - lo) / bins || 1;
  const centers = Array.from({ length: bins }, (_, i) => lo + step * (i + 0.5));
  return groups.map((g) => {
    const counts = new Array(bins).fill(0);
    for (const v of g.values) { if (!isFinite(v) || (log && v <= 0)) continue; counts[Math.min(bins - 1, Math.floor((t(v) - lo) / step))]++; }
    return { id: g.id, label: g.label, color: g.color, x: centers.map((c) => (log ? 10 ** c : c)), y: counts };
  });
}

export const fmtNum = fmt;
