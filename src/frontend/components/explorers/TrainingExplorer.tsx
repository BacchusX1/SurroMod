import { useMemo, useState } from 'react';
import { LineChart, type Series, fmtNum } from '../charts/Plot';
import { ExplorerShell, ModelChips } from './ExplorerShell';
import { useRunSummaries, type UpstreamModel } from './useRunSummaries';
import type { RunSummary } from '../../types';

type MetricKey = 'val_rel_l2' | 'val_mse' | 'val_mae' | 'train_loss' | 'train_rel_l2' | 'gap' | 'lr' | 'grad_norm' | 'epoch_seconds' | 'rel_best';

const METRICS: Record<MetricKey, { label: string; log: boolean; get: (s: RunSummary) => (number | null)[] }> = {
  val_rel_l2: { label: 'Validation rel_l2', log: true, get: (s) => (s.training_history?.val ?? []).map((v) => v?.rel_l2 ?? null) },
  val_mse: { label: 'Validation MSE', log: true, get: (s) => (s.training_history?.val ?? []).map((v) => v?.mse ?? null) },
  val_mae: { label: 'Validation MAE', log: true, get: (s) => (s.training_history?.val ?? []).map((v) => v?.mae ?? null) },
  train_loss: { label: 'Training loss (weighted L1/L2)', log: true, get: (s) => s.training_history?.train_loss ?? [] },
  train_rel_l2: { label: 'Train-subset rel_l2', log: true, get: (s) => (s.training_history?.train_eval ?? []).map((v) => v?.rel_l2 ?? null) },
  gap: {
    label: 'Generalisation gap (val − train)/val [%]', log: false,
    get: (s) => (s.training_history?.val ?? []).map((v, i) => {
      const t = s.training_history?.train_eval?.[i]?.rel_l2, a = v?.rel_l2;
      return t != null && a != null ? (100 * (a - t)) / a : null;
    }),
  },
  lr: { label: 'Learning rate', log: false, get: (s) => s.training_history?.lr ?? [] },
  grad_norm: { label: 'Gradient norm (pre-clip)', log: true, get: (s) => s.training_history?.grad_norm ?? [] },
  epoch_seconds: { label: 'Seconds per epoch', log: false, get: (s) => s.training_history?.epoch_seconds ?? [] },
  rel_best: {
    label: 'Validation rel_l2 / own best', log: true,
    get: (s) => { const v = (s.training_history?.val ?? []).map((m) => m?.rel_l2 ?? null); const b = Math.min(...v.filter((x): x is number => x != null)); return v.map((x) => (x == null ? null : x / b)); },
  },
};

function ema(v: (number | null)[], a: number): (number | null)[] {
  if (a <= 0) return v;
  let prev: number | null = null;
  return v.map((x) => { if (x == null) return null; prev = prev == null ? x : a * prev + (1 - a) * x; return prev; });
}

export default function TrainingExplorer({ id, models, onClose }: { id: string; models: UpstreamModel[]; onClose: () => void }) {
  const { data, loading, error, reload } = useRunSummaries(models);
  const [metric, setMetric] = useState<MetricKey>('val_rel_l2');
  const [xmode, setXmode] = useState<'epoch' | 'time'>('epoch');
  const [log, setLog] = useState<boolean | null>(null);
  const [smooth, setSmooth] = useState(0);
  const [off, setOff] = useState<Set<string>>(new Set());
  const [budget, setBudget] = useState<number | null>(null);
  void id;

  const toggle = (k: string) => setOff((o) => { const n = new Set(o); n.has(k) ? n.delete(k) : n.add(k); return n; });
  const spec = METRICS[metric];
  const logY = log ?? spec.log;
  const shown = models.filter((m) => !off.has(m.key) && data[m.key]);

  const series: Series[] = useMemo(() => shown.map((m) => {
    const s = data[m.key]!;
    const y = ema(spec.get(s), smooth);
    const el = s.training_history?.elapsed_seconds ?? [];
    const x = xmode === 'time' && el.length >= y.length ? el.slice(0, y.length).map((t) => t / 60) : y.map((_, i) => i + 1);
    return { id: m.key, label: m.label, color: m.color, x, y };
  }), [shown, data, spec, smooth, xmode]);

  const maxMin = Math.max(1, ...shown.map((m) => ((data[m.key]?.training_history?.elapsed_seconds ?? []).slice(-1)[0] ?? 0) / 60));
  const T = budget ?? maxMin;
  /** Best val rel_l2 each model had reached within T minutes (equal-compute view). */
  const atBudget = shown.map((m) => {
    const h = data[m.key]!.training_history;
    const el = h?.elapsed_seconds ?? [];
    let best = Infinity, ep = 0;
    (h?.val ?? []).forEach((v, i) => { if (el[i] / 60 <= T && v?.rel_l2 != null && v.rel_l2 < best) { best = v.rel_l2; ep = i + 1; } });
    return { m, best: isFinite(best) ? best : null, ep };
  });
  const bestBudget = Math.min(...atBudget.map((a) => a.best ?? Infinity));

  const side = (
    <>
      <label>Metric
        <select value={metric} onChange={(e) => { setMetric(e.target.value as MetricKey); setLog(null); }}>
          {Object.entries(METRICS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
        </select>
      </label>
      <label>X axis
        <select value={xmode} onChange={(e) => setXmode(e.target.value as 'epoch' | 'time')}>
          <option value="epoch">Epoch</option><option value="time">Wall-clock time [min]</option>
        </select>
      </label>
      <label><span>Log y-axis <input type="checkbox" checked={logY} onChange={(e) => setLog(e.target.checked)} /></span></label>
      <label>Smoothing (EMA {smooth.toFixed(2)})
        <input type="range" min={0} max={0.95} step={0.05} value={smooth} onChange={(e) => setSmooth(Number(e.target.value))} />
      </label>
      <label>Compare at time budget: {T.toFixed(1)} min
        <input type="range" min={0.5} max={maxMin} step={0.5} value={Math.min(T, maxMin)} onChange={(e) => setBudget(Number(e.target.value))} />
      </label>
      <ModelChips models={models} off={off} toggle={toggle} />
    </>
  );

  return (
    <ExplorerShell title="Training Explorer" onClose={onClose} side={side} onReload={reload} loading={loading}>
      {error && <p className="callout callout--error">{error}</p>}
      {models.filter((m) => !data[m.key]).length > 0 && !loading && (
        <p className="callout">No stored training found for: {models.filter((m) => !data[m.key]).map((m) => m.label).join(', ')}. Train them once (Run).</p>
      )}
      <div className="explorer__card">
        <h3>{spec.label} — {xmode === 'time' ? 'over wall-clock time' : 'per epoch'}</h3>
        <LineChart series={series} xLabel={xmode === 'time' ? 'training time [min]' : 'epoch'} yLabel={spec.label} logY={logY} height={380}
          hoverFormat={(x) => (xmode === 'time' ? `${fmtNum(x)} min` : `epoch ${x}`)} />
      </div>
      <div className="explorer__grid">
        <div className="explorer__card">
          <h3>Learning productivity</h3>
          <table className="xtable">
            <thead><tr><th>Model</th><th>Epochs</th><th>Best val</th><th>Improv.</th><th>ep→90 %</th><th>Gap</th><th>Skill</th><th>Verdict</th></tr></thead>
            <tbody>
              {shown.map(({ key, label }) => {
                const l = data[key]!.learning;
                return (
                  <tr key={key} title={l?.verdict_text}>
                    <td>{label}</td><td>{l?.n_epochs ?? '–'}</td>
                    <td>{l?.best_val != null ? l.best_val.toFixed(4) : '–'}{l?.best_epoch ? ` (ep ${l.best_epoch})` : ''}</td>
                    <td>{l?.improvement != null ? `${(100 * l.improvement).toFixed(0)} %` : '–'}</td>
                    <td>{l?.epochs_to_90 ?? '–'}</td>
                    <td>{l?.gap != null ? `${(100 * l.gap).toFixed(0)} %` : '–'}</td>
                    <td>{l?.skill != null ? l.skill.toFixed(3) : '–'}</td>
                    <td>{l?.verdict && <span className={`verdict verdict--${l.verdict}`}>{l.verdict.replace('_', ' ')}</span>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="muted">Skill = 1 − rel_l2 / rel_l2(copy last frame). Hover a row for the verdict explanation.</p>
        </div>
        <div className="explorer__card">
          <h3>Best validation rel_l2 within {T.toFixed(1)} min of training</h3>
          <table className="xtable">
            <thead><tr><th>Model</th><th>best val rel_l2</th><th>at epoch</th><th>total train [min]</th></tr></thead>
            <tbody>
              {atBudget.map(({ m, best, ep }) => (
                <tr key={m.key}>
                  <td>{m.label}</td>
                  <td className={best === bestBudget ? 'best' : ''}>{best != null ? best.toFixed(4) : 'not yet validated'}</td>
                  <td>{ep || '–'}</td><td>{((data[m.key]!.train_seconds ?? 0) / 60).toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">Equal-compute comparison: move the budget slider on the left.</p>
        </div>
      </div>
    </ExplorerShell>
  );
}
