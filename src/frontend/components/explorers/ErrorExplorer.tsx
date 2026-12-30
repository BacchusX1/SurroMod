import { useMemo, useState } from 'react';
import useStore from '../../store';
import { GroupedBars, LineChart, Scatter, histogram, type Point, type Series } from '../charts/Plot';
import { ExplorerShell, ModelChips } from './ExplorerShell';
import { useRunSummaries, type UpstreamModel } from './useRunSummaries';
import type { ChunkDiag, SurroNodeData } from '../../types';

type Key = 'rel_l2' | 'mae' | 'mse' | 'skill' | 'err_p95' | 'ke_ratio';
const KEYS: Record<Key, string> = {
  rel_l2: 'rel_l2', mae: 'MAE', mse: 'MSE', skill: 'Skill vs persistence', err_p95: 'P95 point error / RMS v', ke_ratio: 'Kinetic-energy ratio',
};

export default function ErrorExplorer({ id, models, onClose }: { id: string; models: UpstreamModel[]; onClose: () => void }) {
  const { data, loading, error, reload } = useRunSummaries(models);
  const nodes = useStore((s) => s.nodes);
  const updateNodeData = useStore((s) => s.updateNodeData);
  const [key, setKey] = useState<Key>('rel_l2');
  const [off, setOff] = useState<Set<string>>(new Set());
  const [a, setA] = useState(0);
  const [b, setB] = useState(1);
  const [sel, setSel] = useState<number | null>(null);
  const [colorBy, setColorBy] = useState<'geom' | 'difficulty'>('geom');
  void id;

  const toggle = (k: string) => setOff((o) => { const n = new Set(o); n.has(k) ? n.delete(k) : n.add(k); return n; });
  const withDiag = models.filter((m) => data[m.key]?.diagnostics?.per_chunk);
  const shown = withDiag.filter((m) => !off.has(m.key));
  const chunks = (m: UpstreamModel): ChunkDiag[] => data[m.key]!.diagnostics!.per_chunk!;
  const ref = withDiag[0] ? chunks(withDiag[0]) : [];
  const geoms = Array.from(new Set(ref.map((c) => c.geom))).sort();
  const gcolor = (g: string) => `hsl(${(geoms.indexOf(g) * 360) / Math.max(geoms.length, 1)} 70% 60%)`;
  const ma = withDiag[Math.min(a, withDiag.length - 1)], mb = withDiag[Math.min(b, withDiag.length - 1)];

  const mean = useMemo(() => ref.map((_, i) => shown.reduce((s, m) => s + (chunks(m)[i]?.rel_l2 ?? 0), 0) / Math.max(shown.length, 1)), [ref, shown]);
  const lo = Math.min(...mean), hi = Math.max(...mean);

  const scatterPts: Point[] = ma && mb ? ref.map((c, i) => ({
    id: String(i), label: `#${i} ${c.name}`, x: chunks(ma)[i]?.[key] as number, y: chunks(mb)[i]?.[key] as number,
    color: colorBy === 'geom' ? gcolor(c.geom) : `hsl(${120 - 120 * ((mean[i] - lo) / (hi - lo || 1))} 70% 55%)`,
    selected: sel === i, onClick: () => setSel(i),
  })) : [];
  const winA = ma && mb ? chunks(ma).filter((c, i) => c.rel_l2 < chunks(mb)[i].rel_l2).length / Math.max(chunks(ma).length, 1) : 0;

  const hist: Series[] = histogram(shown.map((m) => ({ id: m.key, label: m.label, color: m.color, values: chunks(m).map((c) => c[key] as number) })), 20, key === 'rel_l2' || key === 'mse' || key === 'mae');
  const geomSeries = shown.map((m) => ({ id: m.key, label: m.label, color: m.color, values: geoms.map((g) => data[m.key]!.diagnostics!.by_geometry[g]?.rel_l2) }));

  const order = ref.map((_, i) => i).sort((x, y) => mean[y] - mean[x]);
  const addToReport = (idx: number) => {
    const rep = nodes.filter((n) => n.data.category === 'postprocessing' && n.data.postprocessingKind === 'benchmark_report');
    rep.forEach((n) => {
      const hp = (n.data as { hyperparams: Record<string, unknown> }).hyperparams;
      const cur = String(hp.samples ?? '').split(/[,\s;]+/).filter(Boolean);
      if (!cur.includes(String(idx))) {
        updateNodeData(n.id, { hyperparams: { ...hp, samples: [...cur, idx].join(', ') } } as Partial<SurroNodeData>);
      }
    });
  };

  const side = (
    <>
      <label>Metric
        <select value={key} onChange={(e) => setKey(e.target.value as Key)}>{Object.entries(KEYS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
      </label>
      <label>Scatter X (model A)
        <select value={a} onChange={(e) => setA(Number(e.target.value))}>{withDiag.map((m, i) => <option key={m.key} value={i}>{m.label}</option>)}</select>
      </label>
      <label>Scatter Y (model B)
        <select value={b} onChange={(e) => setB(Number(e.target.value))}>{withDiag.map((m, i) => <option key={m.key} value={i}>{m.label}</option>)}</select>
      </label>
      <label>Colour points by
        <select value={colorBy} onChange={(e) => setColorBy(e.target.value as 'geom' | 'difficulty')}>
          <option value="geom">Geometry</option><option value="difficulty">Difficulty (mean error)</option>
        </select>
      </label>
      <ModelChips models={withDiag} off={off} toggle={toggle} />
    </>
  );

  const selChunk = sel != null ? ref[sel] : null;
  return (
    <ExplorerShell title="Error Explorer" onClose={onClose} side={side} onReload={reload} loading={loading}>
      {error && <p className="callout callout--error">{error}</p>}
      {!withDiag.length && !loading && <p className="callout">No stored diagnostics found. Train the connected models once (Run); results are saved next to the checkpoints.</p>}
      {ma && mb && (
        <div className="explorer__grid">
          <div className="explorer__card">
            <h3>Per test chunk: {ma.label} (x) vs {mb.label} (y) — points below the diagonal: B better</h3>
            <Scatter points={scatterPts} xLabel={`${ma.label} ${KEYS[key]}`} yLabel={`${mb.label} ${KEYS[key]}`} diagonal logX={key === 'rel_l2'} logY={key === 'rel_l2'} />
            <p className="muted">{ma.label} is better on {(100 * winA).toFixed(0)} % of {ref.length} chunks. Click a point to inspect the chunk.
              {colorBy === 'geom' && ' Geometries: ' + geoms.join(', ')}</p>
          </div>
          <div className="explorer__card">
            <h3>Distribution of {KEYS[key]} over test chunks</h3>
            <LineChart series={hist} xLabel={KEYS[key]} yLabel="chunks" logX={key === 'rel_l2' || key === 'mse' || key === 'mae'} height={320} />
          </div>
          <div className="explorer__card">
            <h3>rel_l2 per geometry</h3>
            <GroupedBars cats={geoms} series={geomSeries} yLabel="rel_l2" />
          </div>
          <div className="explorer__card">
            <h3>{selChunk ? `Chunk #${sel} · ${selChunk.name}` : 'Select a chunk (scatter or table)'}</h3>
            {selChunk && sel != null && (
              <>
                <table className="xtable">
                  <thead><tr><th>Model</th><th>rel_l2</th><th>Skill</th><th>MAE</th><th>P95 err</th><th>KE ratio</th></tr></thead>
                  <tbody>{shown.map((m) => { const c = chunks(m)[sel]; return (
                    <tr key={m.key}><td>{m.label}</td><td>{c.rel_l2.toFixed(4)}</td><td>{c.skill.toFixed(3)}</td><td>{c.mae.toFixed(3)}</td><td>{c.err_p95?.toFixed(3) ?? '–'}</td><td>{c.ke_ratio?.toFixed(3) ?? '–'}</td></tr>); })}</tbody>
                </table>
                <LineChart height={220} xLabel="forecast step" yLabel="rel_l2" series={[
                  ...shown.map((m) => ({ id: m.key, label: m.label, color: m.color, x: [1, 2, 3, 4, 5], y: chunks(m)[sel].rel_step })),
                  { id: 'pers', label: 'persistence', color: '#94a3b8', dash: true, x: [1, 2, 3, 4, 5], y: ref[sel].pers_step },
                ]} />
                <div className="btn-row">
                  <span className="muted">Test index <b>{sel}</b> — use it in Field Slice Video / Slice Explorer (case_index) or Benchmark Report (samples).</span>
                  <button type="button" className="btn btn--primary btn--sm" onClick={() => addToReport(sel)}>Add to Benchmark Report samples</button>
                </div>
              </>
            )}
          </div>
        </div>
      )}
      {ref.length > 0 && (
        <div className="explorer__card">
          <h3>Hardest chunks (mean rel_l2 over shown models)</h3>
          <table className="xtable">
            <thead><tr><th>#</th><th>Chunk</th><th>Geometry</th><th>Mean rel_l2</th>{shown.map((m) => <th key={m.key}>{m.label}</th>)}</tr></thead>
            <tbody>{order.slice(0, 15).map((i) => (
              <tr key={i} className={`is-clickable ${sel === i ? 'is-selected' : ''}`} onClick={() => setSel(i)}>
                <td>{i}</td><td>{ref[i].name}</td><td>{ref[i].geom}</td><td>{mean[i].toFixed(4)}</td>
                {shown.map((m) => <td key={m.key}>{chunks(m)[i].rel_l2.toFixed(4)}</td>)}
              </tr>))}</tbody>
          </table>
        </div>
      )}
    </ExplorerShell>
  );
}
