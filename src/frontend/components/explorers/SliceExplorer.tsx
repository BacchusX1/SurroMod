import { useEffect, useRef, useState } from 'react';
import useStore from '../../store';
import * as api from '../../api';
import { ExplorerShell, ModelChips } from './ExplorerShell';
import { useRunSummaries, type UpstreamModel } from './useRunSummaries';
import type { HyperParams, SurroNodeData } from '../../types';

/** Interactive slice viewer: scrub case / plane / slice / forecast step for several models at once. */
export default function SliceExplorer({ id, models, hyperparams, onClose }: { id: string; models: UpstreamModel[]; hyperparams: HyperParams; onClose: () => void }) {
  const theme = useStore((s) => s.theme);
  const nodes = useStore((s) => s.nodes);
  const updateNodeData = useStore((s) => s.updateNodeData);
  const { data } = useRunSummaries(models);
  const [off, setOff] = useState<Set<string>>(new Set());
  const [layout, setLayout] = useState<'row' | 'column'>('row');
  const [frames, setFrames] = useState<{ model_key: string; png: string }[]>([]);
  const [caseNames, setCaseNames] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);

  const hp = { case_index: 0, plane: 'xz', resolution: 3, slice_idx: 1, quantity: 'velocity_magnitude', time_step: 4, ...hyperparams };
  const set = (patch: Record<string, unknown>) => updateNodeData(id, { hyperparams: { ...hyperparams, ...patch } } as Partial<SurroNodeData>);
  const toggle = (k: string) => setOff((o) => { const n = new Set(o); n.has(k) ? n.delete(k) : n.add(k); return n; });
  const active = models.filter((m) => !off.has(m.key));
  const sig = JSON.stringify([hp, active.map((m) => m.key), theme, layout]);

  useEffect(() => {
    const digester = nodes.find((n) => n.data.category === 'input' && n.data.inputKind === '3d_field');
    const split = nodes.find((n) => n.data.category === 'feature_engineering' && n.data.hyperparams.data_kind === '3d_field');
    if (!digester || !split) { setError('Needs a 3D Field Digester and a Dataset Split (3D field) on the canvas.'); return; }
    if (!active.length) return;
    const mine = ++seq.current;
    const t = setTimeout(async () => {
      setBusy(true); setError(null);
      const res = await api.sliceFrames({
        digester_hp: (digester.data as { hyperparams?: HyperParams }).hyperparams ?? {},
        split_hp: split.data.hyperparams as HyperParams,
        case_index: Number(hp.case_index), plane: String(hp.plane), resolution: Number(hp.resolution), slice_idx: Number(hp.slice_idx),
        quantity: String(hp.quantity), time_step: Number(hp.time_step), theme, layout, model_keys: active.map((m) => m.key),
      });
      if (mine !== seq.current) return;
      setBusy(false);
      if (!res.ok) { setError(res.error); return; }
      setFrames(res.frames); setCaseNames(res.case_names);
      if (Object.keys(res.errors).length) setError(Object.entries(res.errors).map(([k, v]) => `${k}: ${v}`).join(' · '));
    }, 300);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig]);

  const rel = (m: UpstreamModel) => data[m.key]?.diagnostics?.per_chunk?.[Number(hp.case_index)]?.rel_l2;
  const side = (
    <>
      <label>Test case #{Number(hp.case_index)}{caseNames[Number(hp.case_index)] ? ` · ${caseNames[Number(hp.case_index)]}` : ''}
        <input type="range" min={0} max={Math.max(caseNames.length - 1, 0)} value={Number(hp.case_index)} onChange={(e) => set({ case_index: Number(e.target.value) })} />
        <input type="number" min={0} value={Number(hp.case_index)} onChange={(e) => set({ case_index: Math.max(0, Number(e.target.value)) })} />
      </label>
      <label>Plane
        <select value={String(hp.plane)} onChange={(e) => set({ plane: e.target.value })}>{['xy', 'xz', 'yz'].map((p) => <option key={p}>{p}</option>)}</select>
      </label>
      <label>Slices in domain: {Number(hp.resolution)}
        <input type="range" min={1} max={9} value={Number(hp.resolution)} onChange={(e) => set({ resolution: Number(e.target.value), slice_idx: Math.min(Number(hp.slice_idx), Number(e.target.value) - 1) })} />
      </label>
      <label>Slice {Number(hp.slice_idx) + 1} / {Number(hp.resolution)}
        <input type="range" min={0} max={Number(hp.resolution) - 1} value={Number(hp.slice_idx)} onChange={(e) => set({ slice_idx: Number(e.target.value) })} />
      </label>
      <label>Forecast step t+{Number(hp.time_step) + 1}
        <input type="range" min={0} max={4} value={Number(hp.time_step)} onChange={(e) => set({ time_step: Number(e.target.value) })} />
      </label>
      <label>Quantity
        <select value={String(hp.quantity)} onChange={(e) => set({ quantity: e.target.value })}>
          {[['velocity_magnitude', '|v|'], ['velocity_x', 'vₓ'], ['velocity_y', 'v_y'], ['velocity_z', 'v_z']].map(([v, l]) => <option key={v} value={v}>{l}</option>)}
        </select>
      </label>
      <label>Panels
        <select value={layout} onChange={(e) => setLayout(e.target.value as 'row' | 'column')}><option value="row">Side by side</option><option value="column">Stacked</option></select>
      </label>
      <ModelChips models={models} off={off} toggle={toggle} />
    </>
  );

  return (
    <ExplorerShell title="Slice Explorer" onClose={onClose} side={side}>
      {busy && <p className="muted">Rendering…</p>}
      {error && <p className="callout callout--error">{error}</p>}
      <div className="slice-frames">
        {frames.map((f) => {
          const m = models.find((x) => x.key === f.model_key);
          const r = m ? rel(m) : undefined;
          return (
            <figure key={f.model_key}>
              <figcaption><i style={{ background: m?.color, display: 'inline-block', width: 10, height: 10, borderRadius: '50%', marginRight: 8 }} />
                {m?.label ?? f.model_key}{r != null ? ` · chunk rel_l2 ${r.toFixed(4)}` : ''}</figcaption>
              <img src={f.png} alt={`${m?.label} ground truth, prediction and error`} />
            </figure>
          );
        })}
      </div>
    </ExplorerShell>
  );
}
