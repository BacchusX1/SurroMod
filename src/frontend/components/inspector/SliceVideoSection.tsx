import { useCallback, useEffect, useRef, useState } from 'react';
import useStore from '../../store';
import * as api from '../../api';
import { checkpointKey } from '../../catalog';
import type { HyperParams, SurroNodeData, VideoResult } from '../../types';

type Layout = 'row' | 'column';

/** Checkpoint key of the field-model regressor feeding this node (searching upstream). */
function upstreamModelKey(
  id: string,
  nodes: { id: string; data: { category: string; model?: string } }[],
  edges: { source: string; target: string }[],
): string | undefined {
  const seen = new Set<string>();
  const stack = [id];
  while (stack.length) {
    const cur = stack.pop()!;
    for (const e of edges) {
      if (e.target !== cur || seen.has(e.source)) continue;
      seen.add(e.source);
      const n = nodes.find((x) => x.id === e.source);
      if (n?.data.category === 'regressor' && n.data.model) {
        const key = checkpointKey[n.data.model as keyof typeof checkpointKey];
        if (key) return key;
      }
      stack.push(e.source);
    }
  }
  return undefined;
}

/**
 * Renders the slice video straight from the newest trained checkpoint, so after a
 * page reload + workflow load no pipeline run is needed. The theme follows the
 * app theme; the layout can be switched between side-by-side and stacked.
 */
export default function SliceVideoSection({ id, hyperparams }: { id: string; hyperparams: HyperParams }) {
  const theme = useStore((s) => s.theme);
  const updateNodeData = useStore((s) => s.updateNodeData);
  const nodes = useStore((s) => s.nodes);
  const edges = useStore((s) => s.edges);
  const runResult = useStore((s) => s.nodeResults[id]) as VideoResult | undefined;
  const layout = (hyperparams.layout === 'column' ? 'column' : 'row') as Layout;

  const [shown, setShown] = useState<VideoResult | null>(runResult && 'video_file' in runResult ? runResult : null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const seq = useRef(0);

  // A fresh pipeline run replaces the shown image.
  useEffect(() => {
    if (runResult && 'video_file' in runResult) setShown(runResult);
  }, [runResult]);

  const render = useCallback(
    async (opts: { layout?: Layout; force?: boolean } = {}) => {
      const digester = nodes.find((n) => n.data.category === 'input' && n.data.inputKind === '3d_field');
      const split = nodes.find(
        (n) => n.data.category === 'feature_engineering' && n.data.hyperparams.data_kind === '3d_field',
      );
      if (!digester || !split) {
        setError('Needs a 3D Field Digester and a Dataset Split (3D field) on the canvas.');
        return;
      }
      const mine = ++seq.current;
      setBusy(true);
      setError(null);
      const res = await api.renderSliceVideo({
        digester_hp: (digester.data as { hyperparams?: HyperParams }).hyperparams ?? {},
        split_hp: split.data.hyperparams as HyperParams,
        case_index: Number(hyperparams.case_index),
        plane: String(hyperparams.plane),
        slice_idx: Number(hyperparams.slice_idx),
        quantity: String(hyperparams.quantity),
        theme,
        layout: opts.layout ?? layout,
        force: !!opts.force,
        model_key: upstreamModelKey(id, nodes, edges),
      });
      if (mine !== seq.current) return;
      setBusy(false);
      if (!res.ok) {
        setError(res.error);
        return;
      }
      setShown({ video_file: res.video_file, case: res.case, video_version: res.video_version });
      setInfo(`${res.checkpoint} · test chunk ${res.case} of ${res.n_test_chunks}`);
    },
    [nodes, edges, id, hyperparams, theme, layout],
  );

  // Pick up the last training automatically when the node is opened.
  const auto = useRef(false);
  useEffect(() => {
    if (!auto.current && !shown) {
      auto.current = true;
      void render();
    }
  }, [render, shown]);

  const setLayout = (next: Layout) => {
    updateNodeData(id, { hyperparams: { ...hyperparams, layout: next, theme } } as Partial<SurroNodeData>);
    void render({ layout: next });
  };

  return (
    <div className="slice-video">
      <div className="btn-row">
        <button type="button" className="btn btn--primary btn--sm" disabled={busy} onClick={() => render({ force: true })}>
          {busy ? 'Rendering…' : 'Render from last training'}
        </button>
        <button
          type="button"
          className="btn btn--ghost btn--sm"
          disabled={busy}
          onClick={() => setLayout(layout === 'row' ? 'column' : 'row')}
          title="Show ground truth / prediction / error side by side or stacked"
        >
          {layout === 'row' ? 'Stack images' : 'Side by side'}
        </button>
      </div>
      {error && <p className="callout callout--error">{error}</p>}
      {info && <p className="muted">{info}</p>}
      {shown && (
        <img
          className="plot-img plot-img--themed"
          src={api.reportUrl(shown.video_file, shown.video_version)}
          alt={`Ground truth, prediction and error slice animation for ${shown.case}`}
        />
      )}
    </div>
  );
}
