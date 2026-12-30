import { useCallback, useEffect, useMemo, useState } from 'react';
import useStore from '../../store';
import * as api from '../../api';
import { checkpointKey, taskKeySuffix } from '../../catalog';
import { PALETTE } from '../charts/Plot';
import type { RunSummary } from '../../types';

export interface UpstreamModel { nodeId: string; label: string; key: string; color: string }

/** Every field-model regressor upstream of ``id`` (top to bottom on the canvas). */
export function useUpstreamModels(id: string): UpstreamModel[] {
  const nodes = useStore((s) => s.nodes);
  const edges = useStore((s) => s.edges);
  return useMemo(() => {
    const seen = new Set<string>();
    const stack = [id];
    const found: { n: (typeof nodes)[number]; key: string }[] = [];
    while (stack.length) {
      const cur = stack.pop()!;
      for (const e of edges) {
        if (e.target !== cur || seen.has(e.source)) continue;
        seen.add(e.source);
        const n = nodes.find((x) => x.id === e.source);
        if (!n) continue;
        if (n.data.category === 'regressor' && n.data.model) {
          const base = checkpointKey[n.data.model as keyof typeof checkpointKey];
          if (base) found.push({ n, key: base + taskKeySuffix(n.id, nodes, edges) });
        }
        stack.push(e.source);
      }
    }
    found.sort((a, b) => a.n.position.y - b.n.position.y || a.n.position.x - b.n.position.x);
    return found.map(({ n, key }, i) => ({
      nodeId: n.id, key, label: String(n.data.label ?? n.data.model), color: PALETTE[i % PALETTE.length],
    }));
  }, [id, nodes, edges]);
}

/** Loads the run summaries stored next to the checkpoints (newest per model). */
export function useRunSummaries(models: UpstreamModel[]) {
  const [data, setData] = useState<Record<string, RunSummary | null>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const keyStr = models.map((m) => m.key).join(',');

  const load = useCallback(async () => {
    if (!keyStr) return;
    setLoading(true);
    setError(null);
    const res = await api.fieldModelSummaries(keyStr.split(','));
    setLoading(false);
    if (!res.ok) setError(res.error);
    else setData(res.summaries);
  }, [keyStr]);

  useEffect(() => { void load(); }, [load]);
  return { data, loading, error, reload: load };
}
