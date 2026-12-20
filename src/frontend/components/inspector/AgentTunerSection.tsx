import { lazy, Suspense, useState } from 'react';
import useStore from '../../store';
import type {
  HPTuneParam,
  HPTunerNodeData,
  InputNodeData,
  RegressorNodeData,
  SurroEdge,
  SurroNode,
  SurroNodeData,
} from '../../types';
import { fmtMetric, humanize, selectOptions } from '../../catalog';
import { runAgentHPTuning, stopAgentHPTuning, type HPTuningDataInfo } from '../../api';
import Icon from '../Icon';
import { HyperParamField, NumberInput, Section, SegmentedControl } from './Fields';

const HPTunerAnalytics = lazy(() => import('../charts/HPTunerAnalytics'));

/** Sensible search ranges for common numeric hyperparameters. */
const defaultRanges: Record<string, { min: number; max: number; step: number }> = {
  learning_rate: { min: 1e-5, max: 0.1, step: 1e-5 },
  epochs: { min: 10, max: 1000, step: 1 },
  hidden_layers: { min: 1, max: 10, step: 1 },
  neurons_per_layer: { min: 8, max: 512, step: 8 },
  batch_size: { min: 4, max: 512, step: 4 },
  dropout: { min: 0, max: 0.8, step: 0.05 },
  alpha: { min: 0.001, max: 100, step: 0.001 },
  gamma: { min: 0.001, max: 10, step: 0.001 },
  degree: { min: 1, max: 10, step: 1 },
  weight_decay: { min: 0, max: 0.1, step: 0.001 },
  gradient_clipping: { min: 0, max: 10, step: 0.1 },
  lr_scheduler_step_size: { min: 1, max: 50, step: 1 },
  lr_scheduler_gamma: { min: 0.01, max: 1, step: 0.01 },
  lr_scheduler_patience: { min: 1, max: 50, step: 1 },
  early_stopping_patience: { min: 1, max: 100, step: 1 },
  output_dim: { min: 1, max: 256, step: 1 },
};

function rangeFor(key: string, v: number) {
  if (defaultRanges[key]) return defaultRanges[key];
  if (Number.isInteger(v) && v > 0) return { min: Math.max(1, Math.floor(v / 5)), max: v * 5, step: 1 };
  if (v > 0) return { min: v / 10, max: v * 10, step: v / 100 };
  return { min: 0, max: 1, step: 0.01 };
}

/** Walk upstream from a predictor to collect data metadata for the agent prompt. */
function collectDataInfo(startId: string, nodes: SurroNode[], edges: SurroEdge[]): HPTuningDataInfo | undefined {
  const parents = new Map<string, string[]>();
  for (const e of edges) parents.set(e.target, [...(parents.get(e.target) ?? []), e.source]);
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const seen = new Set<string>();
  const stack = [startId];
  const inputs: InputNodeData[] = [];
  let holdoutRatio: number | undefined;
  let hasSplit = false;

  while (stack.length) {
    const id = stack.pop()!;
    if (seen.has(id)) continue;
    seen.add(id);
    const d = byId.get(id)?.data;
    if (d?.category === 'input') inputs.push(d);
    if (d?.category === 'feature_engineering' && d.method === 'DatasetSplit' && d.hyperparams.data_kind !== '3d_field') {
      hasSplit = true;
      holdoutRatio = Number(d.hyperparams.test_ratio);
    }
    stack.push(...(parents.get(id) ?? []));
  }
  if (!inputs.length) return undefined;
  const last = inputs[inputs.length - 1];
  return {
    n_features: inputs.reduce((a, d) => a + d.features.length, 0),
    n_labels: inputs.reduce((a, d) => a + d.labels.length, 0),
    feature_names: inputs.flatMap((d) => d.features),
    label_names: inputs.flatMap((d) => d.labels),
    input_kind: last.inputKind,
    file_name: last.fileName,
    source: last.source,
    holdout_ratio: holdoutRatio,
    has_train_test_split: hasSplit,
  };
}

function ParamCard({ p, onChange }: { p: HPTuneParam; onChange: (p: HPTuneParam) => void }) {
  const [discreteText, setDiscreteText] = useState((p.discreteValues ?? []).join('; '));
  const options = p.options ?? [];
  const chosen = p.selectedOptions ?? options;

  return (
    <li className={`tune-card${p.selected ? ' tune-card--on' : ''}`}>
      <label className="tune-card__head">
        <input type="checkbox" checked={p.selected} onChange={() => onChange({ ...p, selected: !p.selected })} />
        <span className="tune-card__name">{humanize(p.key)}</span>
        <span className="tune-card__current mono">{String(p.currentValue)}</span>
      </label>

      {p.selected && p.type === 'number' && (
        <div className="tune-card__body">
          <SegmentedControl
            label={`${p.key} search mode`}
            value={p.useDiscreteValues ? 'discrete' : 'range'}
            onChange={(m) => onChange({ ...p, useDiscreteValues: m === 'discrete' })}
            options={[{ value: 'range', label: 'Range' }, { value: 'discrete', label: 'Values' }]}
          />
          {p.useDiscreteValues ? (
            <input
              className="input input--mono"
              type="text"
              placeholder="e.g. 32; 64; 128"
              aria-label={`${p.key} values separated by semicolons`}
              value={discreteText}
              onChange={(e) => setDiscreteText(e.target.value)}
              onBlur={() =>
                onChange({
                  ...p,
                  discreteValues: discreteText.split(';').map((s) => s.trim()).filter(Boolean)
                    .map((s) => (Number.isNaN(Number(s)) ? s : Number(s))),
                })
              }
            />
          ) : (
            <div className="range-grid">
              {(['min', 'max', 'step'] as const).map((f) => (
                <label key={f} className="range-grid__cell">
                  <span>{f}</span>
                  <NumberInput value={p[f] ?? 0} onChange={(v) => onChange({ ...p, [f]: v })} />
                </label>
              ))}
            </div>
          )}
        </div>
      )}

      {p.selected && p.type === 'string' && options.length > 1 && (
        <div className="tune-card__body chips">
          {options.map((o) => {
            const on = chosen.includes(o);
            return (
              <button
                key={o}
                type="button"
                aria-pressed={on}
                className={`chip${on ? ' chip--on' : ''}`}
                onClick={() => {
                  const next = on ? chosen.filter((x) => x !== o) : [...chosen, o];
                  if (next.length) onChange({ ...p, selectedOptions: next });
                }}
              >
                {o}
              </button>
            );
          })}
        </div>
      )}
    </li>
  );
}

export default function AgentTunerSection({ id, data }: { id: string; data: HPTunerNodeData }) {
  const nodes = useStore((s) => s.nodes);
  const edges = useStore((s) => s.edges);
  const updateNodeData = useStore((s) => s.updateNodeData);
  const notify = useStore((s) => s.notify);
  const [view, setView] = useState<'setup' | 'results'>('setup');
  const [stopping, setStopping] = useState(false);

  const patch = (p: Partial<HPTunerNodeData>, history = true) =>
    updateNodeData(id, p as Partial<SurroNodeData>, { history });

  const neighbourIds = new Set(edges.filter((e) => e.target === id).map((e) => e.source));
  const predictor = nodes.find(
    (n): n is SurroNode & { data: RegressorNodeData } => neighbourIds.has(n.id) && n.data.category === 'regressor',
  );
  const running = data.tuningStatus === 'running';
  const params = data.tunableParams ?? [];
  const selected = params.filter((p) => p.selected);
  const hasSplit = !!data.hasUpstreamTrainTestSplit;
  const metricSource = data.hyperparams.metric_source === 'holdout' && hasSplit ? 'holdout' : 'train';
  const results = data.tuningResults ?? [];

  const loadParams = () => {
    if (!predictor) return;
    const info = collectDataInfo(predictor.id, nodes, edges);
    const tunable: HPTuneParam[] = Object.entries(predictor.data.hyperparams).map(([key, value]) => {
      const type = typeof value === 'number' ? 'number' : typeof value === 'boolean' ? 'boolean' : 'string';
      return {
        key,
        type,
        currentValue: value,
        selected: false,
        ...(type === 'number' ? rangeFor(key, value as number) : {}),
        ...(type === 'string' ? { options: selectOptions[key]?.map((o) => o.value) ?? [String(value)] } : {}),
      };
    });
    patch({
      connectedPredictorId: predictor.id,
      hasUpstreamTrainTestSplit: !!info?.has_train_test_split,
      tunableParams: tunable,
      tuningStatus: 'idle',
      tuningResults: undefined,
      bestConfig: undefined,
      bestScore: undefined,
      tuningError: undefined,
    });
  };

  const start = async () => {
    const s = useStore.getState();
    const predictorId = data.connectedPredictorId!;
    const tab = s.tabs.find((t) => t.id === s.activeTabId);
    patch({ tuningStatus: 'running', tuningError: undefined }, false);
    const res = await runAgentHPTuning({
      nodes: s.nodes.map((n) => ({ id: n.id, type: n.type, data: n.data })),
      edges: s.edges.map((e) => ({ source: e.source, target: e.target, sourceHandle: e.sourceHandle, targetHandle: e.targetHandle })),
      tuner_node_id: id,
      predictor_node_id: predictorId,
      canvas_id: s.activeTabId,
      canvas_name: tab?.name,
      selected_params: selected.map((p) => ({
        key: p.key,
        type: p.type,
        currentValue: p.currentValue,
        min: p.min,
        max: p.max,
        step: p.step,
        options: p.selectedOptions ?? p.options,
        discreteValues: p.useDiscreteValues ? p.discreteValues : undefined,
      })),
      n_iterations: Number(data.hyperparams.n_iterations) || 50,
      exploration_rate: Number(data.hyperparams.exploration_rate) || 0.1,
      scoring_metric: String(data.hyperparams.scoring_metric || 'r2'),
      metric_source: metricSource,
      seed: s.globalSeed,
      data_info: collectDataInfo(predictorId, s.nodes, s.edges),
    });
    setStopping(false);
    if (!res.ok) {
      patch({ tuningStatus: 'error', tuningError: res.error }, false);
      return notify(`HP tuning failed: ${res.error}`, 'error');
    }
    patch({
      tuningStatus: res.stopped ? 'stopped' : 'done',
      tuningResults: res.history,
      bestConfig: res.best_config,
      bestScore: res.best_score,
    }, false);
    setView('results');
    notify(res.stopped ? 'HP tuning stopped.' : 'HP tuning finished.', res.stopped ? 'info' : 'success');
  };

  const stop = async () => {
    setStopping(true);
    const res = await stopAgentHPTuning({ tuner_node_id: id, canvas_id: useStore.getState().activeTabId });
    if (!res.ok) {
      setStopping(false);
      notify(`Could not stop tuning: ${res.error}`, 'error');
    }
  };

  const applyBest = () => {
    const target = nodes.find((n) => n.id === data.connectedPredictorId);
    if (!target || target.data.category !== 'regressor' || !data.bestConfig) return;
    updateNodeData(target.id, { hyperparams: { ...target.data.hyperparams, ...data.bestConfig } } as Partial<SurroNodeData>);
    notify(`Applied best configuration to “${target.data.label}”.`, 'success');
  };

  const connectedLabel = nodes.find((n) => n.id === data.connectedPredictorId)?.data.label;

  return (
    <>
      {results.length > 0 && (
        <SegmentedControl
          label="Tuner view"
          value={view}
          onChange={setView}
          options={[{ value: 'setup', label: 'Setup' }, { value: 'results', label: `Results · ${results.length}` }]}
        />
      )}

      {(view === 'setup' || !results.length) && (
        <>
          <Section title="Agent">
            <div className="field-grid">
              {(['n_iterations', 'exploration_rate', 'scoring_metric'] as const).map((k) => (
                <HyperParamField key={k} name={k} value={data.hyperparams[k]}
                  onChange={(v) => patch({ hyperparams: { ...data.hyperparams, [k]: v } })} />
              ))}
            </div>
            <div className="field">
              <span className="field__label">Optimise on</span>
              <SegmentedControl
                label="Metric source"
                value={metricSource}
                onChange={(v) => patch({ hyperparams: { ...data.hyperparams, metric_source: v } })}
                options={[
                  { value: 'train', label: 'Training set' },
                  { value: 'holdout', label: 'Holdout set', disabled: !hasSplit },
                ]}
              />
              {!hasSplit && <p className="muted">Holdout needs a Dataset Split upstream of the regressor.</p>}
            </div>
          </Section>

          <Section
            title="Search space"
            aside={params.length > 0 ? <span className="pill">{selected.length} / {params.length} selected</span> : undefined}
          >
            {!predictor ? (
              <p className="callout">Connect a regressor’s output to this tuner, then load its hyperparameters.</p>
            ) : (
              <button type="button" className="btn btn--ghost" onClick={loadParams} disabled={running}>
                <Icon name="refresh" size={14} />
                {params.length ? `Reload from “${predictor.data.label}”` : `Load from “${predictor.data.label}”`}
              </button>
            )}
            {params.length > 0 && connectedLabel && predictor?.id !== data.connectedPredictorId && (
              <p className="callout callout--warn">These parameters belong to “{connectedLabel}”. Reload to switch.</p>
            )}
            {params.length > 0 && (
              <ul className="tune-list">
                {params.map((p) => (
                  <ParamCard
                    key={p.key}
                    p={p}
                    onChange={(np) => patch({ tunableParams: params.map((q) => (q.key === np.key ? np : q)) })}
                  />
                ))}
              </ul>
            )}
          </Section>

          {params.length > 0 && (
            <div className="btn-row">
              <button type="button" className="btn btn--primary" onClick={start} disabled={running || !selected.length}>
                <Icon name={running ? 'loader' : 'play'} size={14} className={running ? 'spin' : undefined} />
                {running ? 'Tuning…' : 'Start tuning'}
              </button>
              <button type="button" className="btn btn--danger" onClick={stop} disabled={!running || stopping}>
                <Icon name="stop" size={14} />
                {stopping ? 'Stopping…' : 'Stop'}
              </button>
            </div>
          )}
          {data.tuningStatus === 'error' && data.tuningError && <p className="callout callout--error">{data.tuningError}</p>}
        </>
      )}

      {view === 'results' && results.length > 0 && (
        <>
          {data.bestConfig && data.bestScore != null && (
            <Section title="Best configuration">
              <div className="best">
                <div className="best__score">
                  <span>{String(data.hyperparams.scoring_metric).toUpperCase()} ({metricSource})</span>
                  <strong className="mono">{fmtMetric(data.bestScore)}</strong>
                </div>
                <dl className="kv">
                  {Object.entries(data.bestConfig).map(([k, v]) => (
                    <div key={k}><dt>{humanize(k)}</dt><dd className="mono">{String(v)}</dd></div>
                  ))}
                </dl>
                <button type="button" className="btn btn--primary" onClick={applyBest}>
                  <Icon name="check" size={14} /> Apply to regressor
                </button>
              </div>
            </Section>
          )}
          <Section title="Iterations">
            <div className="table-wrap table-wrap--tall">
              <table className="table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Score</th>
                    {results.some((r) => r.holdout_score != null) && <th>Holdout</th>}
                    {results.some((r) => r.n_params != null) && <th>Params</th>}
                    <th>Config</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.iteration} className={data.bestScore != null && Math.abs(r.score - data.bestScore) < 1e-12 ? 'table__row--best' : ''}>
                      <td>{r.iteration}</td>
                      <td className="mono">{fmtMetric(r.score)}</td>
                      {results.some((x) => x.holdout_score != null) && <td className="mono">{fmtMetric(r.holdout_score)}</td>}
                      {results.some((x) => x.n_params != null) && <td className="mono">{r.n_params?.toLocaleString() ?? '—'}</td>}
                      <td className="muted">
                        {Object.entries(r.config).map(([k, v]) => `${k}=${typeof v === 'number' ? +v.toPrecision(4) : v}`).join(', ')}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>
          <Section title="Analytics">
            <Suspense fallback={<p className="muted">Loading charts…</p>}>
              <HPTunerAnalytics
                history={results}
                tunableParams={params}
                scoringMetric={String(data.hyperparams.scoring_metric || 'r2')}
              />
            </Suspense>
          </Section>
        </>
      )}
    </>
  );
}
