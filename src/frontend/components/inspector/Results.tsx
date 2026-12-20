import { lazy, Suspense, useState } from 'react';
import type {
  DataSummaryResult,
  Metrics,
  MultiModelValidatorResult,
  NodeResult,
  TrainedModelResult,
  ValidatorResult,
  VideoResult,
} from '../../types';
import { fmtMetric } from '../../catalog';
import { reportUrl } from '../../api';
import { Section, SegmentedControl } from './Fields';

const LossCurve = lazy(() => import('../charts/LossCurve'));

const METRIC_LABEL: Record<string, string> = {
  r2: 'R²', rmse: 'RMSE', mae: 'MAE', mse: 'MSE', max_error: 'Max error', rel_l2: 'rel-L2',
};
const metricLabel = (k: string) => METRIC_LABEL[k] ?? k.toUpperCase();

export function MetricsGrid({ metrics }: { metrics: Metrics }) {
  return (
    <dl className="metrics">
      {Object.entries(metrics).map(([k, v]) => (
        <div key={k} className="metrics__item">
          <dt>{metricLabel(k)}</dt>
          <dd>{fmtMetric(v)}</dd>
        </div>
      ))}
    </dl>
  );
}

const b64 = (png: string) => `data:image/png;base64,${png}`;

function SplitToggle({ view, setView }: { view: 'train' | 'holdout'; setView: (v: 'train' | 'holdout') => void }) {
  return (
    <SegmentedControl
      label="Evaluation set"
      value={view}
      onChange={setView}
      options={[{ value: 'train', label: 'Train' }, { value: 'holdout', label: 'Holdout' }]}
    />
  );
}

function SingleModelView({ result }: { result: ValidatorResult }) {
  const [view, setView] = useState<'train' | 'holdout'>('train');
  const active = view === 'holdout' && result.holdout ? result.holdout : result;
  return (
    <>
      {result.holdout && <SplitToggle view={view} setView={setView} />}
      <Section title="Overall">
        <MetricsGrid metrics={active.metrics} />
      </Section>
      {active.per_label.map((pl) => (
        <Section key={pl.label} title={pl.label}>
          <MetricsGrid metrics={pl.metrics} />
          {pl.plot && <img className="plot-img" src={b64(pl.plot)} alt={`True vs predicted for ${pl.label}`} />}
        </Section>
      ))}
    </>
  );
}

function MultiModelView({ result, plotsPerRow }: { result: MultiModelValidatorResult; plotsPerRow: number }) {
  const [view, setView] = useState<'train' | 'holdout'>('train');
  const active = view === 'holdout' && result.holdout ? result.holdout : result;
  const models = active.model_results;
  const metricKeys = Object.keys(models[0]?.metrics ?? {});
  const labels = models[0]?.per_label.map((pl) => pl.label) ?? [];

  return (
    <>
      {result.holdout && <SplitToggle view={view} setView={setView} />}
      <Section title="Model comparison">
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Model</th>
                {metricKeys.map((k) => <th key={k}>{metricLabel(k)}</th>)}
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.model_name}>
                  <td>{m.model_name}</td>
                  {metricKeys.map((k) => <td key={k} className="mono">{fmtMetric(m.metrics[k])}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {active.comparison_bar_plot && (
          <img className="plot-img" src={b64(active.comparison_bar_plot)} alt="Bar chart comparing model metrics" />
        )}
      </Section>
      {labels.map((label) => (
        <Section key={label} title={`True vs predicted · ${label}`}>
          <div className="plot-grid" style={{ gridTemplateColumns: `repeat(${Math.min(models.length, plotsPerRow)}, 1fr)` }}>
            {models.map((m) => {
              const plot = m.per_label.find((pl) => pl.label === label)?.plot;
              return plot ? (
                <figure key={m.model_name}>
                  <img className="plot-img" src={b64(plot)} alt={`${m.model_name}: true vs predicted for ${label}`} />
                  <figcaption>{m.model_name}</figcaption>
                </figure>
              ) : null;
            })}
          </div>
        </Section>
      ))}
    </>
  );
}

function TrainedModelView({ result }: { result: TrainedModelResult }) {
  const history = result.training_history;
  return (
    <>
      {result.metrics && (
        <Section title={result.n_test_chunks != null || history ? 'Test metrics' : 'Training metrics'}>
          <MetricsGrid metrics={result.metrics} />
          {result.n_params != null && <p className="muted">{result.n_params.toLocaleString()} trainable parameters</p>}
        </Section>
      )}
      {history && history.train_loss.length > 0 && (
        <Section title="Training history">
          <Suspense fallback={<p className="muted">Loading chart…</p>}>
            <LossCurve trainLoss={history.train_loss} valRelL2={history.val_rel_l2} />
          </Suspense>
        </Section>
      )}
    </>
  );
}

function DataSummaryView({ result }: { result: DataSummaryResult }) {
  const rows: [string, number | undefined][] = [
    ['Samples (train)', result.n_samples],
    ['Features', result.n_features],
    ['Holdout samples', result.n_holdout],
    ['Chunks', result.n_chunks],
    ['Train chunks', result.n_train_chunks],
    ['Validation chunks', result.n_val_chunks],
    ['Test chunks', result.n_test_chunks],
  ];
  const shown = rows.filter(([, v]) => v != null);
  if (!shown.length) return null;
  return (
    <Section title="Output">
      <dl className="kv">
        {shown.map(([k, v]) => (
          <div key={k}><dt>{k}</dt><dd className="mono">{v!.toLocaleString()}</dd></div>
        ))}
      </dl>
    </Section>
  );
}

function VideoView({ result }: { result: VideoResult }) {
  const url = reportUrl(result.video_file, result.video_version);
  return (
    <Section title={`Slice video · ${result.case}`} aside={<a className="link" href={url} download>Download</a>}>
      <img className="plot-img plot-img--themed" src={url} alt={`Ground truth, prediction and error slice animation for ${result.case}`} />
    </Section>
  );
}

/** Renders whatever the last pipeline run produced for a node. */
export default function NodeResultView({ result, plotsPerRow }: { result: NodeResult; plotsPerRow: number }) {
  if ('video_file' in result) return <VideoView result={result} />;
  if ('multi_model' in result) return <MultiModelView result={result} plotsPerRow={plotsPerRow} />;
  if ('per_label' in result) return <SingleModelView result={result} />;
  if ('metrics' in result || 'training_history' in result) return <TrainedModelView result={result as TrainedModelResult} />;
  return <DataSummaryView result={result as DataSummaryResult} />;
}
