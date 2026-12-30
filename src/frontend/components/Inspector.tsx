import { useCallback, useRef } from 'react';
import useStore from '../store';
import type {
  CodeExporterNodeData,
  FeatureEngineeringNodeData,
  HyperParams,
  RBLNodeData,
  RegressorNodeData,
  SurroNode,
  SurroNodeData,
  ValidatorNodeData,
} from '../types';
import { categoryMeta, defaultHyperparams, nodeSubtitle } from '../catalog';
import Icon from './Icon';
import { Field, HyperParamsEditor, NumberInput, Section, SegmentedControl } from './inspector/Fields';
import InputSection from './inspector/InputSection';
import AgentTunerSection from './inspector/AgentTunerSection';
import NodeResultView from './inspector/Results';
import SliceVideoSection from './inspector/SliceVideoSection';
import ExplorerSection from './inspector/ExplorerSection';

// ─── Per-category settings ──────────────────────────────────────────────────

function DatasetSplitSection({ id, data }: { id: string; data: FeatureEngineeringNodeData }) {
  const updateNodeData = useStore((s) => s.updateNodeData);
  const hp = data.hyperparams;
  const sum = Number(hp.train_ratio) + Number(hp.val_ratio) + Number(hp.test_ratio);

  const setKind = (kind: 'scalar' | '3d_field') => {
    if (kind === hp.data_kind) return;
    const defaults = defaultHyperparams({ ...data, hyperparams: { data_kind: kind } })!;
    updateNodeData(id, { hyperparams: { ...defaults } } as Partial<SurroNodeData>);
  };

  return (
    <>
      <div className="field">
        <span className="field__label">Data kind</span>
        <SegmentedControl
          label="Data kind"
          value={hp.data_kind === '3d_field' ? '3d_field' : 'scalar'}
          onChange={setKind}
          options={[{ value: 'scalar', label: 'Scalar' }, { value: '3d_field', label: '3D field' }]}
        />
      </div>
      {Math.abs(sum - 1) > 1e-6 && (
        <p className="callout callout--warn">Ratios sum to {sum.toFixed(2)} — they should add up to 1.</p>
      )}
      <HyperParamsEditor
        hyperparams={hp}
        onChange={(k, v) => updateNodeData(id, { hyperparams: { ...hp, [k]: v } } as Partial<SurroNodeData>)}
      />
    </>
  );
}

function HyperParamsSection({ id, hyperparams }: { id: string; hyperparams: HyperParams }) {
  const updateNodeData = useStore((s) => s.updateNodeData);
  return (
    <HyperParamsEditor
      hyperparams={hyperparams}
      onChange={(k, v) => updateNodeData(id, { hyperparams: { ...hyperparams, [k]: v } } as Partial<SurroNodeData>)}
    />
  );
}

function RegressorSection({ id, data }: { id: string; data: RegressorNodeData }) {
  const updateNodeData = useStore((s) => s.updateNodeData);
  return (
    <>
      {(data.model === 'MLP' || data.model === 'KRR') && (
        <div className="field">
          <span className="field__label" title="A transform regressor passes its predictions downstream as features.">
            Role<span className="field__hint-dot" aria-hidden="true">?</span>
          </span>
          <SegmentedControl
            label="Regressor role"
            value={data.role}
            onChange={(role) => updateNodeData(id, { role } as Partial<SurroNodeData>)}
            options={[{ value: 'final', label: 'Final predictor' }, { value: 'transform', label: 'Transform' }]}
          />
        </div>
      )}
      <HyperParamsSection id={id} hyperparams={data.hyperparams} />
    </>
  );
}

function RBLSection({ id, data }: { id: string; data: RBLNodeData }) {
  const updateNodeData = useStore((s) => s.updateNodeData);
  return (
    <>
      <p className="muted">
        Left input: base prediction <em>z</em>. Top input: representations. Feeds the residual target to the next regressor.
      </p>
      <div className="field-grid">
        {(['lambda_kernel', 'lambda_residual'] as const).map((k) => (
          <Field key={k} label={k === 'lambda_kernel' ? 'λ kernel' : 'λ residual'}>
            {(fid) => (
              <NumberInput id={fid} value={data[k]} min={0} onChange={(v) => updateNodeData(id, { [k]: v } as Partial<SurroNodeData>)} />
            )}
          </Field>
        ))}
      </div>
    </>
  );
}

function ValidatorSection({ id, data }: { id: string; data: ValidatorNodeData }) {
  const updateNodeData = useStore((s) => s.updateNodeData);
  if (data.validatorKind === 'flow_forecast_v4_validator') {
    return <p className="muted">Connect a field-model regressor (Finite Graph v4, DNN, PINN, CNN, …). Metrics are computed on its test chunks.</p>;
  }
  return (
    <>
      <p className="muted">Connect one or more regressors to evaluate and compare them.</p>
      <Field label="Plots per row">
        {(fid) => (
          <NumberInput id={fid} integer min={1} max={6} value={data.plotsPerRow}
            onChange={(v) => updateNodeData(id, { plotsPerRow: v } as Partial<SurroNodeData>)} />
        )}
      </Field>
    </>
  );
}

function CodeExporterSection({ id, data }: { id: string; data: CodeExporterNodeData }) {
  const updateNodeData = useStore((s) => s.updateNodeData);
  const exportCode = useStore((s) => s.exportCode);
  const busy = data.exportStatus === 'exporting';
  return (
    <>
      <p className="muted">Generates a standalone training script for a connected MLP or KRR pipeline.</p>
      <Field label="Output file">
        {(fid) => (
          <input id={fid} className="input input--mono" type="text" value={data.outputFilename ?? 'train.py'}
            onChange={(e) => updateNodeData(id, { outputFilename: e.target.value } as Partial<SurroNodeData>)} />
        )}
      </Field>
      <button type="button" className="btn btn--primary" onClick={() => exportCode(id)} disabled={busy}>
        <Icon name={busy ? 'loader' : 'code'} size={14} className={busy ? 'spin' : undefined} />
        {busy ? 'Exporting…' : 'Generate script'}
      </button>
      {data.exportStatus === 'done' && data.exportPath && (
        <p className="callout callout--ok">Written to <code>{data.exportPath}</code></p>
      )}
      {data.exportStatus === 'error' && data.exportError && <p className="callout callout--error">{data.exportError}</p>}
    </>
  );
}

function NodeSettings({ node }: { node: SurroNode }) {
  const { id, data } = node;
  switch (data.category) {
    case 'input':
      return <InputSection id={id} data={data} />;
    case 'feature_engineering':
      return (
        <Section title="Parameters">
          {data.method === 'DatasetSplit'
            ? <DatasetSplitSection id={id} data={data} />
            : <HyperParamsSection id={id} hyperparams={data.hyperparams} />}
        </Section>
      );
    case 'regressor':
      return <Section title="Parameters"><RegressorSection id={id} data={data} /></Section>;
    case 'rbl':
      return <Section title="Parameters"><RBLSection id={id} data={data} /></Section>;
    case 'rbl_aggregator':
      return <p className="muted">Sums the base prediction and the learned residual: ŷ = z + r. No parameters.</p>;
    case 'hp_tuner':
      return <AgentTunerSection id={id} data={data} />;
    case 'validator':
      return <Section title="Settings"><ValidatorSection id={id} data={data} /></Section>;
    case 'postprocessing':
      if (['training_explorer', 'error_explorer', 'slice_explorer'].includes(data.postprocessingKind)) {
        return <Section title="Explorer"><ExplorerSection id={id} kind={data.postprocessingKind} hyperparams={data.hyperparams} /></Section>;
      }
      if (data.postprocessingKind === 'benchmark_report') {
        return (
          <Section title="Parameters">
            <p className="muted">
              Connect every regressor to compare (they must share one Dataset Split). Run builds an HTML with
              scalar metrics and a slice video per model for each listed test sample.
            </p>
            <HyperParamsSection id={id} hyperparams={data.hyperparams} />
          </Section>
        );
      }
      return (
        <Section title="Parameters">
          <p className="muted">Needs a trained field-model upstream (a regressor or Flow Forecast Validator).</p>
          <HyperParamsSection id={id} hyperparams={data.hyperparams} />
          <SliceVideoSection id={id} hyperparams={data.hyperparams} />
        </Section>
      );
    case 'code_exporter':
      return <Section title="Export"><CodeExporterSection id={id} data={data} /></Section>;
  }
}

// ─── Inspector panel ────────────────────────────────────────────────────────

export default function Inspector() {
  const node = useStore((s) => s.nodes.find((n) => n.id === s.selectedNodeId));
  const result = useStore((s) => (s.selectedNodeId ? s.nodeResults[s.selectedNodeId] : undefined));
  const width = useStore((s) => s.inspectorWidth);
  const setInspectorWidth = useStore((s) => s.setInspectorWidth);
  const setSelectedNode = useStore((s) => s.setSelectedNode);
  const updateNodeData = useStore((s) => s.updateNodeData);
  const deleteNode = useStore((s) => s.deleteNode);
  const panelRef = useRef<HTMLElement>(null);

  const onResizeStart = useCallback(
    (e: React.PointerEvent) => {
      e.preventDefault();
      const startX = e.clientX;
      const startW = panelRef.current?.offsetWidth ?? width;
      const onMove = (ev: PointerEvent) => setInspectorWidth(startW + (startX - ev.clientX));
      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        document.body.classList.remove('is-resizing-x');
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      document.body.classList.add('is-resizing-x');
    },
    [width, setInspectorWidth],
  );

  if (!node) return null;
  const meta = categoryMeta[node.data.category];
  const plotsPerRow = node.data.category === 'validator' ? node.data.plotsPerRow : 3;

  return (
    <aside
      ref={panelRef}
      className="inspector"
      style={{ width, '--accent': meta.color } as React.CSSProperties}
      aria-label="Node inspector"
    >
      <div className="inspector__resize" onPointerDown={onResizeStart} role="separator" aria-orientation="vertical" aria-label="Resize inspector" />
      <header className="inspector__head">
        <span className="inspector__icon"><Icon name={meta.icon} size={16} /></span>
        <div className="inspector__titles">
          <input
            className="inspector__name"
            value={node.data.label}
            onChange={(e) => updateNodeData(node.id, { label: e.target.value })}
            aria-label="Node name"
          />
          <span className="inspector__kind">{meta.title} · {nodeSubtitle(node.data)}</span>
        </div>
        <button className="icon-btn" onClick={() => deleteNode(node.id)} aria-label="Delete node" title="Delete node">
          <Icon name="trash" size={15} />
        </button>
        <button className="icon-btn" onClick={() => setSelectedNode(null)} aria-label="Close inspector" title="Close">
          <Icon name="x" size={16} />
        </button>
      </header>

      <div className="inspector__body">
        <NodeSettings key={node.id} node={node} />
        {result && !('video_file' in result) && (
          <div className="inspector__results">
            <h3 className="inspector__results-title">Last run</h3>
            <NodeResultView result={result} plotsPerRow={plotsPerRow} />
          </div>
        )}
      </div>
    </aside>
  );
}
