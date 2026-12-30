import { memo, useState, type DragEvent } from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import useStore from '../store';
import { categoryMeta, fmtMetric, nodeSubtitle } from '../catalog';
import { structureColumns, uploadFile } from '../api';
import type {
  DataSummaryResult,
  HPTunerNodeData,
  InputNodeData,
  NodeResult,
  SurroNode,
  SurroNodeData,
  TrainedModelResult,
} from '../types';
import Icon from './Icon';

type Status = { tone: 'ok' | 'warn' | 'error' | 'busy' | 'muted'; text: string } | null;

const METRIC_ORDER = ['r2', 'rel_l2', 'rmse', 'mae'];
const METRIC_LABEL: Record<string, string> = { r2: 'R²', rel_l2: 'rel-L2', rmse: 'RMSE', mae: 'MAE' };

function headlineMetric(metrics: Record<string, number> | null | undefined): string | null {
  if (!metrics) return null;
  const key = METRIC_ORDER.find((k) => k in metrics);
  return key ? `${METRIC_LABEL[key]} ${fmtMetric(metrics[key])}` : null;
}

/** One-line status derived from the last run's result and the node's own state. */
function nodeStatus(data: SurroNodeData, result: NodeResult | undefined): Status {
  if (data.category === 'hp_tuner') {
    const d = data as HPTunerNodeData;
    if (d.tuningStatus === 'running') return { tone: 'busy', text: 'Tuning…' };
    if (d.tuningStatus === 'error') return { tone: 'error', text: 'Tuning failed' };
    if (d.bestScore != null) return { tone: 'ok', text: `Best ${fmtMetric(d.bestScore)}` };
    if (d.tuningStatus === 'stopped') return { tone: 'warn', text: 'Stopped' };
    return null;
  }
  if (data.category === 'code_exporter') {
    if (data.exportStatus === 'exporting') return { tone: 'busy', text: 'Exporting…' };
    if (data.exportStatus === 'done') return { tone: 'ok', text: 'Exported' };
    if (data.exportStatus === 'error') return { tone: 'error', text: 'Export failed' };
    return null;
  }
  if (!result) return null;
  if ('explorer' in result) return { tone: 'ok', text: `${result.models.length} models` };
  if ('report_file' in result) return { tone: 'ok', text: `Report · ${result.models.length} models` };
  if ('video_file' in result) return { tone: 'ok', text: 'Video ready' };
  if ('multi_model' in result) return { tone: 'ok', text: `${result.model_results.length} models compared` };
  if ('per_label' in result) return { tone: 'ok', text: headlineMetric(result.metrics) ?? 'Evaluated' };
  const trained = result as TrainedModelResult;
  if (trained.metrics) return { tone: 'ok', text: headlineMetric(trained.metrics) ?? 'Trained' };
  const d = result as DataSummaryResult;
  if (d.n_train_chunks != null) return { tone: 'ok', text: `${d.n_train_chunks} / ${d.n_val_chunks} / ${d.n_test_chunks} chunks` };
  if (d.n_chunks != null) return { tone: 'ok', text: `${d.n_chunks} chunks` };
  if (d.n_samples != null) {
    return { tone: 'ok', text: `${d.n_samples} × ${d.n_features}${d.n_holdout ? ` · ${d.n_holdout} holdout` : ''}` };
  }
  return { tone: 'ok', text: 'Done' };
}

function InputDetail({ id, data }: { id: string; data: InputNodeData }) {
  const updateNodeData = useStore((s) => s.updateNodeData);
  const notify = useStore((s) => s.notify);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);

  if (data.inputKind === '3d_field') {
    const dir = String(data.hyperparams?.data_dir ?? '');
    return <div className="pnode__chip" title={dir}><Icon name="folder" size={12} />{dir.split('/').filter(Boolean).pop() || 'no directory'}</div>;
  }

  const onDrop = async (e: DragEvent) => {
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    e.stopPropagation();
    setOver(false);
    setBusy(true);
    const file = e.dataTransfer.files[0];
    const res = await uploadFile(file);
    setBusy(false);
    if (!res.ok) return notify(`Upload failed: ${res.error}`, 'error');
    updateNodeData(id, {
      source: res.fileId,
      fileName: res.originalName ?? file.name,
      structure: res.structure,
      columns: res.structure ? structureColumns(res.structure) : res.columns ?? [],
      features: [],
      labels: [],
    } as Partial<InputNodeData>);
  };

  const isFileDrag = (e: DragEvent) => e.dataTransfer.types.includes('Files');

  return (
    <div
      className={`pnode__drop${over ? ' pnode__drop--over' : ''}${data.fileName ? ' pnode__drop--filled' : ''}`}
      onDragOver={(e) => {
        if (!isFileDrag(e)) return;
        e.preventDefault();
        e.stopPropagation();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
      title={data.fileName || 'Drop a CSV or HDF5 file here'}
    >
      <Icon name={data.fileName ? 'file' : 'upload'} size={12} />
      <span>{busy ? 'Uploading…' : data.fileName || 'Drop CSV / HDF5'}</span>
      {data.fileName && (
        <span className="pnode__drop-meta">{data.features.length}F · {data.labels.length}L</span>
      )}
    </div>
  );
}

function PipelineNode({ id, data, selected }: NodeProps<SurroNode>) {
  const result = useStore((s) => s.nodeResults[id]);
  const meta = categoryMeta[data.category];
  const status = nodeStatus(data, result);

  return (
    <div
      className={`pnode${selected ? ' pnode--selected' : ''}`}
      style={{ '--accent': meta.color } as React.CSSProperties}
    >
      <div className="pnode__head">
        <span className="pnode__icon"><Icon name={meta.icon} size={14} /></span>
        <div className="pnode__titles">
          <span className="pnode__title">{data.label}</span>
          <span className="pnode__subtitle">{nodeSubtitle(data)}</span>
        </div>
      </div>

      {data.category === 'input' && <InputDetail id={id} data={data} />}

      {status && (
        <div className={`pnode__status pnode__status--${status.tone}`}>
          <span className="pnode__dot" />
          {status.text}
        </div>
      )}

      {meta.hasInput && (
        <Handle
          type="target"
          position={Position.Left}
          // RBL has two inputs; its primary one is addressed as "default" by the backend.
          id={data.category === 'rbl' ? 'default' : undefined}
          className="phandle"
          data-label={data.category === 'rbl' ? 'z' : 'in'}
        />
      )}
      {data.category === 'rbl' && (
        <Handle type="target" position={Position.Top} id="representations" className="phandle" data-label="representations" />
      )}
      {meta.hasOutput && (
        <Handle type="source" position={Position.Right} className="phandle" data-label="out" />
      )}
    </div>
  );
}

export default memo(PipelineNode);
