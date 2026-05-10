import { Handle, Position, type NodeProps } from '@xyflow/react';
import type { FeatureEngineeringNodeData } from '../../types';
import { categoryColor } from '../../utils';

export default function FeatureEngineeringNode({ data, selected }: NodeProps) {
  const d = data as unknown as FeatureEngineeringNodeData;
  const accent = categoryColor.feature_engineering;

  const hp = d.hyperparams;

  // Build a compact preview string.
  const previewEntries = Object.entries(hp).slice(0, 2);
  const preview = previewEntries
    .map(([k, v]) => `${k.replace(/_/g, ' ')}: ${v}`)
    .join(' · ');

  return (
    <div
      className={`surro-node ${selected ? 'selected' : ''}`}
      style={{ borderColor: accent }}
    >
      <div className="surro-node__header" style={{ background: accent }}>
        <span className="surro-node__title">{d.label}</span>
      </div>
      <div className="surro-node__body">
        <span className="surro-node__tag">{d.method}</span>
        {d.method === 'DatasetSplit' && (
          <span className="surro-node__detail" style={{ fontWeight: 500 }}>
            {hp.data_kind === '3d_field' ? '3D Field' : 'Scalar'}
          </span>
        )}
        {d.method !== 'DatasetSplit' && preview && <span className="surro-node__detail">{preview}</span>}
      </div>

      <Handle type="target" position={Position.Left} className="surro-handle" title="in" />
      <Handle type="source" position={Position.Right} className="surro-handle" title="out" />
    </div>
  );
}
