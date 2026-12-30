import { useRef, useState } from 'react';
import useStore from '../../store';
import type { InputNodeData, SurroNodeData } from '../../types';
import { fetchStructure, structureColumns, uploadFile } from '../../api';
import { selectOptions } from '../../catalog';
import Icon from '../Icon';
import { Field, Section } from './Fields';

type Role = 'feature' | 'label' | 'none';

function ColumnPicker({ data, onChange }: { data: InputNodeData; onChange: (p: Partial<InputNodeData>) => void }) {
  const [filter, setFilter] = useState('');
  const f = filter.trim().toLowerCase();
  const cols = data.columns.filter((c) => !f || c.toLowerCase().includes(f));

  const setRole = (col: string, role: Role) => {
    const features = data.features.filter((c) => c !== col);
    const labels = data.labels.filter((c) => c !== col);
    if (role === 'feature') features.push(col);
    if (role === 'label') labels.push(col);
    onChange({ features, labels });
  };

  const roleOf = (col: string): Role =>
    data.features.includes(col) ? 'feature' : data.labels.includes(col) ? 'label' : 'none';

  return (
    <>
      <div className="col-toolbar">
        <input
          className="input"
          type="search"
          placeholder="Filter columns"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          aria-label="Filter columns"
        />
        <button
          className="btn btn--ghost btn--sm"
          type="button"
          onClick={() => onChange({ features: data.columns.filter((c) => !data.labels.includes(c)) })}
          title="Mark every column that is not a label as a feature"
        >
          All → F
        </button>
        <button className="btn btn--ghost btn--sm" type="button" onClick={() => onChange({ features: [], labels: [] })}>
          Clear
        </button>
      </div>
      <ul className="col-list">
        {cols.map((col) => {
          const role = roleOf(col);
          return (
            <li key={col} className={`col-row col-row--${role}`}>
              <span className="col-row__name" title={col}>{col}</span>
              <div className="col-row__roles" role="group" aria-label={`Role of ${col}`}>
                {(['feature', 'label'] as const).map((r) => (
                  <button
                    key={r}
                    type="button"
                    className={`role-btn role-btn--${r}${role === r ? ' role-btn--on' : ''}`}
                    aria-pressed={role === r}
                    onClick={() => setRole(col, role === r ? 'none' : r)}
                    title={r === 'feature' ? 'Use as input feature' : 'Use as prediction target'}
                  >
                    {r === 'feature' ? 'Feature' : 'Label'}
                  </button>
                ))}
              </div>
            </li>
          );
        })}
      </ul>
    </>
  );
}

export default function InputSection({ id, data }: { id: string; data: InputNodeData }) {
  const updateNodeData = useStore((s) => s.updateNodeData);
  const notify = useStore((s) => s.notify);
  const fileRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);

  const patch = (p: Partial<InputNodeData>) => updateNodeData(id, p as Partial<SurroNodeData>);

  if (data.inputKind === '3d_field') {
    const hp = data.hyperparams ?? {};
    const setHp = (k: string, v: string) => patch({ hyperparams: { ...hp, [k]: v } });
    return (
      <Section title="Dataset">
        <Field label="Format">
          {(fid) => (
            <select id={fid} className="input" value={String(hp.format_mode ?? 'Warped-IFW')} onChange={(e) => patch({ hyperparams: { ...hp, format_mode: e.target.value, data_dir: e.target.value.startsWith('AhmedML') ? 'data/ahmedml' : 'data/warped-ifw' } })}>
              {selectOptions.format_mode.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          )}
        </Field>
        <Field label="Data directory" hint="Warped-IFW: {geometry}_{sim}-{chunk}.npz chunks. AhmedML: run_<i>_surface.npz / run_<i>_volume.npz + scalars.csv (python scripts/ahmedml_fetch.py). Relative to the project root.">
          {(fid) => (
            <input id={fid} className="input input--mono" type="text" placeholder="data/warped-ifw"
              value={String(hp.data_dir ?? '')} onChange={(e) => setHp('data_dir', e.target.value)} />
          )}
        </Field>
      </Section>
    );
  }

  const upload = async (file: File) => {
    setBusy(true);
    const res = await uploadFile(file);
    setBusy(false);
    if (!res.ok) return notify(`Upload failed: ${res.error}`, 'error');
    patch({
      source: res.fileId,
      fileName: res.originalName ?? file.name,
      structure: res.structure,
      columns: res.structure ? structureColumns(res.structure) : res.columns ?? [],
      features: [],
      labels: [],
    });
  };

  const reload = async () => {
    setBusy(true);
    const res = await fetchStructure(data.source);
    setBusy(false);
    if (!res.ok) return notify(`Could not read the file: ${res.error}`, 'error');
    patch({ structure: res.structure, columns: structureColumns(res.structure) });
  };

  return (
    <>
      <Section title="Data file">
        <button
          type="button"
          className={`dropzone${over ? ' dropzone--over' : ''}${data.fileName ? ' dropzone--filled' : ''}`}
          onClick={() => fileRef.current?.click()}
          onDragOver={(e) => {
            if (!e.dataTransfer.types.includes('Files')) return;
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
          }}
        >
          <Icon name={data.fileName ? 'file' : 'upload'} size={20} />
          <span className="dropzone__main">{busy ? 'Working…' : data.fileName || 'Drop a CSV or HDF5 file'}</span>
          <span className="dropzone__hint">{data.fileName ? 'Click or drop to replace' : 'or click to browse'}</span>
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".csv,.tsv,.txt,.h5,.hdf5"
          hidden
          onChange={(e) => {
            if (e.target.files?.[0]) upload(e.target.files[0]);
            e.target.value = '';
          }}
        />
        {data.source && data.columns.length === 0 && !busy && (
          <button type="button" className="btn btn--ghost" onClick={reload}>
            <Icon name="refresh" size={14} /> Reload columns
          </button>
        )}
      </Section>

      {data.columns.length > 0 && (
        <Section
          title={data.structure?.format === 'h5' ? 'Datasets' : 'Columns'}
          aside={<span className="pill">{data.features.length} features · {data.labels.length} labels</span>}
        >
          {(data.features.length === 0 || data.labels.length === 0) && (
            <p className="callout callout--warn">Select at least one feature and one label.</p>
          )}
          <ColumnPicker data={data} onChange={patch} />
        </Section>
      )}
    </>
  );
}
