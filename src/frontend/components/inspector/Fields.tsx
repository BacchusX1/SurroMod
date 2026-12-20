import { useEffect, useId, useState, type ReactNode } from 'react';
import type { HyperParams } from '../../types';
import { advancedKeys, hiddenKeys, hpHints, humanize, selectOptions } from '../../catalog';

type Value = string | number | boolean;

/** Parameters that are real-valued even when their default is a whole number. */
const FLOAT_KEY = /ratio|rate|weight|^lr$|alpha|gamma|dropout|decay|clipping|coef/;

// ─── Layout primitives ──────────────────────────────────────────────────────

export function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="insp-section">
      <header className="insp-section__head">
        <h4>{title}</h4>
        {aside}
      </header>
      {children}
    </section>
  );
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: (id: string) => ReactNode }) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id} className="field__label" title={hint}>
        {label}
        {hint && <span className="field__hint-dot" aria-hidden="true">?</span>}
      </label>
      {children(id)}
    </div>
  );
}

export function SegmentedControl<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: { value: T; label: string; disabled?: boolean }[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div className="segmented" role="tablist" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          role="tab"
          aria-selected={value === o.value}
          className={`segmented__btn${value === o.value ? ' segmented__btn--active' : ''}`}
          onClick={() => onChange(o.value)}
          disabled={o.disabled}
          type="button"
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

// ─── Inputs ─────────────────────────────────────────────────────────────────

/** Numeric input that keeps the raw text while typing and commits valid numbers. */
export function NumberInput({
  id,
  value,
  onChange,
  min,
  max,
  integer,
}: {
  id?: string;
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  integer?: boolean;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => {
    if (Number(text) !== value) setText(String(value));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  const commit = (raw: string) => {
    const n = Number(raw);
    if (raw.trim() === '' || !Number.isFinite(n)) return;
    let v = integer ? Math.round(n) : n;
    if (min != null) v = Math.max(min, v);
    if (max != null) v = Math.min(max, v);
    if (v !== value) onChange(v);
  };

  return (
    <input
      id={id}
      className="input input--mono"
      type="number"
      inputMode="decimal"
      step={integer ? 1 : 'any'}
      min={min}
      max={max}
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        commit(e.target.value);
      }}
      onBlur={() => setText(String(value))}
    />
  );
}

export function HyperParamField({ name, value, onChange }: { name: string; value: Value; onChange: (v: Value) => void }) {
  const hint = hpHints[name];
  if (typeof value === 'boolean') {
    const id = `hp-${name}`;
    return (
      <div className="field field--inline">
        <label htmlFor={id} className="field__label" title={hint}>
          {humanize(name)}
          {hint && <span className="field__hint-dot" aria-hidden="true">?</span>}
        </label>
        <input id={id} className="switch" type="checkbox" role="switch" checked={value} onChange={(e) => onChange(e.target.checked)} />
      </div>
    );
  }
  return (
    <Field label={humanize(name)} hint={hint}>
      {(id) => {
        const known = selectOptions[name];
        if (known && typeof value === 'string') {
          // Keep values that are valid for the backend but not listed (e.g. from an older workflow).
          const options = known.some((o) => o.value === value) ? known : [...known, { value, label: value }];
          return (
            <select id={id} className="input" value={value} onChange={(e) => onChange(e.target.value)}>
              {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          );
        }
        if (typeof value === 'number') {
          return <NumberInput id={id} value={value} onChange={onChange} integer={Number.isInteger(value) && !FLOAT_KEY.test(name)} />;
        }
        return <input id={id} className="input" type="text" value={value} onChange={(e) => onChange(e.target.value)} />;
      }}
    </Field>
  );
}

/** Generic hyperparameter editor with a Basic / Advanced split. */
export function HyperParamsEditor({
  hyperparams,
  onChange,
}: {
  hyperparams: HyperParams;
  onChange: (key: string, value: Value) => void;
}) {
  const [tab, setTab] = useState<'basic' | 'advanced'>('basic');
  const keys = Object.keys(hyperparams).filter((k) => !hiddenKeys.has(k));
  const basic = keys.filter((k) => !advancedKeys.has(k));
  const advanced = keys.filter((k) => advancedKeys.has(k));
  const shown = advanced.length && tab === 'advanced' ? advanced : basic;

  return (
    <>
      {advanced.length > 0 && (
        <SegmentedControl
          label="Parameter group"
          value={tab}
          onChange={setTab}
          options={[
            { value: 'basic', label: `Basic · ${basic.length}` },
            { value: 'advanced', label: `Advanced · ${advanced.length}` },
          ]}
        />
      )}
      <div className="field-grid">
        {shown.map((k) => (
          <HyperParamField key={k} name={k} value={hyperparams[k]} onChange={(v) => onChange(k, v)} />
        ))}
      </div>
    </>
  );
}
