import { useEffect } from 'react';
import { createPortal } from 'react-dom';
import Icon from '../Icon';
import type { UpstreamModel } from './useRunSummaries';

/** Full-screen overlay used by the explorer nodes (the inspector is too narrow for charts). */
export function ExplorerShell({ title, onClose, side, children, onReload, loading }: {
  title: string; onClose: () => void; side: React.ReactNode; children: React.ReactNode; onReload?: () => void; loading?: boolean;
}) {
  useEffect(() => {
    const h = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', h);
    return () => window.removeEventListener('keydown', h);
  }, [onClose]);
  return createPortal(
    <div className="explorer" role="dialog" aria-label={title}>
      <header className="explorer__head">
        <h2>{title}</h2>
        {onReload && (
          <button type="button" className="btn btn--ghost btn--sm" onClick={onReload} disabled={loading}>
            {loading ? 'Loading…' : 'Reload last training'}
          </button>
        )}
        <button type="button" className="btn btn--ghost btn--sm" onClick={onClose} aria-label="Close explorer"><Icon name="x" size={16} /></button>
      </header>
      <div className="explorer__body">
        <aside className="explorer__side">{side}</aside>
        <div className="explorer__main">{children}</div>
      </div>
    </div>,
    document.body,
  );
}

export function ModelChips({ models, off, toggle }: { models: UpstreamModel[]; off: Set<string>; toggle: (key: string) => void }) {
  return (
    <div className="explorer__chips">
      {models.map((m) => (
        <div key={m.key} className={`chip ${off.has(m.key) ? 'chip--off' : ''}`} onClick={() => toggle(m.key)} role="checkbox" aria-checked={!off.has(m.key)} tabIndex={0}
          onKeyDown={(e) => (e.key === ' ' || e.key === 'Enter') && toggle(m.key)}>
          <i style={{ background: m.color }} />{m.label}
        </div>
      ))}
    </div>
  );
}
