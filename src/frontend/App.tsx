import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import Canvas from './components/Canvas';
import Inspector from './components/Inspector';
import OutputPanel from './components/OutputPanel';
import Icon, { type IconName } from './components/Icon';
import useStore from './store';
import type { HPTunerNodeData } from './types';

// ─── Brand ──────────────────────────────────────────────────────────────────

function Brand() {
  return (
    <div className="brand">
      <img src="/favicon.svg" width={24} height={24} alt="" />
      <span className="brand__name">SurroMod</span>
    </div>
  );
}

// ─── Small building blocks ──────────────────────────────────────────────────

function ToolButton({
  icon, label, onClick, disabled, active, variant, showLabel = true, shortcut,
}: {
  icon: IconName;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  active?: boolean;
  variant?: 'run' | 'stop';
  showLabel?: boolean;
  shortcut?: string;
}) {
  return (
    <button
      type="button"
      className={`tool-btn${variant ? ` tool-btn--${variant}` : ''}${active ? ' tool-btn--active' : ''}${showLabel ? '' : ' tool-btn--icon'}`}
      onClick={onClick}
      disabled={disabled}
      aria-pressed={active}
      aria-label={label}
      title={shortcut ? `${label} (${shortcut})` : label}
    >
      <Icon name={icon} size={15} className={icon === 'loader' ? 'spin' : undefined} />
      {showLabel && <span>{label}</span>}
    </button>
  );
}

function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={title}>
        <header className="modal__head">
          <h2>{title}</h2>
          <button className="icon-btn" onClick={onClose} aria-label="Close"><Icon name="x" size={16} /></button>
        </header>
        {children}
      </div>
    </div>
  );
}

// ─── Tabs ───────────────────────────────────────────────────────────────────

function TabBar() {
  const tabs = useStore((s) => s.tabs);
  const activeTabId = useStore((s) => s.activeTabId);
  const { addTab, removeTab, setActiveTab, renameTab } = useStore.getState();
  const [editing, setEditing] = useState<{ id: string; value: string } | null>(null);

  const commit = () => {
    if (editing?.value.trim()) renameTab(editing.id, editing.value.trim());
    setEditing(null);
  };

  return (
    <nav className="tabs" aria-label="Pipelines">
      <div className="tabs__list" role="tablist">
        {tabs.map((tab) => {
          const active = tab.id === activeTabId;
          return (
            <div key={tab.id} className={`tabs__tab${active ? ' tabs__tab--active' : ''}`}>
              {editing?.id === tab.id ? (
                <input
                  className="tabs__input"
                  autoFocus
                  value={editing.value}
                  onChange={(e) => setEditing({ id: tab.id, value: e.target.value })}
                  onBlur={commit}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') commit();
                    if (e.key === 'Escape') setEditing(null);
                  }}
                  aria-label="Pipeline name"
                />
              ) : (
                <button
                  role="tab"
                  aria-selected={active}
                  className="tabs__label"
                  onClick={() => setActiveTab(tab.id)}
                  onDoubleClick={() => setEditing({ id: tab.id, value: tab.name })}
                  title="Double-click to rename"
                >
                  {tab.name}
                </button>
              )}
              {tabs.length > 1 && (
                <button className="tabs__close" onClick={() => removeTab(tab.id)} aria-label={`Close ${tab.name}`}>
                  <Icon name="x" size={12} />
                </button>
              )}
            </div>
          );
        })}
      </div>
      <button className="icon-btn" onClick={addTab} aria-label="New pipeline" title="New pipeline">
        <Icon name="plus" size={15} />
      </button>
    </nav>
  );
}

// ─── Dialogs ────────────────────────────────────────────────────────────────

function SaveDialog({ onClose }: { onClose: () => void }) {
  const saveWorkflow = useStore((s) => s.saveWorkflow);
  const initial = useStore((s) => s.tabs.find((t) => t.id === s.activeTabId)?.name ?? 'workflow');
  const [name, setName] = useState(initial);
  const [busy, setBusy] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    await saveWorkflow(name.trim());
    setBusy(false);
    onClose();
  };

  return (
    <Modal title="Save workflow" onClose={onClose}>
      <form className="modal__body" onSubmit={submit}>
        <label className="field">
          <span className="field__label">Name</span>
          <input className="input" autoFocus value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <p className="muted">Downloads the pipeline as a <code>.pkl</code> file you can open later.</p>
        <div className="modal__actions">
          <button type="button" className="btn btn--ghost" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn btn--primary" disabled={busy || !name.trim()}>
            <Icon name="save" size={14} /> {busy ? 'Saving…' : 'Save'}
          </button>
        </div>
      </form>
    </Modal>
  );
}

function SettingsDialog() {
  const theme = useStore((s) => s.theme);
  const seed = useStore((s) => s.globalSeed);
  const { setTheme, setGlobalSeed, setSettingsOpen } = useStore.getState();

  return (
    <Modal title="Settings" onClose={() => setSettingsOpen(false)}>
      <div className="modal__body">
        <div className="field">
          <span className="field__label">Theme</span>
          <div className="segmented" role="radiogroup" aria-label="Theme">
            {(['dark', 'light'] as const).map((t) => (
              <button key={t} role="radio" aria-checked={theme === t}
                className={`segmented__btn${theme === t ? ' segmented__btn--active' : ''}`} onClick={() => setTheme(t)}>
                {t === 'dark' ? 'Dark' : 'Light'}
              </button>
            ))}
          </div>
        </div>
        <label className="field">
          <span className="field__label">Global random seed</span>
          <div className="input-row">
            <input
              className="input input--mono"
              type="number"
              placeholder="Random every run"
              value={seed ?? ''}
              onChange={(e) => setGlobalSeed(e.target.value === '' ? null : Math.trunc(Number(e.target.value)))}
            />
            {seed != null && (
              <button type="button" className="btn btn--ghost" onClick={() => setGlobalSeed(null)}>Clear</button>
            )}
          </div>
          <span className="muted">Seeds NumPy, PyTorch and splits for reproducible runs. Empty = non-deterministic.</span>
        </label>
        <div className="shortcuts">
          <span className="field__label">Shortcuts</span>
          <dl className="kv">
            <div><dt>Undo / redo</dt><dd><kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Ctrl</kbd>+<kbd>Y</kbd></dd></div>
            <div><dt>Copy / paste nodes</dt><dd><kbd>Ctrl</kbd>+<kbd>C</kbd> / <kbd>Ctrl</kbd>+<kbd>V</kbd></dd></div>
            <div><dt>Delete selection</dt><dd><kbd>Del</kbd></dd></div>
            <div><dt>Multi-select</dt><dd><kbd>Shift</kbd>+click or drag</dd></div>
            <div><dt>Pan</dt><dd>Right / middle mouse drag</dd></div>
          </dl>
        </div>
      </div>
    </Modal>
  );
}

// ─── Notifications ──────────────────────────────────────────────────────────

function Toasts() {
  const notices = useStore((s) => s.notices);
  const dismiss = useStore((s) => s.dismissNotice);
  return (
    <div className="toasts" role="status" aria-live="polite">
      {notices.map((n) => (
        <div key={n.id} className={`toast toast--${n.kind}`}>
          <Icon name={n.kind === 'error' ? 'alert' : n.kind === 'success' ? 'check' : 'sparkles'} size={15} />
          <span>{n.text}</span>
          <button className="icon-btn icon-btn--sm" onClick={() => dismiss(n.id)} aria-label="Dismiss"><Icon name="x" size={12} /></button>
        </div>
      ))}
    </div>
  );
}

function ErrorBanner() {
  const error = useStore((s) => s.pipelineError);
  const dismiss = useStore((s) => s.dismissPipelineError);
  const openOutput = () => !useStore.getState().outputPanelOpen && useStore.getState().toggleOutputPanel();
  if (!error) return null;
  return (
    <div className="error-banner" role="alert">
      <Icon name="alert" size={16} />
      <div className="error-banner__text">
        <strong>Pipeline failed</strong>
        <span>{error}</span>
      </div>
      <button className="btn btn--ghost btn--sm" onClick={openOutput}>Show log</button>
      <button className="icon-btn" onClick={dismiss} aria-label="Dismiss error"><Icon name="x" size={14} /></button>
    </div>
  );
}

// ─── Header ─────────────────────────────────────────────────────────────────

function Toolbar({ onSave }: { onSave: () => void }) {
  const running = useStore((s) => s.pipelineRunning);
  const resumable = useStore((s) => s.pipelineResumable);
  const stopping = useStore((s) => s.pipelineStopping);
  const labels = useStore((s) => s.showConnectionLabels);
  const outputOpen = useStore((s) => s.outputPanelOpen);
  const empty = useStore((s) => s.nodes.length === 0);
  useStore((s) => s.historyVersion); // re-render when undo/redo availability changes
  const tuning = useStore((s) =>
    s.tabs.some((t) => (t.id === s.activeTabId ? s.nodes : t.nodes)
      .some((n) => n.data.category === 'hp_tuner' && (n.data as HPTunerNodeData).tuningStatus === 'running')),
  );
  const store = useStore.getState();
  const fileRef = useRef<HTMLInputElement>(null);

  return (
    <div className="toolbar">
      <div className="toolbar__group">
        <ToolButton icon="undo" label="Undo" shortcut="Ctrl+Z" showLabel={false} onClick={store.undo} disabled={!store.canUndo()} />
        <ToolButton icon="redo" label="Redo" shortcut="Ctrl+Y" showLabel={false} onClick={store.redo} disabled={!store.canRedo()} />
      </div>
      <div className="toolbar__group">
        <ToolButton icon="folder" label="Open" onClick={() => fileRef.current?.click()} />
        <ToolButton icon="save" label="Save" onClick={onSave} disabled={empty} />
        <input
          ref={fileRef}
          type="file"
          accept=".pkl"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) store.loadWorkflow(f);
            e.target.value = '';
          }}
        />
      </div>
      <div className="toolbar__group">
        <ToolButton icon="tag" label="Port labels" showLabel={false} active={labels} onClick={store.toggleConnectionLabels} />
        <ToolButton icon="terminal" label="Output" showLabel={false} active={outputOpen} onClick={store.toggleOutputPanel} />
        <ToolButton icon="settings" label="Settings" showLabel={false} onClick={() => store.setSettingsOpen(true)} />
      </div>
      <div className="toolbar__group">
        {running || tuning ? (
          <ToolButton
            icon={stopping ? 'loader' : 'stop'}
            label={stopping ? 'Stopping…' : 'Stop'}
            variant="stop"
            onClick={store.stopEverything}
            disabled={stopping}
          />
        ) : null}
        <ToolButton
          icon={running ? 'loader' : resumable ? 'refresh' : 'play'}
          label={running ? 'Running…' : resumable ? 'Run again' : 'Run'}
          variant="run"
          onClick={store.runPipeline}
          disabled={running || empty}
        />
      </div>
    </div>
  );
}

// ─── App ────────────────────────────────────────────────────────────────────

export default function App() {
  const settingsOpen = useStore((s) => s.settingsOpen);
  const showLabels = useStore((s) => s.showConnectionLabels);
  const [saveOpen, setSaveOpen] = useState(false);

  return (
    <div className={`app${showLabels ? ' app--edge-labels' : ''}`}>
      <header className="app__header">
        <Brand />
        <TabBar />
        <Toolbar onSave={() => setSaveOpen(true)} />
      </header>
      <ErrorBanner />
      <div className="app__body">
        <main className="app__main">
          <Canvas />
          <OutputPanel />
        </main>
        <Inspector />
      </div>
      {settingsOpen && <SettingsDialog />}
      {saveOpen && <SaveDialog onClose={() => setSaveOpen(false)} />}
      <Toasts />
    </div>
  );
}
