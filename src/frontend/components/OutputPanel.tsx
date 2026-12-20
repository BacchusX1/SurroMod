import { useCallback, useEffect, useRef } from 'react';
import useStore from '../store';
import Icon from './Icon';

/** Subscribe to the backend log stream (SSE) and reconnect on failure. */
function useLogStream() {
  const addLogMessage = useStore((s) => s.addLogMessage);
  useEffect(() => {
    let source: EventSource | null = null;
    let retry: ReturnType<typeof setTimeout> | null = null;
    const connect = () => {
      source = new EventSource('/api/logs/stream');
      source.onmessage = (e) => addLogMessage(e.data);
      source.onerror = () => {
        source?.close();
        source = null;
        retry = setTimeout(connect, 3000);
      };
    };
    connect();
    return () => {
      source?.close();
      if (retry) clearTimeout(retry);
    };
  }, [addLogMessage]);
}

const levelClass = (line: string) =>
  line.includes('ERROR') ? ' log__line--error'
    : line.includes('WARNING') ? ' log__line--warn'
      : line.includes('DEBUG') ? ' log__line--debug' : '';

export default function OutputPanel() {
  const open = useStore((s) => s.outputPanelOpen);
  const height = useStore((s) => s.outputPanelHeight);
  const messages = useStore((s) => s.logMessages);
  const running = useStore((s) => s.pipelineRunning);
  const { toggleOutputPanel, setOutputPanelHeight, clearLogs } = useStore.getState();
  useLogStream();

  const scrollRef = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    if (open && stick.current && scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [messages, open]);

  const onResizeStart = useCallback(
    (e: React.PointerEvent) => {
      e.preventDefault();
      const startY = e.clientY;
      const onMove = (ev: PointerEvent) => setOutputPanelHeight(height + (startY - ev.clientY));
      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        document.body.classList.remove('is-resizing-y');
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      document.body.classList.add('is-resizing-y');
    },
    [height, setOutputPanelHeight],
  );

  return (
    <section className={`log${open ? ' log--open' : ''}`} aria-label="Backend output">
      {open && <div className="log__resize" onPointerDown={onResizeStart} role="separator" aria-orientation="horizontal" aria-label="Resize output panel" />}
      <div className="log__bar">
        <button className="log__toggle" onClick={toggleOutputPanel} aria-expanded={open}>
          <Icon name={open ? 'chevronDown' : 'chevronUp'} size={14} />
          <Icon name="terminal" size={14} />
          Output
          {messages.length > 0 && <span className="pill">{messages.length}</span>}
          {running && <span className="log__live"><span className="pnode__dot" />live</span>}
        </button>
        {open && messages.length > 0 && (
          <button className="icon-btn icon-btn--sm" onClick={clearLogs} aria-label="Clear output" title="Clear output">
            <Icon name="trash" size={13} />
          </button>
        )}
      </div>
      {open && (
        <div
          className="log__body"
          style={{ height }}
          ref={scrollRef}
          onScroll={() => {
            const el = scrollRef.current!;
            stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
          }}
        >
          {messages.length === 0 ? (
            <p className="log__empty">No output yet. Run a pipeline to stream backend logs here.</p>
          ) : (
            messages.map((m, i) => <div key={i} className={`log__line${levelClass(m)}`}>{m}</div>)
          )}
        </div>
      )}
    </section>
  );
}
