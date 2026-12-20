import { useCallback, useEffect, useMemo, useState, type DragEvent } from 'react';
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  SelectionMode,
  useReactFlow,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';

import useStore from '../store';
import type { NodeCategory, PaletteGroup, PaletteItem, SurroNode, SurroNodeData } from '../types';
import { categoryMeta, paletteGroups, paletteItems } from '../catalog';
import PipelineNode from './PipelineNode';
import Icon from './Icon';

const DRAG_MIME = 'application/surro-node';

const nodeTypes = Object.fromEntries(
  (Object.keys(categoryMeta) as NodeCategory[]).map((c) => [c, PipelineNode]),
);

// ─── Sidebar ────────────────────────────────────────────────────────────────

function Sidebar({ onAdd }: { onAdd: (item: PaletteItem) => void }) {
  const [query, setQuery] = useState('');
  const [collapsed, setCollapsed] = useState<Partial<Record<PaletteGroup, boolean>>>({});

  const q = query.trim().toLowerCase();
  const visible = (item: PaletteItem) =>
    !q || item.label.toLowerCase().includes(q) || item.description.toLowerCase().includes(q);

  const onDragStart = (e: DragEvent, data: SurroNodeData) => {
    e.dataTransfer.setData(DRAG_MIME, JSON.stringify(data));
    e.dataTransfer.effectAllowed = 'move';
  };

  return (
    <aside className="sidebar" aria-label="Building blocks">
      <div className="sidebar__search">
        <Icon name="search" size={14} />
        <input
          type="search"
          placeholder="Search blocks"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search building blocks"
        />
      </div>
      <div className="sidebar__scroll">
        {paletteGroups.map(({ key, title }) => {
          const items = paletteItems.filter((p) => p.group === key && visible(p));
          if (!items.length) return null;
          const open = q ? true : !collapsed[key];
          return (
            <section key={key} className="sidebar__group">
              <button
                className="sidebar__group-header"
                onClick={() => setCollapsed((c) => ({ ...c, [key]: !c[key] }))}
                aria-expanded={open}
              >
                <Icon name={open ? 'chevronDown' : 'chevronRight'} size={14} />
                {title}
                <span className="sidebar__count">{items.length}</span>
              </button>
              {open && (
                <ul className="sidebar__items">
                  {items.map((item) => {
                    const meta = categoryMeta[item.defaultData.category];
                    return (
                      <li key={item.label}>
                        <div
                          className="sidebar__item"
                          role="button"
                          tabIndex={0}
                          draggable
                          onDragStart={(e) => onDragStart(e, item.defaultData)}
                          onClick={() => onAdd(item)}
                          onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onAdd(item))}
                          title={`${item.description}\nDrag onto the canvas or click to add.`}
                          style={{ '--accent': meta.color } as React.CSSProperties}
                        >
                          <span className="sidebar__item-icon"><Icon name={meta.icon} size={14} /></span>
                          <span className="sidebar__item-text">
                            <span className="sidebar__item-label">{item.label}</span>
                            <span className="sidebar__item-desc">{item.description}</span>
                          </span>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>
          );
        })}
        {paletteItems.every((p) => !visible(p)) && <p className="sidebar__empty">No blocks match “{query}”.</p>}
      </div>
    </aside>
  );
}

// ─── Flow canvas ────────────────────────────────────────────────────────────

function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  return !!el && (el.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName));
}

function FlowCanvas() {
  const { screenToFlowPosition } = useReactFlow();
  const nodes = useStore((s) => s.nodes);
  const edges = useStore((s) => s.edges);
  const running = useStore((s) => s.pipelineRunning);
  const theme = useStore((s) => s.theme);
  const activeTabId = useStore((s) => s.activeTabId);
  const {
    onNodesChange, onEdgesChange, onConnect, isValidConnection, addNode, setSelectedNode,
    copySelected, pasteClipboard, undo, redo,
  } = useStore.getState();

  // Keyboard shortcuts (ignored while typing in a form field).
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (isTyping(e.target) || !(e.ctrlKey || e.metaKey)) return;
      const key = e.key.toLowerCase();
      if (key === 'c') copySelected();
      else if (key === 'v') pasteClipboard();
      else if (key === 'z' && !e.shiftKey) undo();
      else if ((key === 'z' && e.shiftKey) || key === 'y') redo();
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [copySelected, pasteClipboard, undo, redo]);

  const onDrop = useCallback(
    (e: DragEvent) => {
      const raw = e.dataTransfer.getData(DRAG_MIME);
      if (!raw) return;
      e.preventDefault();
      addNode(JSON.parse(raw), screenToFlowPosition({ x: e.clientX, y: e.clientY }));
    },
    [addNode, screenToFlowPosition],
  );

  const shownEdges = useMemo(() => (running ? edges.map((e) => ({ ...e, animated: true })) : edges), [edges, running]);

  return (
    <div className="canvas" onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
      <ReactFlow<SurroNode>
        key={activeTabId}
        nodes={nodes}
        edges={shownEdges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        isValidConnection={isValidConnection}
        onNodeClick={(_, node) => setSelectedNode(node.id)}
        onPaneClick={() => setSelectedNode(null)}
        colorMode={theme}
        fitView
        fitViewOptions={{ padding: 0.25, maxZoom: 1.2 }}
        deleteKeyCode={['Backspace', 'Delete']}
        selectionOnDrag
        panOnDrag={[1, 2]}
        selectionMode={SelectionMode.Partial}
        multiSelectionKeyCode="Shift"
        defaultEdgeOptions={{ type: 'smoothstep' }}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.2} />
        <Controls showInteractive={false} />
        <MiniMap
          pannable
          zoomable
          nodeColor={(n) => categoryMeta[(n.data as SurroNodeData).category]?.color ?? '#94a3b8'}
          nodeStrokeWidth={0}
        />
      </ReactFlow>
      {nodes.length === 0 && (
        <div className="canvas__empty">
          <Icon name="layers" size={28} strokeWidth={1.5} />
          <p className="canvas__empty-title">Start a pipeline</p>
          <p>Drag building blocks from the left, or open a saved workflow.</p>
          <p className="canvas__empty-keys">
            Right-drag to pan · drag to select · <kbd>Ctrl</kbd>+<kbd>Z</kbd> undo · <kbd>Del</kbd> remove
          </p>
        </div>
      )}
    </div>
  );
}

function CanvasWithSidebar() {
  const { screenToFlowPosition } = useReactFlow();
  const addNode = useStore((s) => s.addNode);

  // Click / Enter on a palette item adds it near the canvas centre.
  const onAdd = useCallback(
    (item: PaletteItem) => {
      const el = document.querySelector('.canvas')?.getBoundingClientRect();
      const jitter = () => (Math.random() - 0.5) * 80;
      const pos = el
        ? screenToFlowPosition({ x: el.left + el.width / 2 + jitter(), y: el.top + el.height / 2 + jitter() })
        : { x: 0, y: 0 };
      addNode(item.defaultData, pos);
    },
    [addNode, screenToFlowPosition],
  );

  return (
    <div className="workspace">
      <Sidebar onAdd={onAdd} />
      <FlowCanvas />
    </div>
  );
}

export default function Canvas() {
  return (
    <ReactFlowProvider>
      <CanvasWithSidebar />
    </ReactFlowProvider>
  );
}
