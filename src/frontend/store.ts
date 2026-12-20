import { create } from 'zustand';
import {
  applyNodeChanges,
  applyEdgeChanges,
  addEdge,
  type Connection,
  type EdgeChange,
  type NodeChange,
} from '@xyflow/react';
import type {
  CodeExporterNodeData,
  HPTunerNodeData,
  Notice,
  NodeResult,
  SurroEdge,
  SurroNode,
  SurroNodeData,
  Tab,
  Theme,
} from './types';
import { defaultHyperparams, categoryMeta } from './catalog';
import * as api from './api';

// ─── IDs ────────────────────────────────────────────────────────────────────

let _counter = 0;
const uid = (prefix: string) => `${prefix}_${Date.now().toString(36)}_${(_counter++).toString(36)}`;

// ─── Undo / redo (per tab, kept outside Zustand to avoid re-renders) ───────

const HISTORY_LIMIT = 100;
/** Edits of the same node/fields within this window form one undo step. */
const COALESCE_MS = 800;

interface Snapshot {
  nodes: SurroNode[];
  edges: SurroEdge[];
}
interface History {
  undo: Snapshot[];
  redo: Snapshot[];
  lastKey: string | null;
  lastTime: number;
}

const _histories = new Map<string, History>();
const historyOf = (tabId: string): History => {
  let h = _histories.get(tabId);
  if (!h) {
    h = { undo: [], redo: [], lastKey: null, lastTime: 0 };
    _histories.set(tabId, h);
  }
  return h;
};

const snapshot = (s: Snapshot): Snapshot => ({
  nodes: s.nodes.map((n) => ({ ...n, data: { ...n.data } })),
  edges: s.edges.map((e) => ({ ...e })),
});

/** Record the current canvas before a change. `key` merges rapid edits. */
function pushHistory(state: StoreState, key: string | null = null): void {
  const h = historyOf(state.activeTabId);
  const now = Date.now();
  if (key !== null && key === h.lastKey && now - h.lastTime < COALESCE_MS) {
    h.lastTime = now;
    return;
  }
  h.undo.push(snapshot(state));
  if (h.undo.length > HISTORY_LIMIT) h.undo.shift();
  h.redo.length = 0;
  h.lastKey = key;
  h.lastTime = now;
}

let _isDragging = false;

// ─── Pipeline run bookkeeping ───────────────────────────────────────────────

let _pipelineAbort: AbortController | null = null;
let _pipelineJobId: string | null = null;

function abortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener('abort', () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    }, { once: true });
  });
}

// ─── Persistence of user preferences ────────────────────────────────────────

const PREFS_KEY = 'surromod.prefs';
interface Prefs {
  theme: Theme;
  globalSeed: number | null;
  showConnectionLabels: boolean;
  inspectorWidth: number;
}
const defaultPrefs: Prefs = { theme: 'dark', globalSeed: null, showConnectionLabels: false, inspectorWidth: 340 };

function loadPrefs(): Prefs {
  try {
    return { ...defaultPrefs, ...JSON.parse(localStorage.getItem(PREFS_KEY) ?? '{}') };
  } catch {
    return defaultPrefs;
  }
}
function savePrefs(state: Prefs): void {
  const { theme, globalSeed, showConnectionLabels, inspectorWidth } = state;
  localStorage.setItem(PREFS_KEY, JSON.stringify({ theme, globalSeed, showConnectionLabels, inspectorWidth }));
}

// ─── Serialisation ──────────────────────────────────────────────────────────

const serializeNodes = (nodes: SurroNode[]): api.SerializedNode[] =>
  nodes.map((n) => ({ id: n.id, type: n.type, position: n.position, data: n.data }));

const serializeEdges = (edges: SurroEdge[]): api.SerializedEdge[] =>
  edges.map((e) => ({
    id: e.id, source: e.source, target: e.target, sourceHandle: e.sourceHandle, targetHandle: e.targetHandle,
  }));

/**
 * Turn loaded node data into the current schema: fills in missing default
 * hyperparameters and drops node types that no longer exist.
 */
function normalizeNode(n: api.SerializedNode): SurroNode | null {
  const data = { ...(n.data as SurroNodeData) };
  if (!(data.category in categoryMeta)) return null;
  if (data.category === 'regressor' && !['MLP', 'KRR', 'FiniteGraphV4'].includes(data.model)) return null;
  if (data.category === 'feature_engineering' && !['PCA', 'Scaler', 'Autoencoder', 'DatasetSplit'].includes(data.method)) {
    return null;
  }
  const defaults = defaultHyperparams(data);
  if (defaults) {
    const loaded = (data as { hyperparams?: Record<string, unknown> }).hyperparams ?? {};
    (data as { hyperparams: Record<string, unknown> }).hyperparams = Object.fromEntries(
      Object.entries(defaults).map(([k, v]) => [k, typeof loaded[k] === typeof v ? loaded[k] : v]),
    );
  }
  if (data.category === 'hp_tuner' && data.tuningStatus === 'running') data.tuningStatus = 'idle';
  if (data.category === 'code_exporter' && data.exportStatus === 'exporting') data.exportStatus = 'idle';
  return {
    id: n.id,
    type: data.category,
    position: n.position ?? { x: 0, y: 0 },
    data,
  };
}

// ─── Store ──────────────────────────────────────────────────────────────────

interface StoreState {
  tabs: Tab[];
  activeTabId: string;
  nodes: SurroNode[];
  edges: SurroEdge[];
  selectedNodeId: string | null;

  theme: Theme;
  globalSeed: number | null;
  showConnectionLabels: boolean;
  inspectorWidth: number;
  settingsOpen: boolean;

  pipelineRunning: boolean;
  /** Last run failed after finishing some nodes — Run continues from the failure. */
  pipelineResumable: boolean;
  pipelineStopping: boolean;
  pipelineError: string | null;
  nodeResults: Record<string, NodeResult>;
  lastRunSeconds: number | null;

  outputPanelOpen: boolean;
  outputPanelHeight: number;
  logMessages: string[];

  notices: Notice[];
  clipboard: Snapshot | null;
  historyVersion: number;

  // Tabs
  addTab: () => void;
  removeTab: (id: string) => void;
  setActiveTab: (id: string) => void;
  renameTab: (id: string, name: string) => void;

  // Canvas
  onNodesChange: (changes: NodeChange<SurroNode>[]) => void;
  onEdgesChange: (changes: EdgeChange<SurroEdge>[]) => void;
  onConnect: (connection: Connection) => void;
  isValidConnection: (connection: Connection | SurroEdge) => boolean;
  addNode: (data: SurroNodeData, position: { x: number; y: number }) => void;
  setSelectedNode: (id: string | null) => void;
  updateNodeData: (id: string, partial: Partial<SurroNodeData>, opts?: { history?: boolean }) => void;
  deleteNode: (id: string) => void;
  copySelected: () => void;
  pasteClipboard: () => void;
  undo: () => void;
  redo: () => void;
  canUndo: () => boolean;
  canRedo: () => boolean;

  // Workflows
  saveWorkflow: (name: string) => Promise<void>;
  loadWorkflow: (file: File) => Promise<void>;

  // Settings
  setTheme: (theme: Theme) => void;
  setGlobalSeed: (seed: number | null) => void;
  toggleConnectionLabels: () => void;
  setInspectorWidth: (width: number) => void;
  setSettingsOpen: (open: boolean) => void;

  // Pipeline
  runPipeline: () => Promise<void>;
  stopEverything: () => Promise<void>;
  dismissPipelineError: () => void;
  exportCode: (nodeId: string) => Promise<void>;

  // Output panel
  toggleOutputPanel: () => void;
  setOutputPanelHeight: (height: number) => void;
  addLogMessage: (msg: string) => void;
  clearLogs: () => void;

  // Notices
  notify: (text: string, kind?: Notice['kind']) => void;
  dismissNotice: (id: number) => void;
}

const prefs = loadPrefs();
const initialTabId = uid('tab');
document.documentElement.dataset.theme = prefs.theme;

/** Persist the active canvas back into its tab entry. */
const syncTabs = (s: StoreState): Tab[] =>
  s.tabs.map((t) => (t.id === s.activeTabId ? { ...t, nodes: s.nodes, edges: s.edges } : t));

let _noticeId = 0;

const useStore = create<StoreState>((set, get) => {
  /** Apply a node-data patch wherever the node lives (active or background tab). */
  const patchNode = (id: string, partial: Partial<SurroNodeData>) => {
    const patch = (nodes: SurroNode[]) =>
      nodes.map((n) => (n.id === id ? { ...n, data: { ...n.data, ...partial } as SurroNodeData } : n));
    const s = get();
    if (s.nodes.some((n) => n.id === id)) {
      set({ nodes: patch(s.nodes) });
    } else {
      set({ tabs: s.tabs.map((t) => (t.nodes.some((n) => n.id === id) ? { ...t, nodes: patch(t.nodes) } : t)) });
    }
  };
  const bumpHistory = () => set({ historyVersion: get().historyVersion + 1 });

  return {
    tabs: [{ id: initialTabId, name: 'Pipeline 1', nodes: [], edges: [] }],
    activeTabId: initialTabId,
    nodes: [],
    edges: [],
    selectedNodeId: null,

    ...prefs,
    settingsOpen: false,

    pipelineRunning: false,
    pipelineResumable: false,
    pipelineStopping: false,
    pipelineError: null,
    nodeResults: {},
    lastRunSeconds: null,

    outputPanelOpen: false,
    outputPanelHeight: 220,
    logMessages: [],

    notices: [],
    clipboard: null,
    historyVersion: 0,

    // ─── Tabs ─────────────────────────────────────────────────────────────

    addTab: () => {
      const s = get();
      const tabs = syncTabs(s);
      const used = new Set(tabs.map((t) => t.name));
      let n = tabs.length + 1;
      while (used.has(`Pipeline ${n}`)) n++;
      const id = uid('tab');
      set({ tabs: [...tabs, { id, name: `Pipeline ${n}`, nodes: [], edges: [] }], activeTabId: id, nodes: [], edges: [], selectedNodeId: null });
    },

    removeTab: (id) => {
      const s = get();
      if (s.tabs.length <= 1) return;
      const idx = s.tabs.findIndex((t) => t.id === id);
      const tabs = syncTabs(s).filter((t) => t.id !== id);
      _histories.delete(id);
      if (s.activeTabId === id) {
        const next = tabs[Math.max(0, idx - 1)];
        set({ tabs, activeTabId: next.id, nodes: next.nodes, edges: next.edges, selectedNodeId: null });
      } else {
        set({ tabs });
      }
      bumpHistory();
    },

    setActiveTab: (id) => {
      const s = get();
      if (id === s.activeTabId) return;
      const tabs = syncTabs(s);
      const target = tabs.find((t) => t.id === id);
      if (!target) return;
      _isDragging = false;
      set({ tabs, activeTabId: id, nodes: target.nodes, edges: target.edges, selectedNodeId: null });
      bumpHistory();
    },

    renameTab: (id, name) => set({ tabs: get().tabs.map((t) => (t.id === id ? { ...t, name } : t)) }),

    // ─── Canvas ───────────────────────────────────────────────────────────

    onNodesChange: (changes) => {
      const s = get();
      const dragging = changes.some((c) => c.type === 'position' && c.dragging);
      if (dragging && !_isDragging) {
        _isDragging = true;
        pushHistory(s);
        bumpHistory();
      }
      if (changes.some((c) => c.type === 'position' && c.dragging === false)) _isDragging = false;
      const removed = changes.filter((c) => c.type === 'remove').map((c) => (c as { id: string }).id);
      if (removed.length) {
        pushHistory(s, 'remove'); // shares a step with the edge removals of the same delete
        bumpHistory();
      }
      const nodes = applyNodeChanges(changes, s.nodes);
      const update: Partial<StoreState> = { nodes };
      if (removed.length) {
        // Drop dangling edges and selection together with the node.
        const gone = new Set(removed);
        update.edges = s.edges.filter((e) => !gone.has(e.source) && !gone.has(e.target));
        if (s.selectedNodeId && gone.has(s.selectedNodeId)) update.selectedNodeId = null;
      }
      set(update);
    },

    onEdgesChange: (changes) => {
      const s = get();
      if (changes.some((c) => c.type === 'remove')) {
        pushHistory(s, 'remove');
        bumpHistory();
      }
      set({ edges: applyEdgeChanges(changes, s.edges) });
    },

    onConnect: (connection) => {
      const s = get();
      if (!s.isValidConnection(connection)) return;
      pushHistory(s);
      set({ edges: addEdge({ ...connection, id: uid('edge') }, s.edges) });
      bumpHistory();
    },

    isValidConnection: (c) => {
      const { edges } = get();
      if (!c.source || !c.target || c.source === c.target) return false;
      if (edges.some((e) => e.source === c.source && e.target === c.target && (e.targetHandle ?? null) === (c.targetHandle ?? null))) {
        return false;
      }
      // Reject edges that would close a cycle (target already reaches source).
      const children = new Map<string, string[]>();
      for (const e of edges) children.set(e.source, [...(children.get(e.source) ?? []), e.target]);
      const stack = [c.target];
      const seen = new Set<string>();
      while (stack.length) {
        const id = stack.pop()!;
        if (id === c.source) return false;
        if (seen.has(id)) continue;
        seen.add(id);
        stack.push(...(children.get(id) ?? []));
      }
      return true;
    },

    addNode: (data, position) => {
      const s = get();
      pushHistory(s);
      const id = uid('node');
      const node: SurroNode = { id, type: data.category, position, data: structuredClone(data) };
      set({ nodes: [...s.nodes.map((n) => ({ ...n, selected: false })), { ...node, selected: true }], selectedNodeId: id });
      bumpHistory();
    },

    setSelectedNode: (id) => set({ selectedNodeId: id }),

    updateNodeData: (id, partial, opts) => {
      const s = get();
      if (opts?.history !== false && s.nodes.some((n) => n.id === id)) {
        pushHistory(s, `${id}:${Object.keys(partial).sort().join(',')}`);
        bumpHistory();
      }
      patchNode(id, partial);
    },

    deleteNode: (id) => {
      const s = get();
      pushHistory(s);
      set({
        nodes: s.nodes.filter((n) => n.id !== id),
        edges: s.edges.filter((e) => e.source !== id && e.target !== id),
        selectedNodeId: s.selectedNodeId === id ? null : s.selectedNodeId,
      });
      bumpHistory();
    },

    copySelected: () => {
      const { nodes, edges } = get();
      const selected = nodes.filter((n) => n.selected);
      if (!selected.length) return;
      const ids = new Set(selected.map((n) => n.id));
      set({
        clipboard: snapshot({ nodes: selected, edges: edges.filter((e) => ids.has(e.source) && ids.has(e.target)) }),
      });
      get().notify(`Copied ${selected.length} node${selected.length > 1 ? 's' : ''}`);
    },

    pasteClipboard: () => {
      const s = get();
      const clip = s.clipboard;
      if (!clip?.nodes.length) return;
      pushHistory(s);
      const idMap = new Map(clip.nodes.map((n) => [n.id, uid('node')]));
      const offset = 40;
      const nodes = clip.nodes.map((n) => ({
        ...n,
        id: idMap.get(n.id)!,
        position: { x: n.position.x + offset, y: n.position.y + offset },
        selected: true,
        data: structuredClone(n.data),
      }));
      const edges = clip.edges.map((e) => ({
        ...e,
        id: uid('edge'),
        source: idMap.get(e.source)!,
        target: idMap.get(e.target)!,
      }));
      set({
        nodes: [...s.nodes.map((n) => ({ ...n, selected: false })), ...nodes],
        edges: [...s.edges, ...edges],
        clipboard: { nodes: nodes.map((n) => ({ ...n, selected: false })), edges: clip.edges },
      });
      bumpHistory();
    },

    undo: () => {
      const s = get();
      const h = historyOf(s.activeTabId);
      const prev = h.undo.pop();
      if (!prev) return;
      h.redo.push(snapshot(s));
      h.lastKey = null;
      const keep = prev.nodes.some((n) => n.id === s.selectedNodeId);
      set({ nodes: prev.nodes, edges: prev.edges, selectedNodeId: keep ? s.selectedNodeId : null });
      bumpHistory();
    },

    redo: () => {
      const s = get();
      const h = historyOf(s.activeTabId);
      const next = h.redo.pop();
      if (!next) return;
      h.undo.push(snapshot(s));
      h.lastKey = null;
      const keep = next.nodes.some((n) => n.id === s.selectedNodeId);
      set({ nodes: next.nodes, edges: next.edges, selectedNodeId: keep ? s.selectedNodeId : null });
      bumpHistory();
    },

    canUndo: () => historyOf(get().activeTabId).undo.length > 0,
    canRedo: () => historyOf(get().activeTabId).redo.length > 0,

    // ─── Workflows ────────────────────────────────────────────────────────

    saveWorkflow: async (name) => {
      const s = get();
      const res = await api.saveWorkflow(name, serializeNodes(s.nodes), serializeEdges(s.edges));
      if (!res.ok) return get().notify(`Save failed: ${res.error}`, 'error');
      const blob = await api.downloadWorkflow(res.fileId);
      if (!blob) return get().notify('Save failed: could not download the workflow file.', 'error');
      const url = URL.createObjectURL(blob);
      const a = Object.assign(document.createElement('a'), { href: url, download: res.fileId });
      a.click();
      URL.revokeObjectURL(url);
      set({ tabs: get().tabs.map((t) => (t.id === s.activeTabId ? { ...t, name } : t)) });
      get().notify(`Saved “${name}”`, 'success');
    },

    loadWorkflow: async (file) => {
      const res = await api.loadWorkflowFile(file);
      if (!res.ok) return get().notify(`Load failed: ${res.error}`, 'error');
      const nodes = res.nodes.map(normalizeNode).filter((n): n is SurroNode => n !== null);
      const ids = new Set(nodes.map((n) => n.id));
      const edges: SurroEdge[] = res.edges
        .filter((e) => ids.has(e.source) && ids.has(e.target))
        .map((e) => ({
          id: e.id ?? uid('edge'),
          source: e.source,
          target: e.target,
          sourceHandle: e.sourceHandle ?? null,
          targetHandle: e.targetHandle ?? null,
        }));
      const s = get();
      const id = uid('tab');
      const tab: Tab = { id, name: res.name ?? file.name.replace(/\.pkl$/, ''), nodes, edges };
      set({ tabs: [...syncTabs(s), tab], activeTabId: id, nodes, edges, selectedNodeId: null, pipelineError: null });
      bumpHistory();
      const dropped = res.nodes.length - nodes.length;
      get().notify(
        dropped
          ? `Loaded “${tab.name}” — ${dropped} node(s) of removed types were skipped.`
          : `Loaded “${tab.name}”`,
        dropped ? 'info' : 'success',
      );
    },

    // ─── Settings ─────────────────────────────────────────────────────────

    setTheme: (theme) => {
      document.documentElement.dataset.theme = theme;
      set({ theme });
      savePrefs(get());
    },
    setGlobalSeed: (globalSeed) => {
      set({ globalSeed });
      savePrefs(get());
    },
    toggleConnectionLabels: () => {
      set({ showConnectionLabels: !get().showConnectionLabels });
      savePrefs(get());
    },
    setInspectorWidth: (width) => {
      set({ inspectorWidth: Math.round(Math.max(280, Math.min(window.innerWidth * 0.6, width))) });
      savePrefs(get());
    },
    setSettingsOpen: (settingsOpen) => set({ settingsOpen }),

    // ─── Pipeline ─────────────────────────────────────────────────────────

    runPipeline: async () => {
      const s = get();
      if (s.pipelineRunning) return;
      if (!s.nodes.length) return get().notify('The canvas is empty — drag building blocks from the sidebar first.');
      const runnable = s.nodes.filter((n) => n.data.category !== 'hp_tuner' && n.data.category !== 'code_exporter');
      const runIds = new Set(runnable.map((n) => n.id));
      const resume = s.pipelineResumable;
      set({ pipelineRunning: true, pipelineStopping: false, pipelineError: null, pipelineResumable: false, ...(resume ? {} : { nodeResults: {} }), lastRunSeconds: null });
      _pipelineAbort = new AbortController();
      const signal = _pipelineAbort.signal;
      try {
        const start = await api.startPipeline(
          {
            nodes: serializeNodes(runnable),
            edges: serializeEdges(s.edges.filter((e) => runIds.has(e.source) && runIds.has(e.target))),
            seed: s.globalSeed,
            resume,
          },
          signal,
        );
        if (!start.ok) {
          set({ pipelineError: start.error });
          return;
        }
        _pipelineJobId = start.job_id;
        for (;;) {
          await abortableSleep(1500, signal);
          const poll = await api.pollPipeline(start.job_id, signal);
          if (!poll.ok) {
            set({ pipelineError: poll.error });
            break;
          }
          if (poll.status === 'done') {
            set({ nodeResults: poll.node_results ?? {}, lastRunSeconds: poll.elapsed_s });
            get().notify(`Pipeline finished in ${poll.elapsed_s.toFixed(1)} s`, 'success');
            break;
          }
          if (poll.status === 'error') {
            set({ pipelineError: poll.error, pipelineResumable: !!poll.resumable });
            break;
          }
          if (poll.status === 'cancelled') {
            get().notify('Pipeline run stopped.');
            break;
          }
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          set({ pipelineError: err instanceof Error ? err.message : String(err) });
        }
      } finally {
        _pipelineAbort = null;
        _pipelineJobId = null;
        set({ pipelineRunning: false, pipelineStopping: false });
      }
    },

    stopEverything: async () => {
      const s = get();
      if (_pipelineJobId) {
        // Ask the backend to stop before its next node; keep polling until it confirms.
        set({ pipelineStopping: true });
        const res = await api.cancelPipeline(_pipelineJobId);
        if (!res.ok) _pipelineAbort?.abort();
      } else {
        _pipelineAbort?.abort();
      }
      const tuners = [...syncTabs(s)].flatMap((t) =>
        t.nodes
          .filter((n) => n.data.category === 'hp_tuner' && (n.data as HPTunerNodeData).tuningStatus === 'running')
          .map((n) => ({ tuner_node_id: n.id, canvas_id: t.id })),
      );
      await Promise.all(tuners.map((t) => api.stopAgentHPTuning(t)));
    },

    dismissPipelineError: () => set({ pipelineError: null }),

    exportCode: async (nodeId) => {
      const s = get();
      const node = s.nodes.find((n) => n.id === nodeId);
      if (!node) return;
      patchNode(nodeId, { exportStatus: 'exporting', exportError: undefined } as Partial<CodeExporterNodeData>);
      const res = await api.exportCode({
        nodes: serializeNodes(s.nodes),
        edges: serializeEdges(s.edges),
        exporter_node_id: nodeId,
        output_filename: (node.data as CodeExporterNodeData).outputFilename || 'train.py',
      });
      patchNode(nodeId, (res.ok
        ? { exportStatus: 'done', exportPath: res.output_path, exportError: undefined }
        : { exportStatus: 'error', exportError: res.error }) as Partial<CodeExporterNodeData>);
      if (res.ok) get().notify(`Exported ${res.output_path}`, 'success');
    },

    // ─── Output panel ─────────────────────────────────────────────────────

    toggleOutputPanel: () => set({ outputPanelOpen: !get().outputPanelOpen }),
    setOutputPanelHeight: (height) =>
      set({ outputPanelHeight: Math.max(100, Math.min(window.innerHeight * 0.7, height)) }),
    addLogMessage: (msg) =>
      set((s) => {
        const logMessages = s.logMessages.length >= 2000 ? s.logMessages.slice(-1999) : s.logMessages.slice();
        logMessages.push(msg);
        return { logMessages };
      }),
    clearLogs: () => set({ logMessages: [] }),

    // ─── Notices ──────────────────────────────────────────────────────────

    notify: (text, kind = 'info') => {
      const id = ++_noticeId;
      set({ notices: [...get().notices.slice(-3), { id, kind, text }] });
      setTimeout(() => get().dismissNotice(id), kind === 'error' ? 8000 : 4000);
    },
    dismissNotice: (id) => set({ notices: get().notices.filter((n) => n.id !== id) }),
  };
});

export default useStore;
