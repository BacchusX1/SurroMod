/**
 * api.ts – every call to the FastAPI backend lives here.
 * All helpers resolve to `{ ok: false, error }` instead of throwing on
 * network / HTTP / parse failures, so callers only branch on `ok`.
 */

import type { HPTuningIterationResult, NodeResult } from './types';

export interface ApiError {
  ok: false;
  error: string;
}

type ApiResult<T> = ({ ok: true } & T) | ApiError;

async function request<T>(url: string, init?: RequestInit): Promise<ApiResult<T>> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    return { ok: false, error: 'Cannot reach the backend — is the server running?' };
  }
  try {
    const body = await res.json();
    if (body && body.ok === false) return { ok: false, error: body.error ?? `HTTP ${res.status}` };
    if (!res.ok) return { ok: false, error: `HTTP ${res.status}` };
    return { ok: true, ...body };
  } catch {
    return { ok: false, error: `Invalid response from backend (HTTP ${res.status}). See the Output panel.` };
  }
}

const postJson = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
  signal,
});

const postFile = (file: File): RequestInit => {
  const form = new FormData();
  form.append('file', file);
  return { method: 'POST', body: form };
};

// ─── Data files ─────────────────────────────────────────────────────────────

export interface DataStructure {
  format: 'csv' | 'h5';
  /** CSV: column names */
  columns?: string[];
  /** HDF5: group path → datasets */
  groups?: Record<string, { datasets: Record<string, { shape: number[]; dtype: string }> }>;
}

/** Flatten a file structure into the selectable column / dataset names. */
export function structureColumns(struct: DataStructure | undefined): string[] {
  if (!struct) return [];
  if (struct.format === 'csv') return struct.columns ?? [];
  const out: string[] = [];
  for (const [grp, info] of Object.entries(struct.groups ?? {})) {
    for (const ds of Object.keys(info.datasets ?? {})) out.push(grp === '/' ? `/${ds}` : `${grp}/${ds}`);
  }
  return out;
}

export const uploadFile = (file: File) =>
  request<{ fileId: string; originalName?: string; columns?: string[]; structure?: DataStructure }>(
    '/api/upload',
    postFile(file),
  );

export const fetchStructure = (source: string) =>
  request<{ structure: DataStructure }>('/api/data/structure', postJson({ path: source }));

// ─── Workflows ──────────────────────────────────────────────────────────────

export interface SerializedNode {
  id: string;
  type?: string;
  position?: { x: number; y: number };
  data: Record<string, unknown>;
}

export interface SerializedEdge {
  id?: string;
  source: string;
  target: string;
  sourceHandle?: string | null;
  targetHandle?: string | null;
}

export const saveWorkflow = (name: string, nodes: SerializedNode[], edges: SerializedEdge[]) =>
  request<{ fileId: string }>('/api/workflow/save', postJson({ name, nodes, edges }));

export async function downloadWorkflow(fileId: string): Promise<Blob | null> {
  try {
    const res = await fetch(`/api/workflow/download/${encodeURIComponent(fileId)}`);
    return res.ok ? await res.blob() : null;
  } catch {
    return null;
  }
}

export const loadWorkflowFile = (file: File) =>
  request<{ name?: string; nodes: SerializedNode[]; edges: SerializedEdge[] }>('/api/workflow/load', postFile(file));

// ─── Pipeline ───────────────────────────────────────────────────────────────

export const startPipeline = (
  payload: { nodes: SerializedNode[]; edges: SerializedEdge[]; seed: number | null; resume?: boolean },
  signal: AbortSignal,
) => request<{ job_id: string }>('/api/pipeline/run', postJson(payload, signal));

export type PollResult =
  | { status: 'running' }
  | { status: 'cancelled' }
  | { status: 'error'; error: string; resumable?: boolean }
  | { status: 'done'; node_results: Record<string, NodeResult>; elapsed_s: number };

export const pollPipeline = (jobId: string, signal: AbortSignal) =>
  request<PollResult>(`/api/pipeline/poll/${jobId}`, { signal });

export const cancelPipeline = (jobId: string) =>
  request<object>(`/api/pipeline/cancel/${jobId}`, { method: 'POST' });

export const exportCode = (payload: {
  nodes: SerializedNode[];
  edges: SerializedEdge[];
  exporter_node_id: string;
  output_filename: string;
}) => request<{ output_path: string }>('/api/pipeline/export', postJson(payload));

export const fieldModelSummaries = (keys: string[], slim = false) =>
  request<{ summaries: Record<string, import('./types').RunSummary | null> }>(
    `/api/field-models/summaries?keys=${encodeURIComponent(keys.join(','))}&slim=${slim}`,
  );

export const sliceFrames = (payload: {
  digester_hp: Record<string, unknown>; split_hp: Record<string, unknown>; case_index: number;
  plane: string; resolution: number; slice_idx: number; quantity: string; time_step: number;
  theme: string; layout: string; model_keys: string[];
}) =>
  request<{
    case: string; n_test_chunks: number; case_names: string[];
    frames: { model_key: string; png: string }[]; errors: Record<string, string>;
  }>('/api/postprocess/field-slice-frames', postJson(payload));

/** URL of a rendered report file (e.g. Field Slice Video gif). */
export const reportUrl = (file: string, version?: number) =>
  `/api/reports/${encodeURIComponent(file)}${version ? `?v=${version}` : ''}`;

export const renderSliceVideo = (payload: {
  digester_hp: Record<string, unknown>;
  split_hp: Record<string, unknown>;
  case_index: number;
  plane: string;
  slice_idx: number;
  quantity: string;
  theme: string;
  layout: string;
  force: boolean;
  model_key?: string;
}) =>
  request<{ video_file: string; case: string; video_version: number; checkpoint: string; n_test_chunks: number }>(
    '/api/postprocess/field-slice-video',
    postJson(payload),
  );

// ─── Agent-based HP tuning ──────────────────────────────────────────────────

export interface HPTuningDataInfo {
  n_features: number;
  n_labels: number;
  feature_names: string[];
  label_names: string[];
  input_kind: string;
  file_name: string;
  source: string;
  holdout_ratio?: number;
  has_train_test_split?: boolean;
}

export interface HPTuningRunRequest {
  nodes: SerializedNode[];
  edges: SerializedEdge[];
  tuner_node_id: string;
  predictor_node_id: string;
  canvas_id: string;
  canvas_name?: string;
  selected_params: {
    key: string;
    type: string;
    currentValue: string | number | boolean;
    min?: number;
    max?: number;
    step?: number;
    options?: string[];
    discreteValues?: (number | string)[];
  }[];
  n_iterations: number;
  exploration_rate: number;
  scoring_metric: string;
  metric_source: 'train' | 'holdout';
  seed: number | null;
  data_info?: HPTuningDataInfo;
}

export const runAgentHPTuning = (req: HPTuningRunRequest) =>
  request<{
    history: HPTuningIterationResult[];
    best_config: Record<string, string | number | boolean>;
    best_score: number;
    stopped?: boolean;
  }>('/api/hp-tuner/agent/run', postJson(req));

export const stopAgentHPTuning = (req: { tuner_node_id: string; canvas_id: string }) =>
  request<object>('/api/hp-tuner/agent/stop', postJson(req));
