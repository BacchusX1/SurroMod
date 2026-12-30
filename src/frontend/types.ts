import type { Node, Edge } from '@xyflow/react';
import type { DataStructure } from './api';

// ─── Node categories ────────────────────────────────────────────────────────

/** Each InputKind maps 1-to-1 to a backend data digester. */
export type InputKind = 'scalar' | '3d_field';

export type NodeCategory =
  | 'input'
  | 'feature_engineering'
  | 'rbl'
  | 'rbl_aggregator'
  | 'regressor'
  | 'hp_tuner'
  | 'validator'
  | 'postprocessing'
  | 'code_exporter';

export type FieldModel =
  | 'FiniteGraphV4' | 'DNN' | 'PINN' | 'PointNet' | 'CNN3D' | 'FNO3D'
  | 'GraphSAGE' | 'DGCNN' | 'GAT' | 'Transolver'
  | 'GINO' | 'UFNO3D' | 'AFNO3D' | 'DeepONet' | 'PTv3' | 'GNOT' | 'Galerkin' | 'UPT' | 'MeshGraphNet' | 'BSMSGNN';
export type RegressorModel = 'MLP' | 'KRR' | FieldModel;
export type FeatureEngineeringMethod = 'PCA' | 'Scaler' | 'Autoencoder' | 'DatasetSplit';
export type HPTunerMethod = 'AgentBased';
export type ValidatorKind = 'regressor_validator' | 'flow_forecast_v4_validator';
export type PostprocessingKind =
  | 'field_slice_video' | 'benchmark_report' | 'training_explorer' | 'error_explorer' | 'slice_explorer';
export type RegressorRole = 'transform' | 'final';

export type HyperParams = Record<string, string | number | boolean>;

// ─── Per-node data payloads ─────────────────────────────────────────────────

interface BaseNodeData extends Record<string, unknown> {
  label: string;
  category: NodeCategory;
}

export interface InputNodeData extends BaseNodeData {
  category: 'input';
  inputKind: InputKind;
  /** Upload file ID (stored under uploads/ on the server). */
  source: string;
  /** Original file name shown to the user. */
  fileName: string;
  columns: string[];
  features: string[];
  labels: string[];
  structure?: DataStructure;
  /** 3D field only: `format_mode`, `data_dir`. */
  hyperparams?: HyperParams;
}

export interface RegressorNodeData extends BaseNodeData {
  category: 'regressor';
  model: RegressorModel;
  hyperparams: HyperParams;
  /** Transform = pass-through embedding, final = predicts the labels. */
  role: RegressorRole;
}

export interface FeatureEngineeringNodeData extends BaseNodeData {
  category: 'feature_engineering';
  method: FeatureEngineeringMethod;
  hyperparams: HyperParams;
}

export interface ValidatorNodeData extends BaseNodeData {
  category: 'validator';
  validatorKind: ValidatorKind;
  /** Max true-vs-predicted plots per row (regressor validator). */
  plotsPerRow: number;
}

export interface RBLNodeData extends BaseNodeData {
  category: 'rbl';
  lambda_kernel: number;
  lambda_residual: number;
}

export interface RBLAggregatorNodeData extends BaseNodeData {
  category: 'rbl_aggregator';
}

export interface PostprocessingNodeData extends BaseNodeData {
  category: 'postprocessing';
  postprocessingKind: PostprocessingKind;
  hyperparams: HyperParams;
}

export interface CodeExporterNodeData extends BaseNodeData {
  category: 'code_exporter';
  exportStatus?: 'idle' | 'exporting' | 'done' | 'error';
  exportPath?: string;
  exportError?: string;
  outputFilename?: string;
}

/** A hyperparameter eligible for agent-based tuning. */
export interface HPTuneParam {
  key: string;
  type: 'number' | 'string' | 'boolean';
  currentValue: string | number | boolean;
  selected: boolean;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  /** Subset of `options` enabled for tuning (string params). */
  selectedOptions?: string[];
  /** Use explicit values instead of a min/max/step range. */
  useDiscreteValues?: boolean;
  discreteValues?: (number | string)[];
}

export interface HPTuningIterationResult {
  iteration: number;
  config: Record<string, string | number | boolean>;
  score: number;
  train_score?: number | null;
  holdout_score?: number | null;
  n_params?: number | null;
}

export type TuningStatus = 'idle' | 'running' | 'done' | 'error' | 'stopped';

export interface HPTunerNodeData extends BaseNodeData {
  category: 'hp_tuner';
  method: HPTunerMethod;
  hyperparams: HyperParams;
  hasUpstreamTrainTestSplit?: boolean;
  connectedPredictorId?: string;
  tunableParams?: HPTuneParam[];
  tuningStatus?: TuningStatus;
  tuningResults?: HPTuningIterationResult[];
  bestConfig?: Record<string, string | number | boolean>;
  bestScore?: number;
  tuningError?: string;
}

export type SurroNodeData =
  | InputNodeData
  | RegressorNodeData
  | FeatureEngineeringNodeData
  | ValidatorNodeData
  | RBLNodeData
  | RBLAggregatorNodeData
  | HPTunerNodeData
  | PostprocessingNodeData
  | CodeExporterNodeData;

export type SurroNode = Node<SurroNodeData>;
export type SurroEdge = Edge;

// ─── Sidebar palette ────────────────────────────────────────────────────────

export interface PaletteItem {
  /** Sidebar group the item is listed under. */
  group: PaletteGroup;
  label: string;
  description: string;
  defaultData: SurroNodeData;
}

export type PaletteGroup =
  | 'input'
  | 'feature_engineering'
  | 'regressor'
  | 'hp_tuner'
  | 'validator'
  | 'postprocessing'
  | 'code_exporter';

// ─── Tabs & settings ────────────────────────────────────────────────────────

export interface Tab {
  id: string;
  name: string;
  nodes: SurroNode[];
  edges: SurroEdge[];
}

export type Theme = 'dark' | 'light';

// ─── Pipeline run results ───────────────────────────────────────────────────

export type Metrics = Record<string, number>;

export interface ValidatorLabelResult {
  label: string;
  metrics: Metrics;
  /** base64 PNG of the true-vs-predicted plot */
  plot: string;
}

export interface ValidatorResult {
  metrics: Metrics;
  per_label: ValidatorLabelResult[];
  holdout?: { metrics: Metrics; per_label: ValidatorLabelResult[] };
}

export interface MultiModelEntry {
  model_name: string;
  metrics: Metrics;
  per_label: ValidatorLabelResult[];
}

export interface MultiModelValidatorResult {
  multi_model: true;
  plots_per_row: number;
  model_results: MultiModelEntry[];
  comparison_bar_plot: string;
  holdout?: { model_results: MultiModelEntry[]; comparison_bar_plot: string };
}

/** Result of a data / feature-engineering node. */
export interface DataSummaryResult {
  status: 'ok';
  n_samples?: number;
  n_features?: number;
  n_holdout?: number;
  n_chunks?: number;
  n_train_chunks?: number;
  n_val_chunks?: number;
  n_test_chunks?: number;
}

/** Result of a trained regressor (and the Flow Forecast validator). */
export interface TrainedModelResult {
  metrics?: Metrics | null;
  is_trained?: boolean;
  n_params?: number;
  /** Field-model benchmark extras. */
  train_seconds?: number;
  infer_ms_per_chunk?: number;
  n_test_chunks?: number;
  training_history?: {
    train_loss: number[]; val_rel_l2: (number | null)[];
    val_mse?: (number | null)[]; val_mae?: (number | null)[]; train_rel_l2?: (number | null)[];
    lr?: number[]; epoch_seconds?: number[]; grad_norm?: number[]; elapsed_seconds?: number[];
    stopped_by?: string | null;
  };
  diagnostics?: Diagnostics | null;
  learning?: LearningStats;
  kind?: string;
}

export interface VideoResult {
  video_file: string;
  case: string;
  /** File mtime — cache-buster so a re-render replaces the shown image. */
  video_version?: number;
}

/** Per-chunk forecast diagnostics (backend: finite_graph/diagnostics.py). */
export interface ChunkDiag {
  name: string; sim: string; geom: string; chunk: number;
  rel_l2: number; mae: number; mse: number; pers_rel_l2: number; skill: number;
  rel_step: number[]; pers_step: number[]; rel_comp: number[]; wall_band: (number | null)[];
  ke_ratio?: number; mag_bias?: number; err_p95?: number; div_pred?: number; div_true?: number; vort_ratio?: number;
}

export interface Diagnostics {
  n_chunks: number;
  mean: Record<string, number | null>;
  median_rel_l2: number; p90_rel_l2: number; max_rel_l2: number; std_rel_l2: number;
  horizon: { rel_l2: number[]; persistence: number[] };
  component: { labels: string[]; rel_l2: number[] };
  wall_band: { labels: string[]; rel_l2: number[] };
  by_geometry: Record<string, { rel_l2: number; n: number }>;
  per_chunk?: ChunkDiag[];
}

export interface LearningStats {
  n_epochs: number; skill?: number | null; verdict?: string; verdict_text?: string;
  first_val?: number; best_val?: number; best_epoch?: number; epochs_to_90?: number; improvement?: number;
  tail_slope?: number; instability?: number; gap?: number | null; train_seconds?: number | null;
  gain_per_min?: number | null; stopped_by?: string | null;
}

/** Raw ``core.train`` history as stored next to the checkpoint. */
export interface RunHistory {
  train_loss: number[];
  val: ({ rel_l2: number; mae: number; mse: number } | Record<string, never>)[];
  train_eval?: ({ rel_l2: number; mae: number; mse: number } | Record<string, never>)[];
  lr?: number[]; epoch_seconds?: number[]; grad_norm?: number[]; elapsed_seconds?: number[];
  stopped_by?: string;
}

export interface RunSummary {
  label: string; model: string; key: string; seed: number;
  hyperparams: Record<string, unknown>;
  metrics: Metrics; diagnostics?: Diagnostics; learning?: LearningStats;
  training_history?: RunHistory;
  n_params: number; train_seconds: number; infer_ms_per_chunk: number; saved_at: number;
}

export interface ExplorerResult { explorer: string; models: string[]; model_keys: string[] }

export interface ReportResult {
  report_file: string;
  report_version?: number;
  samples: number[];
  cases: string[];
  models: string[];
  table: { label: string; rel_l2: number | null; mae: number | null; mse: number | null;
           n_params: number | null; train_s: number | null; infer_ms: number | null }[];
}

export type NodeResult =
  | DataSummaryResult
  | TrainedModelResult
  | ValidatorResult
  | MultiModelValidatorResult
  | VideoResult
  | ReportResult
  | ExplorerResult;

// ─── Notifications ──────────────────────────────────────────────────────────

export interface Notice {
  id: number;
  kind: 'info' | 'success' | 'error';
  text: string;
}
