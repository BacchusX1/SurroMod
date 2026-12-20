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

export type RegressorModel = 'MLP' | 'KRR' | 'FiniteGraphV4';
export type FeatureEngineeringMethod = 'PCA' | 'Scaler' | 'Autoencoder' | 'DatasetSplit';
export type HPTunerMethod = 'AgentBased';
export type ValidatorKind = 'regressor_validator' | 'flow_forecast_v4_validator';
export type PostprocessingKind = 'field_slice_video';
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
  n_test_chunks?: number;
  training_history?: { train_loss: number[]; val_rel_l2: (number | null)[] };
}

export interface VideoResult {
  video_file: string;
  case: string;
  /** File mtime — cache-buster so a re-render replaces the shown image. */
  video_version?: number;
}

export type NodeResult =
  | DataSummaryResult
  | TrainedModelResult
  | ValidatorResult
  | MultiModelValidatorResult
  | VideoResult;

// ─── Notifications ──────────────────────────────────────────────────────────

export interface Notice {
  id: number;
  kind: 'info' | 'success' | 'error';
  text: string;
}
