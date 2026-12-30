/**
 * catalog.ts – single source of truth for every node type on the canvas:
 * category metadata (title, colour, icon), sidebar palette items, default
 * hyperparameters, select options and parameter hints.
 */
import type {
  HyperParams,
  NodeCategory,
  PaletteGroup,
  PaletteItem,
  RegressorModel,
  SurroNodeData,
} from './types';
import type { IconName } from './components/Icon';

// ─── Categories ─────────────────────────────────────────────────────────────

export interface CategoryMeta {
  title: string;
  color: string;
  icon: IconName;
  /** Node accepts incoming edges. */
  hasInput: boolean;
  /** Node emits outgoing edges. */
  hasOutput: boolean;
}

export const categoryMeta: Record<NodeCategory, CategoryMeta> = {
  input:               { title: 'Data Input',          color: '#10b981', icon: 'database', hasInput: false, hasOutput: true },
  feature_engineering: { title: 'Feature Engineering', color: '#8b5cf6', icon: 'sliders',  hasInput: true,  hasOutput: true },
  rbl:                 { title: 'Residual Learning',   color: '#f97316', icon: 'merge',    hasInput: true,  hasOutput: true },
  rbl_aggregator:      { title: 'Residual Learning',   color: '#f43f5e', icon: 'sigma',    hasInput: true,  hasOutput: true },
  regressor:           { title: 'Regressor',           color: '#3b82f6', icon: 'network',  hasInput: true,  hasOutput: true },
  hp_tuner:            { title: 'HP Tuning',           color: '#14b8a6', icon: 'sparkles', hasInput: true,  hasOutput: false },
  validator:           { title: 'Validation',          color: '#f59e0b', icon: 'gauge',    hasInput: true,  hasOutput: true },
  postprocessing:      { title: 'Postprocessing',      color: '#0ea5e9', icon: 'film',     hasInput: true,  hasOutput: false },
  code_exporter:       { title: 'Export',              color: '#6366f1', icon: 'code',     hasInput: true,  hasOutput: false },
};

export const paletteGroups: { key: PaletteGroup; title: string }[] = [
  { key: 'input', title: 'Data Input' },
  { key: 'feature_engineering', title: 'Feature Engineering' },
  { key: 'regressor', title: 'Regressors' },
  { key: 'hp_tuner', title: 'HP Tuning' },
  { key: 'validator', title: 'Validation' },
  { key: 'postprocessing', title: 'Postprocessing' },
  { key: 'code_exporter', title: 'Export' },
];

// ─── Default hyperparameters ────────────────────────────────────────────────

export const regressorDefaults: Record<RegressorModel, HyperParams> = {
  MLP: {
    hidden_layers: 3,
    neurons_per_layer: 64,
    activation: 'ReLU',
    learning_rate: 0.001,
    epochs: 100,
    batch_size: 32,
    output_dim: 0,
    optimizer: 'Adam',
    loss_function: 'MSE',
    weight_init: 'default',
    dropout: 0.0,
    batch_norm: false,
    lr_scheduler: 'none',
    lr_scheduler_step_size: 10,
    lr_scheduler_gamma: 0.1,
    lr_scheduler_patience: 5,
    gradient_clipping: 0.0,
    early_stopping: false,
    early_stopping_patience: 10,
    weight_decay: 0.0,
    layer_sizes: '',
  },
  KRR: {
    kernel: 'rbf',
    alpha: 1.0,
    gamma: 0.1,
    degree: 3,
    coef0: 1.0,
  },
  FiniteGraphV4: {
    device: 'auto',
    hidden: 192,
    latent: 192,
    epochs: 200,
    lr: 0.0003,
    k1: 24,
    k2: 12,
    n_attn_heads: 4,
    temporal_hidden: 96,
    shared_weights: false,
    dropout: 0.05,
    weight_decay: 1e-5,
    k_pool: 128,
    inference_batch: 768,
    amp: true,
    reuse_checkpoint: false,
    mom_weight: 0.01,
    div_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    train_nodes_per_step: 4096,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
  },
  DNN: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 256,
    depth: 6,
    dropout: 0.0,
    train_nodes_per_step: 16384,
  },
  PINN: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.01,
    mom_weight: 0.01,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 128,
    depth: 6,
    n_fourier: 32,
    fourier_scale: 4.0,
    dropout: 0.0,
    train_nodes_per_step: 0,
  },
  PointNet: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 128,
    global_dim: 256,
    n_global: 4096,
    dropout: 0.0,
    train_nodes_per_step: 8192,
  },
  CNN3D: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    grid: 32,
    base: 24,
    hidden: 128,
    dropout: 0.0,
    train_nodes_per_step: 16384,
  },
  FNO3D: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    grid: 32,
    width: 24,
    modes: 8,
    layers: 4,
    hidden: 128,
    dropout: 0.0,
    train_nodes_per_step: 16384,
  },
  GraphSAGE: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 96,
    fanout: 8,
    dropout: 0.0,
    train_nodes_per_step: 4096,
  },
  DGCNN: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 96,
    fanout: 8,
    dropout: 0.0,
    train_nodes_per_step: 4096,
  },
  GAT: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 96,
    fanout: 8,
    heads: 4,
    dropout: 0.0,
    train_nodes_per_step: 4096,
  },
  Transolver: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 128,
    layers: 4,
    slices: 32,
    heads: 4,
    dropout: 0.0,
    train_nodes_per_step: 8192,
  },
  GINO: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    grid: 32,
    enc: 32,
    width: 24,
    modes: 8,
    layers: 4,
    hidden: 128,
    dropout: 0.0,
    train_nodes_per_step: 16384,
  },
  UFNO3D: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    grid: 32,
    enc: 32,
    width: 24,
    modes: 8,
    layers: 4,
    hidden: 128,
    dropout: 0.0,
    train_nodes_per_step: 16384,
  },
  AFNO3D: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    grid: 32,
    enc: 32,
    width: 32,
    layers: 4,
    blocks: 4,
    hidden: 128,
    dropout: 0.0,
    train_nodes_per_step: 16384,
  },
  DeepONet: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    basis: 64,
    hidden: 128,
    n_branch: 4096,
    dropout: 0.0,
    train_nodes_per_step: 8192,
  },
  PTv3: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 96,
    layers: 4,
    heads: 4,
    patch: 256,
    dropout: 0.0,
    train_nodes_per_step: 8192,
  },
  GNOT: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 96,
    layers: 4,
    heads: 4,
    experts: 2,
    dropout: 0.0,
    train_nodes_per_step: 8192,
  },
  Galerkin: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 96,
    layers: 4,
    heads: 4,
    dropout: 0.0,
    train_nodes_per_step: 8192,
  },
  UPT: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 96,
    supernodes: 256,
    k: 32,
    layers: 4,
    heads: 4,
    dropout: 0.0,
    train_nodes_per_step: 8192,
  },
  MeshGraphNet: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 64,
    steps: 4,
    fanout: 6,
    block: 4096,
    dropout: 0.0,
    train_nodes_per_step: 4096,
  },
  BSMSGNN: {
    device: 'auto',
    epochs: 50,
    lr: 0.0005,
    weight_decay: 1e-05,
    amp: true,
    reuse_checkpoint: false,
    div_weight: 0.0,
    mom_weight: 0.0,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
    max_val_chunks: 0,
    train_eval_chunks: 0,
    time_budget_min: 0,
    hidden: 64,
    levels: 3,
    ratio: 8,
    fanout: 6,
    block: 4096,
    dropout: 0.0,
    train_nodes_per_step: 4096,
  },
};

const fe = {
  PCA: { n_components: 2, whiten: false },
  Scaler: { method: 'MinMax' },
  Autoencoder: {
    latent_dim: 16,
    hidden_layers: 2,
    neurons_per_layer: 64,
    activation: 'ReLU',
    learning_rate: 0.001,
    epochs: 100,
    batch_size: 32,
  },
  DatasetSplitScalar: {
    data_kind: 'scalar',
    split_mode: 'random',
    train_ratio: 0.8,
    val_ratio: 0.0,
    test_ratio: 0.2,
    shuffle: true,
  },
  DatasetSplit3D: {
    data_kind: '3d_field',
    train_ratio: 0.7,
    val_ratio: 0.15,
    test_ratio: 0.15,
    stratify_by_geometry: true,
    fit_stats: true,
  },
} satisfies Record<string, HyperParams>;

/**
 * The complete hyperparameter set of a node type. Loaded workflows are
 * normalised to exactly these keys (missing ones filled, stale ones dropped).
 */
export function defaultHyperparams(data: SurroNodeData): HyperParams | undefined {
  switch (data.category) {
    case 'regressor':
      return regressorDefaults[data.model];
    case 'feature_engineering':
      if (data.method === 'DatasetSplit') {
        return data.hyperparams?.data_kind === '3d_field' ? fe.DatasetSplit3D : fe.DatasetSplitScalar;
      }
      return fe[data.method];
    case 'hp_tuner':
      return hpTunerDefaults;
    case 'postprocessing':
      switch (data.postprocessingKind) {
        case 'benchmark_report': return benchmarkReportDefaults;
        case 'training_explorer': return trainingExplorerDefaults;
        case 'error_explorer': return errorExplorerDefaults;
        case 'slice_explorer': return sliceExplorerDefaults;
        default: return fieldSliceVideoDefaults;
      }
    default:
      return undefined;
  }
}

const hpTunerDefaults: HyperParams = {
  n_iterations: 50,
  exploration_rate: 0.1,
  scoring_metric: 'r2',
  metric_source: 'train',
};

const fieldSliceVideoDefaults: HyperParams = {
  case_index: 0,
  plane: 'xz',
  slice_idx: 1,
  quantity: 'velocity_magnitude',
  theme: 'dark',
  layout: 'row',
};

export const trainingExplorerDefaults: HyperParams = {};
export const errorExplorerDefaults: HyperParams = {};
export const sliceExplorerDefaults: HyperParams = {
  case_index: 0, plane: 'xz', resolution: 3, slice_idx: 1, quantity: 'velocity_magnitude', time_step: 4,
};

export const benchmarkReportDefaults: HyperParams = {
  title: '3D field model benchmark',
  samples: '1, 50, 80',
  plane: 'xz',
  slice_idx: 1,
  quantity: 'velocity_magnitude',
  report_theme: 'dark',
  video_layout: 'row',
  embed_media: true,
};

/** Checkpoint file prefix of each field model (backend: ``<key>_seed<N>.pt``). */
export const checkpointKey: Partial<Record<RegressorModel, string>> = {
  FiniteGraphV4: 'finite_graph_v4', DNN: 'dnn', PINN: 'pinn', PointNet: 'pointnet', CNN3D: 'cnn3d',
  FNO3D: 'fno3d', GraphSAGE: 'graphsage', DGCNN: 'dgcnn', GAT: 'gat', Transolver: 'transolver',
  GINO: 'gino', UFNO3D: 'ufno3d', AFNO3D: 'afno3d', DeepONet: 'deeponet', PTv3: 'ptv3', GNOT: 'gnot', Galerkin: 'galerkin', UPT: 'upt', MeshGraphNet: 'meshgraphnet', BSMSGNN: 'bsmsgnn',
};

// ─── Select options ─────────────────────────────────────────────────────────

type Options = { label: string; value: string }[];
const opts = (...values: (string | [string, string])[]): Options =>
  values.map((v) => (Array.isArray(v) ? { value: v[0], label: v[1] } : { value: v, label: v }));

/** Enum-like hyperparameters, rendered as <select>. Keys are hyperparam names. */
export const selectOptions: Record<string, Options> = {
  activation: opts('ReLU', 'GELU', 'SiLU', 'Tanh', 'Sigmoid', 'LeakyReLU', 'ELU'),
  optimizer: opts('Adam', 'AdamW', 'SGD', 'RMSprop', 'LBFGS'),
  loss_function: opts('MSE', 'MAE', 'Huber', ['SmoothL1', 'Smooth L1']),
  weight_init: opts(
    ['default', 'PyTorch default'], ['xavier_uniform', 'Xavier uniform'], ['xavier_normal', 'Xavier normal'],
    ['kaiming_uniform', 'Kaiming uniform'], ['kaiming_normal', 'Kaiming normal'], ['orthogonal', 'Orthogonal'],
  ),
  lr_scheduler: opts(['none', 'None'], ['step', 'Step'], ['cosine', 'Cosine'], ['plateau', 'Plateau'], ['exponential', 'Exponential']),
  kernel: opts(['rbf', 'RBF'], ['linear', 'Linear'], ['poly', 'Polynomial'], ['sigmoid', 'Sigmoid']),
  method: opts(['MinMax', 'Min-max'], ['Standard', 'Standard (z-score)'], ['LogTransform', 'Log transform']),
  data_kind: opts(['scalar', 'Scalar (X / y)'], ['3d_field', '3D field (chunks)']),
  split_mode: opts(['random', 'Random'], ['sequential', 'Sequential']),
  scoring_metric: opts(['r2', 'R²'], ['rmse', 'RMSE'], ['mae', 'MAE']),
  report_theme: opts(['dark', 'Dark'], ['light', 'Light']),
  video_layout: opts(['row', 'Side by side'], ['column', 'Stacked']),
  plane: opts(['xy', 'XY'], ['xz', 'XZ'], ['yz', 'YZ']),
  quantity: opts(
    ['velocity_magnitude', '|v|'], ['velocity_x', 'vₓ'], ['velocity_y', 'v_y'], ['velocity_z', 'v_z'],
  ),
  format_mode: opts(['Warped-IFW', 'Warped-IFW (transient velocity)'], ['AhmedML-Surface', 'AhmedML · surface p / wss + Cd, Cl'], ['AhmedML-Volume', 'AhmedML · volume u / p']),
  device: opts(['auto', 'Auto (CUDA if available)'], ['cuda', 'CUDA'], ['cpu', 'CPU']),
};

/** Keys shown under the "Advanced" tab instead of "Basic". */
export const advancedKeys = new Set([
  // Generic training
  'optimizer', 'loss_function', 'weight_init', 'dropout', 'batch_norm',
  'lr_scheduler', 'lr_scheduler_step_size', 'lr_scheduler_gamma', 'lr_scheduler_patience',
  'gradient_clipping', 'early_stopping', 'early_stopping_patience', 'weight_decay',
  'layer_sizes', 'output_dim', 'coef0', 'degree',
  // Dataset split
  'shuffle', 'split_mode', 'stratify_by_geometry', 'fit_stats',
  // Finite Graph v4
  'k1', 'k2', 'n_attn_heads', 'temporal_hidden', 'shared_weights', 'k_pool',
  'inference_batch', 'amp', 'reuse_checkpoint', 'mom_weight', 'div_weight', 'enstrophy_weight',
  'warmup_epochs', 'progress_every', 'seed', 'device',
  // Benchmark field models
  'depth', 'n_fourier', 'fourier_scale', 'global_dim', 'n_global', 'grid', 'base', 'width', 'modes',
  'layers', 'fanout', 'heads', 'slices',
]);

/** Keys hidden from the generic editor (edited by dedicated controls). */
export const hiddenKeys = new Set(['data_kind', 'metric_source', 'theme', 'layout']);

/** Tooltips for hyperparameter labels. */
export const hpHints: Record<string, string> = {
  samples: 'Indices into the test chunk list, separated by comma or space (e.g. "1, 50, 80"). Out-of-range values are clamped.',
  embed_media: 'Embed the gifs in the HTML (one portable file; larger).',
  train_ratio: 'Fraction of samples used for training.',
  val_ratio: 'Fraction used for validation (merged into training for scalar data).',
  test_ratio: 'Fraction held out for the final (holdout) evaluation.',
  split_mode: 'Random shuffles before splitting; sequential keeps the row order.',
  shuffle: 'Shuffle samples before splitting.',
  stratify_by_geometry: 'Spread every airfoil geometry across train / val / test.',
  fit_stats: 'Fit feature normalisation statistics on the training chunks.',
  learning_rate: 'Initial learning rate of the optimizer.',
  lr: 'Initial learning rate (AdamW, cosine schedule).',
  batch_size: 'Samples per gradient step.',
  optimizer: 'AdamW decouples weight decay from the adaptive learning rate.',
  weight_decay: 'L2 regularisation strength.',
  early_stopping_patience: 'Stop after this many epochs without improvement (0 = off).',
  dropout: 'Dropout probability after each hidden layer.',
  layer_sizes: 'Comma-separated hidden widths, e.g. "128,64,32". Overrides hidden layers × neurons.',
  output_dim: 'Output width when the regressor is used as a transform (0 = number of labels).',
  hidden: 'Width of the message-passing layers.',
  latent: 'Width of the fused directional latent.',
  k1: 'First-hop neighbours per direction.',
  k2: 'Second-hop neighbours per first-hop node.',
  k_pool: 'Candidate pool size for the directional kNN search.',
  amp: 'bfloat16 mixed precision on CUDA.',
  reuse_checkpoint: 'Skip training if a checkpoint for this seed exists; load it and only evaluate. Turn off to retrain.',
  mom_weight: 'Weight of the Navier–Stokes momentum residual loss.',
  div_weight: 'Weight of the soft incompressibility (divergence) loss.',
  enstrophy_weight: 'Weight of the enstrophy-matching loss.',
  progress_every: 'Log training progress every N steps.',
  train_nodes_per_step:
    'Random points per chunk used in each training step. Memory scales with it; 0 = whole chunk (needs far more than 8 GB). Physics losses are skipped while sampling.',
  train_eval_chunks: 'Also evaluate this many fixed TRAIN chunks per epoch to measure the generalisation gap (0 = off).',
  time_budget_min: 'Hard wall-clock cap for training in minutes (0 = none). The best checkpoint so far is kept.',
  max_val_chunks: 'Validate on this many fixed val chunks per epoch (0 = all). Lower = faster epochs.',
  depth: 'Number of residual blocks.',
  n_fourier: 'Number of random Fourier frequencies used to encode the position.',
  fourier_scale: 'Standard deviation of the Fourier frequencies (higher = finer detail).',
  global_dim: 'Width of the pooled global context vector.',
  n_global: 'Points used to compute the global context at test time.',
  grid: 'Voxel grid resolution per axis (must be divisible by 8).',
  base: 'Channels of the first U-Net level (doubles per level).',
  width: 'Channel width of the Fourier layers.',
  modes: 'Retained Fourier modes per axis (≤ grid/2).',
  layers: 'Number of Fourier / attention layers.',
  fanout: 'Neighbours per node used in message passing (≤ 16).',
  heads: 'Attention heads.',
  slices: 'Slice tokens of the physics attention.',
  case_index: 'Index of the test chunk to render.',
  slice_idx: 'Which of the three slice positions along the normal axis to show.',
  n_iterations: 'Number of configurations the agent evaluates.',
  exploration_rate: '0 = greedy refinement, 1 = bold exploration (LLM temperature).',
  scoring_metric: 'Metric the agent optimises (R² is maximised, errors minimised).',
};

// ─── Palette ────────────────────────────────────────────────────────────────

const regressorLabel: Record<RegressorModel, string> = {
  MLP: 'MLP',
  KRR: 'Kernel Ridge',
  FiniteGraphV4: 'Finite Graph v4',
  DNN: 'DNN (point-wise MLP)',
  PINN: 'PINN',
  PointNet: 'PointNet',
  CNN3D: 'CNN 3D (voxel U-Net)',
  FNO3D: 'FNO 3D',
  GraphSAGE: 'GraphSAGE',
  DGCNN: 'DGCNN (EdgeConv)',
  GAT: 'Graph Attention (GAT)',
  Transolver: 'Transolver',
  GINO: 'GINO (geometry-informed operator)',
  UFNO3D: 'U-FNO 3D',
  AFNO3D: 'AFNO 3D',
  DeepONet: 'DeepONet',
  PTv3: 'Point Transformer v3',
  GNOT: 'GNOT',
  Galerkin: 'Galerkin Transformer',
  UPT: 'UPT (supernode transformer)',
  MeshGraphNet: 'MeshGraphNet',
  BSMSGNN: 'BSMS multiscale GNN',
};

const item = (
  group: PaletteGroup,
  label: string,
  description: string,
  data: Omit<SurroNodeData, 'label'>,
): PaletteItem => ({ group, label, description, defaultData: { label, ...data } as SurroNodeData });

export const paletteItems: PaletteItem[] = [
  item('input', 'Scalar Data', 'CSV or HDF5 table — pick feature and label columns.', {
    category: 'input', inputKind: 'scalar', source: '', fileName: '', columns: [], features: [], labels: [],
  }),
  item('input', '3D Field', 'Directory of warped-ifw .npz chunks (velocity fields).', {
    category: 'input', inputKind: '3d_field', source: '', fileName: '', columns: [], features: [], labels: [],
    hyperparams: { format_mode: 'Warped-IFW', data_dir: 'data/warped-ifw' },
  }),

  item('feature_engineering', 'Dataset Split', 'Train / validation / holdout split.', {
    category: 'feature_engineering', method: 'DatasetSplit', hyperparams: { ...fe.DatasetSplitScalar },
  }),
  item('feature_engineering', 'Scaler', 'Min-max, standard or log scaling of features.', {
    category: 'feature_engineering', method: 'Scaler', hyperparams: { ...fe.Scaler },
  }),
  item('feature_engineering', 'PCA', 'Linear dimensionality reduction.', {
    category: 'feature_engineering', method: 'PCA', hyperparams: { ...fe.PCA },
  }),
  item('feature_engineering', 'Autoencoder', 'Non-linear latent features (PyTorch).', {
    category: 'feature_engineering', method: 'Autoencoder', hyperparams: { ...fe.Autoencoder },
  }),
  item('feature_engineering', 'RBL', 'Residual-based learning: feeds residual targets to the next regressor.', {
    category: 'rbl', lambda_kernel: 1.0, lambda_residual: 0.01,
  }),
  item('feature_engineering', 'RBL Aggregator', 'Combines base and residual predictions: ŷ = z + r.', {
    category: 'rbl_aggregator',
  }),

  ...(Object.keys(regressorLabel) as RegressorModel[]).map((model) =>
    item('regressor', regressorLabel[model], {
      MLP: 'Fully connected network (PyTorch).',
      KRR: 'Kernel ridge regression (RBF, linear, poly, sigmoid).',
      FiniteGraphV4: 'Directional GNN forecasting transient 3D velocity fields.',
      DNN: 'Benchmark: residual MLP applied per point (field features only).',
      PINN: 'Benchmark: Fourier-feature coordinate network with Navier–Stokes / continuity residual losses.',
      PointNet: 'Benchmark: per-point MLP with global max/mean-pooled context.',
      CNN3D: 'Benchmark: points → voxel grid → 3D U-Net → trilinear read-out.',
      FNO3D: 'Benchmark: points → voxel grid → 3D Fourier Neural Operator.',
      GraphSAGE: 'Benchmark: 2-layer GraphSAGE on the kNN graph.',
      DGCNN: 'Benchmark: 2-layer EdgeConv (max aggregation) on the kNN graph.',
      GAT: 'Benchmark: 2-layer multi-head graph attention on the kNN graph.',
      Transolver: 'Benchmark: Physics-Attention transformer over slice tokens.',
      GINO: "Benchmark: learned point encoder \u2192 latent grid \u2192 FNO \u2192 trilinear decode.",
      UFNO3D: "Benchmark: FNO with U-Net branches in the last Fourier layers.",
      AFNO3D: "Benchmark: Adaptive Fourier Neural Operator (per-frequency block MLP).",
      DeepONet: "Benchmark: branch net on a pooled point set \u00d7 trunk net on the query point.",
      PTv3: "Benchmark: Morton-serialised patch attention with shifted patches.",
      GNOT: "Benchmark: normalised linear attention + gated 2-expert FFN.",
      Galerkin: "Benchmark: softmax-free Galerkin attention.",
      UPT: "Benchmark: supernode pooling \u2192 latent transformer \u2192 cross-attention decoder.",
      MeshGraphNet: "Benchmark: encode-process-decode GNN with edge latents (block-wise).",
      BSMSGNN: "Benchmark: multiscale GNN with pooling/unpooling over spatial clusters.",
    }[model], {
      category: 'regressor', model, role: 'final', hyperparams: { ...regressorDefaults[model] },
    }),
  ),

  item('hp_tuner', 'Agent Tuner', 'Local LLM proposes hyperparameters for a connected regressor.', {
    category: 'hp_tuner', method: 'AgentBased', hyperparams: { ...hpTunerDefaults },
  }),

  item('validator', 'Regressor Validator', 'R², RMSE, MAE and true-vs-predicted plots; compares models.', {
    category: 'validator', validatorKind: 'regressor_validator', plotsPerRow: 3,
  }),
  item('validator', 'Flow Forecast Validator', 'rel-L2, MAE, MSE of a Finite Graph model on the test chunks.', {
    category: 'validator', validatorKind: 'flow_forecast_v4_validator', plotsPerRow: 3,
  }),

  item('postprocessing', 'Field Slice Video', 'Animated ground truth / prediction / error slice.', {
    category: 'postprocessing', postprocessingKind: 'field_slice_video', hyperparams: { ...fieldSliceVideoDefaults },
  }),

  item('postprocessing', 'Benchmark Report', 'HTML comparison of all connected regressors: scalar metrics + slice videos for chosen test samples.', {
    category: 'postprocessing', postprocessingKind: 'benchmark_report', hyperparams: { ...benchmarkReportDefaults },
  }),

  item('postprocessing', 'Training Explorer', 'Interactive training curves, convergence and overfitting diagnostics of all connected regressors.', {
    category: 'postprocessing', postprocessingKind: 'training_explorer', hyperparams: { ...trainingExplorerDefaults },
  }),
  item('postprocessing', 'Error Explorer', 'Interactive per-chunk error analysis, head-to-head scatter and worst-case chunks.', {
    category: 'postprocessing', postprocessingKind: 'error_explorer', hyperparams: { ...errorExplorerDefaults },
  }),
  item('postprocessing', 'Slice Explorer', 'Interactive slice viewer: scrub case, plane, slice and forecast step for several models at once.', {
    category: 'postprocessing', postprocessingKind: 'slice_explorer', hyperparams: { ...sliceExplorerDefaults },
  }),

  item('code_exporter', 'Code Exporter', 'Generate a standalone train.py (MLP / KRR pipelines).', {
    category: 'code_exporter', exportStatus: 'idle', outputFilename: 'train.py',
  }),
];

// ─── Display helpers ────────────────────────────────────────────────────────

export const humanize = (key: string): string => key.replace(/_/g, ' ');

/** Short subtitle shown under a node's title. */
export function nodeSubtitle(data: SurroNodeData): string {
  switch (data.category) {
    case 'input':
      return data.inputKind === '3d_field' ? `${String((data.hyperparams as Record<string, unknown> | undefined)?.format_mode ?? 'Warped-IFW')} chunks` : 'Scalar table';
    case 'feature_engineering':
      if (data.method === 'DatasetSplit') {
        const hp = data.hyperparams;
        const pct = (v: unknown) => Math.round(Number(v) * 100);
        return `${pct(hp.train_ratio)} / ${pct(hp.val_ratio)} / ${pct(hp.test_ratio)} · ${hp.data_kind === '3d_field' ? '3D' : 'scalar'}`;
      }
      if (data.method === 'Scaler') return String(data.hyperparams.method);
      if (data.method === 'PCA') return `${data.hyperparams.n_components} components`;
      return `latent ${data.hyperparams.latent_dim}`;
    case 'regressor':
      return `${regressorLabel[data.model] ?? data.model}${data.role === 'transform' ? ' · transform' : ''}`;
    case 'rbl':
      return `λk ${data.lambda_kernel} · λr ${data.lambda_residual}`;
    case 'rbl_aggregator':
      return 'ŷ = z + r';
    case 'hp_tuner':
      return `${data.hyperparams.n_iterations} iterations · ${String(data.hyperparams.scoring_metric).toUpperCase()}`;
    case 'validator':
      return data.validatorKind === 'flow_forecast_v4_validator' ? 'Flow forecast' : 'Regression metrics';
    case 'postprocessing':
      if (data.postprocessingKind === 'benchmark_report') return `samples ${String(data.hyperparams.samples)}`;
      if (data.postprocessingKind === 'training_explorer') return 'training curves';
      if (data.postprocessingKind === 'error_explorer') return 'per-chunk errors';
      if (data.postprocessingKind === 'slice_explorer') return 'interactive slices';
      return `${String(data.hyperparams.plane).toUpperCase()} · ${humanize(String(data.hyperparams.quantity))}`;
    case 'code_exporter':
      return data.outputFilename ?? 'train.py';
  }
}

/** Format a metric value compactly. */
export function fmtMetric(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return v.toFixed(a >= 100 ? 1 : 4);
}

/** Checkpoint-key suffix of the dataset feeding ``id`` (backend: ``<key>_ahmed-surface``); '' for warped-ifw. */
export function taskKeySuffix(
  id: string,
  nodes: { id: string; data: { category: string; inputKind?: string; hyperparams?: unknown } }[],
  edges: { source: string; target: string }[],
): string {
  const seen = new Set<string>();
  const stack = [id];
  while (stack.length) {
    const cur = stack.pop()!;
    for (const e of edges) {
      if (e.target !== cur || seen.has(e.source)) continue;
      seen.add(e.source);
      const n = nodes.find((x) => x.id === e.source);
      if (n?.data.category === 'input' && n.data.inputKind === '3d_field') {
        const fm = String((n.data.hyperparams as Record<string, unknown> | undefined)?.format_mode ?? '');
        if (fm.startsWith('AhmedML-')) return `_ahmed-${fm.slice(8).toLowerCase()}`;
        return '';
      }
      stack.push(e.source);
    }
  }
  return '';
}
