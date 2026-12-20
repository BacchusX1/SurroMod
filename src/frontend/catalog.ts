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
      return fieldSliceVideoDefaults;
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
  plane: opts(['xy', 'XY'], ['xz', 'XZ'], ['yz', 'YZ']),
  quantity: opts(
    ['velocity_magnitude', '|v|'], ['velocity_x', 'vₓ'], ['velocity_y', 'v_y'], ['velocity_z', 'v_z'],
  ),
  format_mode: opts('Warped-IFW'),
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
]);

/** Keys hidden from the generic editor (edited by dedicated controls). */
export const hiddenKeys = new Set(['data_kind', 'metric_source', 'theme', 'layout']);

/** Tooltips for hyperparameter labels. */
export const hpHints: Record<string, string> = {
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
  max_val_chunks: 'Validate on this many fixed val chunks per epoch (0 = all). Lower = faster epochs.',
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
      return data.inputKind === '3d_field' ? 'Warped-IFW chunks' : 'Scalar table';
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
