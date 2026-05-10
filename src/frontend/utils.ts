import type {
  PaletteItem,
  RegressorModel,
  ClassifierModel,
  FeatureEngineeringMethod,
  HPTunerMethod,
  HyperParams,
  RegressorRole,
  PostprocessingKind,
  SurroNodeData,
} from './types';

// ─── Default hyperparameters per regressor model ────────────────────────────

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
  LSTM: {
    hidden_size: 64,
    num_layers: 2,
    dropout: 0.1,
    learning_rate: 0.001,
    epochs: 100,
    sequence_length: 10,
  },
  CNN: {
    num_conv_layers: 3,
    filters: 32,
    kernel_size: 3,
    learning_rate: 0.001,
    epochs: 100,
    batch_size: 32,
  },
  KRR: {
    kernel: 'rbf',
    alpha: 1.0,
    gamma: 0.1,
    degree: 3,
    output_dim: 0,
  },
  Polynomial: {
    degree: 3,
    interaction_only: false,
    include_bias: true,
  },
  NeuralOperator: {
    modes: 12,
    width: 32,
    depth: 4,
    learning_rate: 0.001,
    epochs: 100,
  },
  PINN: {
    hidden_layers: 4,
    neurons_per_layer: 64,
    physics_loss_weight: 0.1,
    learning_rate: 0.001,
    epochs: 200,
  },
  FiniteGraphV4: {
    // Model architecture
    in_ch: 26,
    hidden: 192,
    latent: 192,
    k1: 24,
    k2: 12,
    n_attn_heads: 4,
    out_heads: 5,
    out_ch_per_head: 3,
    shared_weights: false,
    dropout: 0.05,
    temporal_hidden: 96,
    // Inference
    k_pool: 128,
    inference_batch: 768,
    // Training
    epochs: 200,
    lr: 0.0003,
    weight_decay: 1e-5,
    amp: true,
    div_weight: 0.0,
    mom_weight: 0.01,
    enstrophy_weight: 0.0,
    warmup_epochs: 0,
    early_stopping_patience: 0,
    progress_every: 20,
    seed: 0,
  },
};

// ─── Default hyperparameters per classifier model ───────────────────────────

export const classifierDefaults: Record<ClassifierModel, HyperParams> = {
  RandomForest: {
    n_estimators: 100,
    max_depth: 10,
    min_samples_split: 2,
    min_samples_leaf: 1,
  },
  SVM: {
    kernel: 'rbf',
    C: 1.0,
    gamma: 'scale',
    degree: 3,
  },
  DecisionTree: {
    max_depth: 10,
    min_samples_split: 2,
    criterion: 'gini',
  },
  KNN: {
    n_neighbors: 5,
    weights: 'uniform',
    metric: 'euclidean',
  },
  GradientBoosting: {
    n_estimators: 100,
    learning_rate: 0.1,
    max_depth: 3,
    subsample: 1.0,
  },
  LogisticRegression: {
    C: 1.0,
    penalty: 'l2',
    solver: 'lbfgs',
    max_iter: 100,
  },
};

// ─── Default hyperparameters per feature engineering method ──────────────────

export const featureEngineeringDefaults: Record<FeatureEngineeringMethod, HyperParams> = {
  PCA: {
    n_components: 2,
    whiten: false,
  },
  GeometrySampler: {
    n_points: 100,
    sampling_method: 'uniform',
  },
  Scaler: {
    method: 'MinMax',
  },
  Autoencoder: {
    latent_dim: 16,
    hidden_layers: 2,
    neurons_per_layer: 64,
    activation: 'ReLU',
    learning_rate: 0.001,
    epochs: 100,
    batch_size: 32,
  },
  DatasetSplit: {
    data_kind: 'scalar',
    split_mode: 'random',
    train_ratio: 0.7,
    val_ratio: 0.15,
    test_ratio: 0.15,
    random_seed: 42,
    shuffle: true,
  },
  FeatureNormalizer: {
    normalizer_mode: 'standard',
    per_component: false,
    epsilon: 1e-8,
  },
};

// ─── Default hyperparameters per HP tuner method ────────────────────────────

export const hpTunerDefaults: Record<HPTunerMethod, HyperParams> = {
  GridSearch: {
    n_folds: 5,
    scoring_metric: 'r2',
    parallel_jobs: -1,
  },
  AgentBased: {
    n_iterations: 50,
    exploration_rate: 0.1,
    scoring_metric: 'r2',
    metric_source: 'train',
  },
  OptimiserBased: {
    n_trials: 100,
    algorithm: 'tpe',
    scoring_metric: 'r2',
    timeout: 600,
  },
};

export const postprocessingDefaults: Record<PostprocessingKind, HyperParams> = {
  field_slice_video: {
    case_index: 0,
    plane: 'xz',
    slice_idx: 1,
    quantity: 'velocity_magnitude',
    model_name: 'fg4',
  },
};

// ─── Advanced hyperparameter keys ───────────────────────────────────────────
// Keys listed here will appear in the "Advanced" tab rather than "Basic".
// Rule of thumb: Basic = "first things you'd touch"; Advanced = tuning/research.

export const advancedKeys: Set<string> = new Set([
  // ── Generic ML (all models) ──────────────────────────────────────────────
  'optimizer',
  'loss_function',
  'weight_init',
  'dropout',
  'batch_norm',
  'lr_scheduler',
  'lr_scheduler_step_size',
  'lr_scheduler_gamma',
  'lr_scheduler_patience',
  'gradient_clipping',
  'early_stopping',
  'early_stopping_patience',
  'weight_decay',
  'layer_sizes',
  'coef0',
  'output_dim',
  'scheduler',
  // ── Dataset split — reproducibility ─────────────────────────────────────
  'random_seed',
  'shuffle',
  'data_kind',
  // ── Feature normalizer — precision ───────────────────────────────────────
  'per_component',
  'epsilon',
]);

// ─── Hyperparameter hints ────────────────────────────────────────────────────
// Shown as tooltips when hovering over a parameter label in the Inspector.

export const hpHints: Record<string, string> = {
  // ── Dataset Split ────────────────────────────────────────────────────────
  train_ratio: 'Fraction of samples used for training.',
  val_ratio: 'Fraction used for validation (early stopping monitor).',
  test_ratio: 'Fraction held out for final evaluation.',
  split_mode: 'Random shuffles before splitting; Sequential preserves temporal order.',
  random_seed: 'RNG seed for reproducible splits.',
  shuffle: 'Shuffle samples before splitting.',
  data_kind: 'Problem type — determines which metrics and targets are used.',
  // ── Feature Normalizer ───────────────────────────────────────────────────
  normalizer_mode: 'Normalisation strategy applied to features.',
  per_component: 'Compute separate normalisation statistics for each feature dimension.',
  epsilon: 'Small constant added to the standard deviation to avoid division by zero.',
  // ── Generic training ─────────────────────────────────────────────────────
  learning_rate: 'Initial learning rate for the optimizer.',
  batch_size: 'Number of samples per gradient step.',
  optimizer: 'Gradient descent algorithm. AdamW adds decoupled L2 regularisation and is recommended.',
  weight_decay: 'L2 regularisation coefficient (AdamW decouples it from the adaptive learning rate).',
  scheduler: 'Learning-rate schedule. "cosine" anneals from lr → 0 over num_epochs.',
  early_stopping_patience: 'Stop training if the monitored loss does not improve for this many epochs.',
  dropout: 'Dropout probability applied after each hidden layer in MLPs.',
};

// ─── Palette items ──────────────────────────────────────────────────────────

const inputKinds: { kind: import('./types').InputKind; label: string }[] = [
  { kind: 'scalar', label: 'Scalar Data' },
  { kind: 'time_series', label: 'Time Series' },
  { kind: '3d_field', label: '3D Field' },
];

const inputItems: PaletteItem[] = inputKinds.map(({ kind, label }) => {
  const base: any = {
    label,
    category: 'input' as const,
    inputKind: kind,
    source: '',
    fileName: '',
    columns: [],
    features: [],
    labels: [],
  };

  // Default hyperparams for the general 3D-field digester. Phase 3 fills in
  // format-specific options (Warped-IFW, etc.).
  if (kind === '3d_field') {
    base.hyperparams = {
      format_mode: 'Warped-IFW',
      data_dir: 'data/warped-ifw',
    };
  }

  return {
    category: 'input' as const,
    label,
    implemented: kind !== 'time_series',
    defaultData: base,
  };
});

const regressorModels: RegressorModel[] = [
  'MLP',
  'LSTM',
  'CNN',
  'KRR',
  'Polynomial',
  'NeuralOperator',
  'PINN',
  'FiniteGraphV4',
];

const _regressorStubs = new Set<RegressorModel>([
  'LSTM', 'CNN', 'Polynomial', 'NeuralOperator', 'PINN',
]);
const _hpTunerStubs = new Set<HPTunerMethod>(['GridSearch', 'OptimiserBased']);

const _regressorLabel = (model: RegressorModel): string => {
  if (model === 'NeuralOperator') return 'Neural Operator';
  if (model === 'PINN') return 'Physics Informed';
  if (model === 'FiniteGraphV4') return 'Finite Graph v4';
  return model;
};

const regressorItems: PaletteItem[] = regressorModels.map((model) => ({
  category: 'regressor' as const,
  label: _regressorLabel(model),
  implemented: !_regressorStubs.has(model),
  defaultData: {
    label: _regressorLabel(model),
    category: 'regressor' as const,
    model,
    hyperparams: { ...regressorDefaults[model] },
    role: 'final' as RegressorRole,
  },
}));

const classifierModels: ClassifierModel[] = [
  'RandomForest',
  'SVM',
  'DecisionTree',
  'KNN',
  'GradientBoosting',
  'LogisticRegression',
];

const classifierItems: PaletteItem[] = classifierModels.map((model) => {
  const displayName: Record<ClassifierModel, string> = {
    RandomForest: 'Random Forest',
    SVM: 'SVM',
    DecisionTree: 'Decision Tree',
    KNN: 'KNN',
    GradientBoosting: 'Gradient Boosting',
    LogisticRegression: 'Logistic Regression',
  };
  return {
    category: 'classifier' as const,
    label: displayName[model],
    implemented: false,
    defaultData: {
      label: displayName[model],
      category: 'classifier' as const,
      model,
      hyperparams: { ...classifierDefaults[model] },
    },
  };
});

const featureEngineeringMethods: FeatureEngineeringMethod[] = [
  'PCA',
  'GeometrySampler',
  'Scaler',
  'Autoencoder',
  'DatasetSplit',
  'FeatureNormalizer',
];

const featureEngineeringItems: PaletteItem[] = featureEngineeringMethods.map((method) => {
  const displayName: Record<FeatureEngineeringMethod, string> = {
    PCA: 'PCA',
    GeometrySampler: 'Geometry Sampler',
    Scaler: 'Scaler',
    Autoencoder: 'Autoencoder',
    DatasetSplit: 'Dataset Split',
    FeatureNormalizer: 'Feature Normalizer',
  };
  return {
    category: 'feature_engineering' as const,
    label: displayName[method],
    defaultData: {
      label: displayName[method],
      category: 'feature_engineering' as const,
      method,
      hyperparams: { ...featureEngineeringDefaults[method] },
    },
  };
});

// Validator items appear under Postprocessing in the sidebar
const validatorItems: PaletteItem[] = [
  {
    category: 'postprocessing',
    label: 'Classifier Validator',
    implemented: false,
    defaultData: {
      label: 'Classifier Validator',
      category: 'validator',
      validatorKind: 'classifier_validator',
      plotsPerRow: 4,
    } as unknown as import('./types').SurroNodeData,
  },
  {
    category: 'postprocessing',
    label: 'Regressor Validator',
    defaultData: {
      label: 'Regressor Validator',
      category: 'validator',
      validatorKind: 'regressor_validator',
      plotsPerRow: 4,
    } as unknown as import('./types').SurroNodeData,
  },
  {
    category: 'postprocessing',
    label: 'Relation Seeker',
    implemented: false,
    defaultData: {
      label: 'Relation Seeker',
      category: 'validator',
      validatorKind: 'relation_seeker',
      plotsPerRow: 4,
    } as unknown as import('./types').SurroNodeData,
  },
  {
    category: 'postprocessing',
    label: 'Flow Forecast v4 Validator',
    defaultData: {
      label: 'Flow Forecast v4 Validator',
      category: 'validator',
      validatorKind: 'flow_forecast_v4_validator',
      plotsPerRow: 4,
      hyperparams: {},
    } as unknown as import('./types').SurroNodeData,
  },
];

const inferenceItems: PaletteItem[] = [
  {
    category: 'inference',
    label: 'Inference',
    implemented: false,
    defaultData: {
      label: 'Inference',
      category: 'inference',
      modelSource: '',
      batchSize: 1,
    },
  },
];

const hpTunerMethods: HPTunerMethod[] = [
  'GridSearch',
  'AgentBased',
  'OptimiserBased',
];

const hpTunerItems: PaletteItem[] = hpTunerMethods.map((method) => {
  const displayName: Record<HPTunerMethod, string> = {
    GridSearch: 'Grid Search',
    AgentBased: 'Agent Based',
    OptimiserBased: 'Optimiser Based',
  };
  return {
    category: 'hp_tuner' as const,
    label: displayName[method],
    implemented: !_hpTunerStubs.has(method),
    defaultData: {
      label: displayName[method],
      category: 'hp_tuner' as const,
      method,
      hyperparams: { ...hpTunerDefaults[method] },
    },
  };
});

const rblItems: PaletteItem[] = [
  {
    category: 'feature_engineering' as const,
    label: 'RBL',
    defaultData: {
      label: 'RBL',
      category: 'rbl' as const,
      lambda_kernel: 1.0,
      lambda_residual: 0.01,
    } as unknown as SurroNodeData,
  },
  {
    category: 'feature_engineering' as const,
    label: 'RBL Aggregator',
    defaultData: {
      label: 'RBL Aggregator',
      category: 'rbl_aggregator' as const,
    } as unknown as SurroNodeData,
  },
];

const postprocessingItems: PaletteItem[] = [
  {
    category: 'postprocessing' as const,
    label: 'Field Slice Video',
    defaultData: {
      label: 'Field Slice Video',
      category: 'postprocessing' as const,
      postprocessingKind: 'field_slice_video' as const,
      hyperparams: { ...postprocessingDefaults.field_slice_video },
    },
  },
];

const codeExporterItems: PaletteItem[] = [
  {
    category: 'code_exporter' as const,
    label: 'Code Exporter',
    defaultData: {
      label: 'Code Exporter',
      category: 'code_exporter' as const,
      exportStatus: 'idle',
      outputFilename: 'train.py',
    },
  },
];

export const paletteItems: PaletteItem[] = [
  ...inputItems,
  ...featureEngineeringItems,
  ...regressorItems,
  ...classifierItems,
  ...rblItems,
  ...hpTunerItems,
  ...validatorItems,
  ...inferenceItems,
  ...postprocessingItems,
  ...codeExporterItems,
];

// ─── ID generators ──────────────────────────────────────────────────────────

let _counter = 0;

export function nextNodeId(): string {
  return `node_${Date.now()}_${_counter++}`;
}

export function nextTabId(): string {
  return `tab_${Date.now()}_${_counter++}`;
}

// ─── Category → colour mapping ─────────────────────────────────────────────

export const categoryColor: Record<string, string> = {
  input: '#4ade80',
  regressor: '#60a5fa',
  classifier: '#f472b6',
  validator: '#facc15',
  feature_engineering: '#c084fc',
  inference: '#fb923c',
  hp_tuner: '#2dd4bf',
  rbl: '#f97316',
  rbl_aggregator: '#ef4444',
  postprocessing: '#38bdf8',
  code_exporter: '#34d399',
};
