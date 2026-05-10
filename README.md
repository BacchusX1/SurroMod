<p align="center">
  <picture>
    <source srcset="./doc/pics/surromod_logo_dark.svg" media="(prefers-color-scheme: dark)">
    <source srcset="./doc/pics/surromod_logo_light.svg" media="(prefers-color-scheme: light)">
    <img src="./doc/pics/surromod_logo_light.jpg" alt="SurroMod Logo" width="1080" />
  </picture>
</p>

# SurroMod — Visual Surrogate Model Builder

Visual workflow builder for surrogate models. Drag-and-drop ML/surrogate pipelines on a canvas — regressors, feature engineering, HP tuning, postprocessing, and the Finite Graph v4 GNN for transient 3D flow prediction — then execute the full pipeline from raw data to trained model and exports.

I have read many papers where I always learned the most by looking at the visual abstract - I am a strongly visual learning type . I want to create an environment in which one can draw such a visual abstract with nice features such as an agent working on top, replacing costly HP tuning with an agent-based approach using just a few evaluations. Furthermore, I want to develop agent-based surrogate modeling using reliable building blocks.

Built with React / React Flow (frontend) and Python / FastAPI (backend).

## Comparing Scaler Methods on MLPs

![SurroMod Interface](./doc/pics/scaler_comparison.png)

## Training and evaluating a graph based transient 3d-field prediction model (learns/predicts deltas from last timestep)

![SurroMod Interface](./doc/pics/finitegraph.png)


## Youtube Video showing Agent based HP Tuning (click on picture below to open)

[![Video-Titel](./doc/pics/agent_based_hp_tuning.png)](https://www.youtube.com/watch?v=hb4ld41qEW0)

## Quick Start

```bash
python launcher.py             # install deps + start dev server
python launcher.py --install   # force reinstall npm dependencies
python launcher.py --build     # production build

pytest test/testsuite.py -v               # scalar pipeline + LLM smoke tests
pytest test/test_finite_graph_v4.py -v    # Finite Graph v4 wiring smoke tests
```

Requires Node.js >= 18 and Python >= 3.10.

---

## Project Layout

```
launcher.py                              Entry point (starts backend + Vite dev server)
src/
  frontend/                              React + TypeScript UI
    App.tsx                              Shell: tab bar, header buttons, settings modal
    store.ts                             Zustand state (tabs, nodes, edges, theme, pipeline, labels toggle)
    types.ts                             Shared TypeScript type definitions
    utils.ts                             Palette items, hyperparameter defaults, category colours
    api.ts                               Backend API calls (upload, save/load workflow, pipeline run)
    styles.css                           Global styles, dark/light theme, node + handle CSS
    components/
      Canvas.tsx                         Sidebar palette + React Flow canvas
      Inspector.tsx                      Right panel: node properties, hyperparams, validator results
      HPTunerAnalytics.tsx               Live iteration chart and best-config display for HP tuning
      OutputPanel.tsx                    Collapsible log/output stream panel
      nodes/
        InputNode.tsx                    Scalar (CSV / HDF5) + 3D Field (general; Warped-IFW today)
        RegressorNode.tsx                MLP, KRR, FiniteGraphV4 + stubs
        ClassifierNode.tsx               RandomForest, SVM, DecisionTree, KNN, GradientBoosting, LR
        FeatureEngineeringNode.tsx       PCA, Scaler, Autoencoder, DatasetSplit, FeatureNormalizer
        ValidatorNode.tsx                Regressor / Classifier / Flow-Forecast-v4 / Relation Seeker
        InferenceNode.tsx                Standard inference
        HPTunerNode.tsx                  Grid Search, Agent Based, Optimiser Based
        RBLNode.tsx                      Residual-Based Learning node
        RBLAggregatorNode.tsx            Aggregates base + residual predictions
        PostProcessingNode.tsx           Field Slice Video (Finite-Graph-v4 prediction visualisation)
        CodeExporterNode.tsx             Generates standalone Python training script

  backend/                               Python / FastAPI processing
    server.py                            FastAPI server — pipeline/run, hp-tuner, export, workflow save/load
    pipeline_executor.py                 Topological sort + per-node execution routing
    branch_trainer.py                    Multi-branch / residual pipeline trainer
    code_generator.py                    Generates standalone Python training scripts from workflow
    data_digester/
      scalar_data_digester.py            CSV / HDF5 scalar datasets
      three_d_data_digester.py           General 3D-field digester; dispatches by `format_mode`
                                         (only Warped-IFW today; new formats plug in here)
      validators.py                      Input data validation helpers
      utils/h5_loader.py                 Shared HDF5 loader
    feature_engineering/
      pca.py                             PCA dimensionality reduction
      scaler.py                          MinMax / Standard / LogTransform scaler
      autoencoder.py                     Deep autoencoder (PyTorch)
      dataset_split.py                   Train/val/test split (scalar mode + 3d_field chunk mode)
      feature_normalizer.py              Per-component or global feature normalisation
      rbl.py                             Residual-Based Learning node + aggregator
    finite_graph/                        Self-contained Finite Graph v4 subpackage
      core.py                            Data loading, FE, no-slip BC, training/eval/predict loops, Stats
      postprocess.py                     Slice-video rendering + model loading
      graph_ops.py                       kNN pool + directional neighbour-set construction (numpy)
      models/finite_graph_v4.py          FiniteGraphModelV4 + inference / submission wrappers
    predictors/
      model_base.py                      Abstract base with registry, factory, lifecycle hooks
      regressors/
        mlp.py                           Multi-layer perceptron (implemented)
        krr.py                           Kernel Ridge Regression (implemented)
        finite_graph_v4.py               Pipeline wrapper around FiniteGraphModelV4 + core.train
        cnn.py / lstm.py / polynomial.py / neural_operator.py / pinn.py  (stubs)
      classifiers/
        random_forest.py / svm.py / decision_tree.py / knn.py / gradient_boosting.py / logistic_regression.py  (stubs)
    analyzers/
      regressor_validator.py             True-vs-predicted plots, R², MAE, RMSE per label
      flow_forecast_v4_validator.py      Recomputes / forwards rel_l2, mae, mse on test_chunks
      classifier_validator.py            Accuracy, confusion matrix (stub)
      relation_seeker.py                 Feature correlation analysis (stub)
    hp_tuner/
      agent_based.py                     LLM agent-based HP optimisation with GPU support (implemented)
      grid_search.py                     Exhaustive grid search (stub)
      optimiser_based.py                 Bayesian / TPE optimisation (stub)
    postprocessing/
      field_slice_video.py               Side-by-side GT / pred / error gif via finite_graph.postprocess
    inference/
      model_inference.py                 Standard model inference (stub)
      batch_inference.py                 Batch inference (stub)

workflows/
  Finite-Graph-v4.pkl                    Warped-IFW → DatasetSplit → FiniteGraphV4 → Validator + Slice Video
  Hp-Tuning-Concrete_dataset_*.pkl       Concrete CSV → TrainTestSplit → Scaler → MLP → Regressor Validator + Agent-based HP tuner
  scaler_mlp_*.pkl                       Scalar regression demo: 3× Scaler / MLP variants compared in one Regressor Validator
  pickle_loader.py                       CLI helper: print + Excel/CSV-export the contents of a workflow .pkl
data/
  warped-ifw/                            Warped-IFW .npz chunks (10-timestep windows per simulation)
  ...                                    Other sample datasets (concrete_data.csv, NYC.csv, …)
scripts/
  installation.py                        Project installation helper
  test_llm.py                            Local-LLM smoke test
  try_gold_reserve_v2.py                 Standalone Finite-Graph-v4 inference / gif renderer
test/
  testsuite.py                          Integration test runner
  test_finite_graph_v4.py                Smoke tests for the new Finite Graph v4 pipeline
  test_workflows/
    KRR_vs_MLP_vs_MLP_and_res_based_*.pkl  KRR vs MLP vs MLP+RBL comparison fixture (used by testsuite.py)
    scaler_mlp_*.pkl                       Multi-model scaler+MLP comparison fixture (used by testsuite.py)
    pickle_loader.py                       Same .pkl inspection helper as in workflows/
```

---

## Implemented Building Blocks

### Data Input
| Node | Status |
|---|---|
| Scalar (CSV / HDF5) | ✅ |
| 3D Field (general, dispatches by `format_mode`) — Warped-IFW | ✅ |
| Time Series | stub |

### Feature Engineering
| Node | Status |
|---|---|
| PCA | ✅ |
| Scaler (MinMax / Standard / LogTransform) | ✅ |
| Autoencoder | ✅ |
| Dataset Split (scalar mode + 3d_field chunk mode, random / stratified) | ✅ |
| Feature Normalizer | ✅ |
| RBL / RBL Aggregator (residual-based learning) | ✅ |
| Geometry Sampler | stub |

### Regressors
| Model | Status |
|---|---|
| MLP | ✅ |
| KRR | ✅ |
| Finite Graph v4 (two-hop directional GNN, temporal Conv1d encoder, gated direction fusion) | ✅ |
| LSTM / CNN / Polynomial / Neural Operator / PINN | stub |

### HP Tuning
| Method | Status |
|---|---|
| Agent Based (LLM-driven, GPU-aware, live analytics) | ✅ |
| Grid Search | stub |
| Optimiser Based (Bayesian / TPE) | stub |

### Postprocessing & Validation
| Node | Status |
|---|---|
| Regressor Validator (R², MAE, RMSE, true-vs-pred plots) | ✅ |
| Flow Forecast v4 Validator (rel_l2, mae, mse on test_chunks) | ✅ |
| Field Slice Video (GT / pred / error gif from a chosen test chunk) | ✅ |
| Classifier Validator / Relation Seeker | stub |

### Inference & Export
| Node | Status |
|---|---|
| Code Exporter (generates standalone `train.py` for scalar pipelines) | ✅ |
| Standard / Batch Inference | stub |

---

## UI Features

- **Multi-tab canvas** — run independent pipelines side by side
- **Drag-and-drop sidebar** — organised sections: Data Input, Feature Engineering, Regressors, Classifiers, HP Tuner, Inference, Postprocessing, Exporters
- **Named multi-port handles** — nodes expose typed input/output ports (e.g. `pos`, `edge_index`, `point_features`); toggle visibility with the **⌗ Labels** button in the header
- **Live HP tuning analytics** — iteration score chart + best config table updated in real time
- **Resizable inspector** — drag the divider to adjust the right-hand property panel
- **Undo / Redo** — Ctrl+Z / Shift+Ctrl+Z across all canvas edits
- **Copy / Paste** — Ctrl+C / Ctrl+V for selected nodes and their internal edges
- **Output log panel** — collapsible streaming log from the backend
- **Dark / Light theme** + global random seed for reproducible training runs
- **Save / Load** — workflows serialised as `.pkl` files

---

## Generating Third-Party License Files

```bash
# Backend
pip-licenses --with-system --with-license-file --output-file THIRD-PARTY-BACKEND.txt

# Frontend
npx license-checker --summary --production > ../../THIRD-PARTY-FRONTEND.txt
```
