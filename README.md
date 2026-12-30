<p align="center">
  <picture>
    <source srcset="./doc/pics/surromod_logo_dark.svg" media="(prefers-color-scheme: dark)">
    <source srcset="./doc/pics/surromod_logo_light.svg" media="(prefers-color-scheme: light)">
    <img src="./doc/pics/surromod_logo_light.jpg" alt="SurroMod Logo" width="1080" />
  </picture>
</p>

# SurroMod — Visual Surrogate Model Builder

Visual workflow builder for surrogate models. Drag-and-drop ML/surrogate pipelines on a canvas — regressors, feature engineering, HP tuning, postprocessing, the Finite Graph v4 GNN for transient 3D flow prediction and a benchmark suite of 19 field-prediction baselines — then execute the full pipeline from raw data to trained model and exports.

I have read many papers where I always learned the most by looking at the visual abstract - I am a strongly visual learning type . I want to create an environment in which one can draw such a visual abstract with nice features such as an agent working on top, replacing costly HP tuning with an agent-based approach using just a few evaluations. Furthermore, I want to develop agent-based surrogate modeling using reliable building blocks.

Built with React / React Flow (frontend) and Python / FastAPI (backend).

## Training and evaluating a graph based transient 3d-field prediction model (learns/predicts deltas from last timestep)

![Finite Graph v4 modelling architecture](./doc/pics/finitegraph_2.png)

![SurroMod canvas with a Finite Graph v4 pipeline and its slice video](./doc/pics/finitegraph_3.png)

## Field-Prediction Benchmarks

Every field model is trained with the same loop, normalisation, split, metrics, validator and slice video as Finite Graph v4, so the results are directly comparable.

| Family | Models |
|---|---|
| Point-wise / physics | DNN, PINN, DeepONet |
| Point clouds | PointNet, Point Transformer v3 |
| Voxel / spectral | CNN 3D (voxel U-Net), FNO 3D, U-FNO 3D, AFNO 3D, GINO |
| Graph networks | GraphSAGE, DGCNN (EdgeConv), GAT, MeshGraphNet, BSMS multiscale GNN |
| Transformers | Transolver, GNOT, Galerkin Transformer, UPT |

Two datasets are supported:

- **Warped-IFW** — transient 3D velocity fields around warped airfoils (`data/warped-ifw/`, 10-step windows). Finite Graph v4 + all baselines.
- **AhmedML** — steady surface pressure and wall shear on Ahmed-body geometry variants (Hugging Face `neashton/ahmedml`), encoded into the same chunk format. Drag (Cd) and lift (Cl) are integrated from the predicted fields and compared against the CFD coefficients and against scalar regressors (Ridge, GP, GradBoost, kNN) on the 9 geometry parameters.

```bash
python scripts/ahmedml_fetch.py scalars                  # AhmedML force coefficients
python scripts/ahmedml_fetch.py surface --runs 1-150     # surface fields → data/ (raw files deleted after conversion)
PYTHONPATH=. python workflows/build_workflows.py         # regenerate the benchmark workflows
```

Connect any number of regressors to a **Benchmark Report** node to get a self-contained HTML report (metrics table, bar charts, validation curves, per-sample errors, slice videos or AhmedML side views, Cd/Cl parity plots). The **Training / Error / Slice Explorer** nodes show the same run summaries interactively in the inspector. Checkpoints are reused when `reuse_checkpoint` is on, and failed runs can be resumed.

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
    App.tsx                              Shell: header (brand, pipeline tabs, toolbar), dialogs, toasts
    store.ts                             Zustand state: tabs, per-tab undo/redo, pipeline run/stop, prefs
    catalog.ts                           Node catalog: categories, palette, defaults, select options, hints
    types.ts                             Shared TypeScript types (node data, run results)
    api.ts                               All backend calls
    styles.css                           Design tokens (dark / light) + component styles
    components/
      Canvas.tsx                         Searchable block sidebar + React Flow canvas
      PipelineNode.tsx                   The single node component (ports, status badge, file drop)
      Inspector.tsx                      Right panel: node settings + last-run results
      inspector/                         Inspector sections: fields, data input, agent tuner, results
      charts/                            Plotly charts (FG training history, HP tuning analytics)
      explorers/                         Training / error / slice explorers for field-model run summaries
      OutputPanel.tsx                    Collapsible, resizable backend log stream
      Icon.tsx                           Inline SVG icon set

  backend/                               Python / FastAPI processing
    server.py                            FastAPI server (endpoints listed in its module docstring)
    pipeline_executor.py                 Topological sort + per-node execution routing (cancellable)
    branch_trainer.py                    Multi-branch / residual pipeline trainer
    code_generator.py                    Standalone train.py generation (MLP / KRR pipelines)
    data_digester/
      scalar_data_digester.py            CSV / HDF5 scalar datasets
      three_d_data_digester.py           3D-field digester; dispatches by `format_mode` (Warped-IFW)
      utils/h5_loader.py                 HDF5 loader
    feature_engineering/
      pca.py / scaler.py / autoencoder.py
      dataset_split.py                   Train/val/test split (scalar rows or 3D-field simulations)
      rbl.py                             Residual-Based Learning node + aggregator
    finite_graph/                        Self-contained Finite Graph v4 subpackage
      core.py                            Chunk discovery, cached features, no-slip BC, train/eval/predict, Stats
      graph_ops.py                       kNN pool + directional neighbour sets
      diagnostics.py                     Per-chunk / horizon / component / wall-band errors, persistence skill
      ahmed.py / ahmed_diagnostics.py    AhmedML chunk encoding, Cd / Cl integration
      run_summary.py                     Per-checkpoint JSON run summaries (read by explorers + reports)
      training_utils.py                  Shared training helpers
      postprocess.py                     Slice-video rendering
      models/finite_graph_v4.py          FiniteGraphModelV4 + inference wrapper
      models/baselines.py                DNN, PINN, PointNet, CNN3D, FNO3D, GraphSAGE, DGCNN, GAT, Transolver
      models/baselines_ext.py            GINO, U-FNO, AFNO, DeepONet, PTv3, GNOT, Galerkin, UPT, MeshGraphNet, BSMS
    predictors/
      model_base.py                      Regressor base class with registry + save/load
      regressors/                        mlp.py, krr.py, finite_graph_v4.py, field_models.py (all baselines)
    analyzers/
      regressor_validator.py             R², RMSE, MAE + true-vs-predicted plots, multi-model comparison
      flow_forecast_v4_validator.py      rel-L2, MAE, MSE on the test chunks
    hp_tuner/agent_based.py              Local-LLM agent HP optimisation
    postprocessing/
      field_slice_video.py               GT / prediction / error slice gif
      benchmark_report.py                HTML benchmark report over any number of regressors
      ahmed_report.py / report_charts.py AhmedML figures, report charts
      explorers.py                       Training / error / slice explorer nodes

workflows/
  001_Warped_Dataset.pkl                 Warped-IFW benchmark: Finite Graph v4 + all baselines + report + explorers
  002_AhmedML_Dataset.pkl                AhmedML benchmark: all baselines + Cd/Cl report + explorers
  003_CNN3D_Long.pkl / 004_FNO3D_Long.pkl  Long single-model runs
  build_workflows.py                     Generator for the benchmark workflows
  Finite-Graph-v4.pkl                    Warped-IFW → Dataset Split → Finite Graph v4 → Validator + Slice Video
  Hp-Tuning-Concrete_dataset_*.pkl       Concrete CSV → Dataset Split → Scaler → MLP → Validator + Agent tuner
  scaler_mlp_*.pkl                       3× Scaler / MLP variants compared in one Regressor Validator
  pickle_loader.py                       CLI helper: print + Excel/CSV-export the contents of a workflow .pkl
scripts/
  installation.py                        Project installation helper
  ahmedml_fetch.py / ahmedml_vtu.py      Download + convert AhmedML (Hugging Face) into chunk files
  test_llm.py                            Local-LLM smoke test
test/
  testsuite.py                           Integration tests (scalar pipelines + LLM)
  test_finite_graph_v4.py                Finite Graph v4 smoke tests (skipped without data/warped-ifw/)
  test_workflows/                        Workflow fixtures used by testsuite.py
```

---

## Building Blocks

| Group | Block | What it does |
|---|---|---|
| Data Input | Scalar Data | CSV / HDF5 table; pick feature and label columns in the inspector |
| | 3D Field | Warped-IFW `.npz` chunks or AhmedML surface / volume cases (`format_mode`) |
| Feature Engineering | Dataset Split | Train / val / holdout split — scalar rows or 3D-field simulations (geometry-stratified) |
| | Scaler | Min-max, standard or log transform |
| | PCA | Linear dimensionality reduction |
| | Autoencoder | Non-linear latent features (PyTorch) |
| | RBL / RBL Aggregator | Residual-based learning: residual targets for a second regressor, then ŷ = z + r |
| Regressors | MLP | Fully connected network (PyTorch) |
| | Kernel Ridge | KRR with RBF / linear / polynomial / sigmoid kernels |
| | Finite Graph v4 | Two-hop directional GNN with temporal encoder for transient 3D velocity fields |
| | Field models | 19 benchmark baselines (see above), same training loop and metrics as Finite Graph v4 |
| HP Tuning | Agent Tuner | Local LLM proposes hyperparameters for a connected regressor, with live analytics |
| Validation | Regressor Validator | R², RMSE, MAE, true-vs-predicted plots; compares several models |
| | Flow Forecast Validator | rel-L2, MAE, MSE of a Finite Graph model on its test chunks |
| Postprocessing | Field Slice Video | Animated ground truth / prediction / error slice, shown in the inspector |
| | Benchmark Report | HTML comparison of all connected regressors (metrics, curves, videos, Cd/Cl) |
| | Training / Error / Slice Explorer | Interactive views of the field-model run summaries |
| Export | Code Exporter | Standalone `train.py` for MLP / KRR pipelines |

---

## UI Features

- **Multi-tab canvas** — independent pipelines side by side, each with its own undo history
- **Searchable block sidebar** — drag a block onto the canvas or click it to add
- **Connection checks** — self-loops, duplicates and cycles are rejected while dragging an edge
- **Inspector** — node settings (basic / advanced), column picker, and the last run's results:
  metrics, validator plots, Finite Graph training history, slice video
- **Run / Stop** — Stop cancels the backend run before its next node and stops running HP tuners
- **Agent HP tuning** — choose parameters and ranges, live analytics, one-click "apply best"
- **Undo / Redo** — Ctrl+Z / Ctrl+Y (or the toolbar), typing in a field counts as one step
- **Copy / Paste** — Ctrl+C / Ctrl+V for selected nodes and their internal edges
- **Output panel** — streaming backend log, resizable
- **Dark / light theme**, global random seed and port labels — remembered between sessions
- **Save / Open** — workflows as `.pkl` files; older workflows are normalised on load

---

## Generating Third-Party License Files

```bash
# Backend
pip-licenses --with-system --with-license-file --output-file THIRD-PARTY-BACKEND.txt

# Frontend
npx license-checker --summary --production > ../../THIRD-PARTY-FRONTEND.txt
```
