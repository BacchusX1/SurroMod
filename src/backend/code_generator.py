"""
Code Generator
==============
Traverses a SurroMod pipeline graph backwards from a CodeExporter node and
emits a standalone ``train.py`` that replicates the pipeline without the GUI.

Supports MLP / sklearn regressors and classifiers: a sequential X/y
transformation chain ending in a fit() call.
"""

from __future__ import annotations

import textwrap
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# Graph utilities
# ─────────────────────────────────────────────────────────────────────────────

def _topo_sort(nodes: list[dict], edges: list[dict]) -> list[str]:
    in_degree: dict[str, int] = {n["id"]: 0 for n in nodes}
    children: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        children[e["source"]].append(e["target"])
        in_degree.setdefault(e["target"], 0)
        in_degree[e["target"]] += 1
    queue = deque(nid for nid, d in in_degree.items() if d == 0)
    order: list[str] = []
    while queue:
        nid = queue.popleft()
        order.append(nid)
        for child in children.get(nid, []):
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)
    return order


def _find_connected_regressor(
    nodes: list[dict], edges: list[dict], exporter_node_id: str
) -> dict | None:
    """Return the regressor/classifier node whose output connects to the exporter."""
    src_ids = {e["source"] for e in edges if e["target"] == exporter_node_id}
    node_map = {n["id"]: n for n in nodes}
    for sid in src_ids:
        nd = node_map.get(sid)
        if nd and nd.get("data", {}).get("category") in ("regressor", "classifier"):
            return nd
    return None


def _collect_upstream(all_nodes: list[dict], all_edges: list[dict], start_id: str) -> list[dict]:
    """BFS backwards from start_id; returns all ancestor nodes including start."""
    parents: dict[str, list[str]] = defaultdict(list)
    for e in all_edges:
        parents[e["target"]].append(e["source"])
    node_map = {n["id"]: n for n in all_nodes}
    visited: set[str] = set()
    queue: deque[str] = deque([start_id])
    result: list[dict] = []
    while queue:
        nid = queue.popleft()
        if nid in visited:
            continue
        visited.add(nid)
        if nid in node_map:
            result.append(node_map[nid])
        for p in parents.get(nid, []):
            if p not in visited:
                queue.append(p)
    return result


def _node_data(node: dict) -> dict:
    return node.get("data", node)


def _hp(node_data: dict) -> dict:
    return node_data.get("hyperparams", {})



# ─────────────────────────────────────────────────────────────────────────────
# Classic (MLP / sklearn) code generators  —  largely unchanged, improved
# ─────────────────────────────────────────────────────────────────────────────

def _upload_path(source: str) -> str:
    if not source:
        return "<PATH_TO_DATA_FILE>"
    if len(source.replace("-", "")) == 32 or (len(source) > 30 and "." in source and "/" not in source):
        return f"uploads/{source}"
    return source


def _gen_input(nd_data: dict, var: str) -> str:
    kind     = nd_data.get("inputKind", "scalar")
    source   = nd_data.get("source", "")
    features = nd_data.get("features", [])
    labels   = nd_data.get("labels", [])
    filepath = _upload_path(source)
    fname    = nd_data.get("fileName", source)

    if kind == "scalar":
        return (
            f"# ── Input: {nd_data.get('label', 'Scalar Data')} ──\n"
            f"import pandas as pd\n"
            f"_df_{var} = pd.read_csv(r\"{filepath}\")\n"
            f"{var}_X = _df_{var}[{repr(features)}].values.astype(float)\n"
            f"{var}_y = _df_{var}[{repr(labels)}].values.astype(float)\n"
            f"{var}_feature_names = {repr(features)}\n"
            f"{var}_label_names   = {repr(labels)}\n"
        )

    return (
        f"# ── Input: {nd_data.get('label', kind)} ──\n"
        f"# TODO: load {kind} data from r\"{filepath}\"\n"
        f"{var}_X = None\n"
        f"{var}_y = None\n"
    )


def _gen_feature_engineering(nd_data: dict, var: str, up_var: str) -> str:
    method = nd_data.get("method", "")
    hp     = _hp(nd_data)

    if method == "Scaler":
        mode = hp.get("method", "MinMax")
        if mode == "Standard":
            return (
                f"# ── FE: StandardScaler ──\n"
                f"from sklearn.preprocessing import StandardScaler\n"
                f"_{var}_sc = StandardScaler()\n"
                f"{var}_X = _{var}_sc.fit_transform({up_var}_X)\n"
                f"{var}_y = {up_var}_y\n"
                f"{var}_feature_names = {up_var}_feature_names\n"
                f"{var}_label_names   = {up_var}_label_names\n"
            )
        if mode == "LogTransform":
            return (
                f"# ── FE: Log Transform ──\n"
                f"import numpy as np\n"
                f"{var}_X = np.log1p({up_var}_X)\n"
                f"{var}_y = {up_var}_y\n"
                f"{var}_feature_names = {up_var}_feature_names\n"
                f"{var}_label_names   = {up_var}_label_names\n"
            )
        return (
            f"# ── FE: MinMaxScaler ──\n"
            f"from sklearn.preprocessing import MinMaxScaler\n"
            f"_{var}_sc = MinMaxScaler()\n"
            f"{var}_X = _{var}_sc.fit_transform({up_var}_X)\n"
            f"{var}_y = {up_var}_y\n"
            f"{var}_feature_names = {up_var}_feature_names\n"
            f"{var}_label_names   = {up_var}_label_names\n"
        )

    if method == "PCA":
        n = hp.get("n_components", 2)
        return (
            f"# ── FE: PCA (n={n}) ──\n"
            f"from sklearn.decomposition import PCA\n"
            f"_{var}_pca = PCA(n_components={n}, whiten={hp.get('whiten', False)})\n"
            f"{var}_X = _{var}_pca.fit_transform({up_var}_X)\n"
            f"{var}_y = {up_var}_y\n"
            f"{var}_feature_names = [f'PC{{i+1}}' for i in range({n})]\n"
            f"{var}_label_names   = {up_var}_label_names\n"
        )

    if method == "DatasetSplit":
        tr = hp.get("train_ratio", 0.7)
        vr = hp.get("val_ratio", 0.15)
        te = hp.get("test_ratio", 0.15)
        seed = hp.get("random_seed", 42)
        shuf = hp.get("shuffle", True)
        te_frac  = round(1.0 - tr, 4)
        val_frac = round(vr / (vr + te), 4) if (vr + te) > 0 else 0.5
        return (
            f"# ── FE: DatasetSplit (train={tr}, val={vr}, test={te}) ──\n"
            f"from sklearn.model_selection import train_test_split\n"
            f"{var}_X_tr, {var}_X_tmp, {var}_y_tr, {var}_y_tmp = train_test_split(\n"
            f"    {up_var}_X, {up_var}_y, test_size={te_frac}, random_state={seed}, shuffle={shuf})\n"
            f"{var}_X_val, {var}_X_te, {var}_y_val, {var}_y_te = train_test_split(\n"
            f"    {var}_X_tmp, {var}_y_tmp, test_size={val_frac}, random_state={seed}, shuffle={shuf})\n"
            f"{var}_X = {var}_X_tr\n"
            f"{var}_y = {var}_y_tr\n"
            f"{var}_feature_names = {up_var}_feature_names\n"
            f"{var}_label_names   = {up_var}_label_names\n"
        )

    if method == "FeatureNormalizer":
        mode = hp.get("normalizer_mode", hp.get("mode", "standard"))
        cls_map = {"standard": "StandardScaler", "minmax": "MinMaxScaler"}
        cls = cls_map.get(mode, "StandardScaler")
        imp = "from sklearn.preprocessing import " + cls
        return (
            f"# ── FE: FeatureNormalizer ({mode}) ──\n"
            f"{imp}\n"
            f"_{var}_norm = {cls}()\n"
            f"{var}_X = _{var}_norm.fit_transform({up_var}_X)\n"
            f"{var}_y = {up_var}_y\n"
            f"{var}_feature_names = {up_var}_feature_names\n"
            f"{var}_label_names   = {up_var}_label_names\n"
        )

    if method == "Autoencoder":
        latent  = hp.get("latent_dim", 16)
        hidden  = hp.get("hidden_layers", 2)
        neurons = hp.get("neurons_per_layer", 64)
        lr      = hp.get("learning_rate", 0.001)
        epochs  = hp.get("epochs", 100)
        batch   = hp.get("batch_size", 32)
        return (
            f"# ── FE: Autoencoder (latent={latent}) ──\n"
            f"import torch, torch.nn as _nn\n"
            f"from torch.utils.data import DataLoader, TensorDataset\n"
            f"class _AE_{var}(_nn.Module):\n"
            f"    def __init__(self, in_d, ld):\n"
            f"        super().__init__()\n"
            f"        hs = [{neurons}]*{hidden}\n"
            f"        enc = []; d = in_d\n"
            f"        for h in hs: enc += [_nn.Linear(d,h), _nn.ReLU()]; d=h\n"
            f"        enc.append(_nn.Linear(d, ld))\n"
            f"        self.encoder = _nn.Sequential(*enc)\n"
            f"        dec = []; d = ld\n"
            f"        for h in reversed(hs): dec += [_nn.Linear(d,h), _nn.ReLU()]; d=h\n"
            f"        dec.append(_nn.Linear(d, in_d))\n"
            f"        self.decoder = _nn.Sequential(*dec)\n"
            f"    def forward(self, x): return self.decoder(self.encoder(x))\n"
            f"import numpy as np\n"
            f"_{var}_t  = torch.tensor({up_var}_X, dtype=torch.float32)\n"
            f"_{var}_ae = _AE_{var}(_{var}_t.shape[1], {latent})\n"
            f"_{var}_opt = torch.optim.Adam(_{var}_ae.parameters(), lr={lr})\n"
            f"for _ep in range({epochs}):\n"
            f"    for (_b,) in DataLoader(TensorDataset(_{var}_t), batch_size={batch}, shuffle=True):\n"
            f"        _{var}_opt.zero_grad()\n"
            f"        _nn.MSELoss()(_{var}_ae(_b), _b).backward()\n"
            f"        _{var}_opt.step()\n"
            f"_{var}_ae.eval()\n"
            f"with torch.no_grad():\n"
            f"    {var}_X = _{var}_ae.encoder(_{var}_t).numpy()\n"
            f"{var}_y = {up_var}_y\n"
            f"{var}_feature_names = [f'AE{{i}}' for i in range({latent})]\n"
            f"{var}_label_names   = {up_var}_label_names\n"
        )

    # generic fallback
    return (
        f"# ── FE: {method} (pass-through – TODO implement) ──\n"
        f"{var}_X = {up_var}_X\n"
        f"{var}_y = {up_var}_y\n"
        f"{var}_feature_names = {up_var}_feature_names\n"
        f"{var}_label_names   = {up_var}_label_names\n"
    )


def _gen_regressor(nd_data: dict, var: str, up_var: str) -> str:
    model = nd_data.get("model", "MLP")
    hp    = _hp(nd_data)

    if model == "MLP":
        hidden  = int(hp.get("hidden_layers", 3))
        neurons = int(hp.get("neurons_per_layer", 64))
        act     = str(hp.get("activation", "ReLU"))
        lr      = float(hp.get("learning_rate", 0.001))
        epochs  = int(hp.get("epochs", 100))
        batch   = int(hp.get("batch_size", 32))
        drop    = float(hp.get("dropout", 0.0))
        act_map = {"ReLU": "nn.ReLU()", "Tanh": "nn.Tanh()", "Sigmoid": "nn.Sigmoid()",
                   "GELU": "nn.GELU()", "LeakyReLU": "nn.LeakyReLU()"}
        act_str = act_map.get(act, "nn.ReLU()")
        return (
            f"# ── Regressor: MLP ──\n"
            f"import torch, torch.nn as nn\n"
            f"from torch.utils.data import DataLoader, TensorDataset\n"
            f"import numpy as np\n"
            f"_{var}_in = {up_var}_X.shape[1]\n"
            f"_{var}_out = {up_var}_y.shape[1] if {up_var}_y.ndim > 1 else 1\n"
            f"_{var}_layers = []\n"
            f"_{var}_d = _{var}_in\n"
            f"for _ in range({hidden}):\n"
            f"    _{var}_layers += [nn.Linear(_{var}_d, {neurons}), {act_str}]\n"
            f"    if {drop} > 0: _{var}_layers.append(nn.Dropout({drop}))\n"
            f"    _{var}_d = {neurons}\n"
            f"_{var}_layers.append(nn.Linear(_{var}_d, _{var}_out))\n"
            f"{var}_model = nn.Sequential(*_{var}_layers)\n"
            f"_{var}_opt  = torch.optim.Adam({var}_model.parameters(), lr={lr})\n"
            f"_{var}_crit = nn.MSELoss()\n"
            f"_{var}_Xt = torch.tensor({up_var}_X, dtype=torch.float32)\n"
            f"_{var}_yt = torch.tensor({up_var}_y.reshape(-1,1) if {up_var}_y.ndim==1 else {up_var}_y, dtype=torch.float32)\n"
            f"_{var}_dl = DataLoader(TensorDataset(_{var}_Xt, _{var}_yt), batch_size={batch}, shuffle=True)\n"
            f"for _ep in range({epochs}):\n"
            f"    for _xb, _yb in _{var}_dl:\n"
            f"        _{var}_opt.zero_grad()\n"
            f"        _{var}_crit({var}_model(_xb), _yb).backward()\n"
            f"        _{var}_opt.step()\n"
            f"print(f\"MLP training complete  (epochs={epochs})\")\n"
        )

    sklearn_map = {
        "KRR":           ("from sklearn.kernel_ridge import KernelRidge",
                          lambda h: f"KernelRidge(alpha={h.get('alpha',1.0)}, kernel='{h.get('kernel','rbf')}')"),
        "Polynomial":    ("from sklearn.linear_model import Ridge\nfrom sklearn.preprocessing import PolynomialFeatures\nfrom sklearn.pipeline import Pipeline",
                          lambda h: f"Pipeline([('poly', PolynomialFeatures({h.get('degree',2)})), ('ridge', Ridge({h.get('alpha',1.0)}))])"),
        "RandomForest":  ("from sklearn.ensemble import RandomForestRegressor",
                          lambda h: f"RandomForestRegressor(n_estimators={h.get('n_estimators',100)}, max_depth={h.get('max_depth',None)}, random_state=42)"),
        "GradientBoosting": ("from sklearn.ensemble import GradientBoostingRegressor",
                             lambda h: f"GradientBoostingRegressor(n_estimators={h.get('n_estimators',100)}, learning_rate={h.get('learning_rate',0.1)}, max_depth={h.get('max_depth',3)})"),
        "SVR":           ("from sklearn.svm import SVR",
                          lambda h: f"SVR(C={h.get('C',1.0)}, kernel='{h.get('kernel','rbf')}')"),
    }
    if model in sklearn_map:
        imp, builder = sklearn_map[model]
        return (
            f"# ── Regressor: {model} ──\n"
            f"import numpy as np\n"
            f"{imp}\n"
            f"{var}_model = {builder(hp)}\n"
            f"_{var}_yf = {up_var}_y.ravel() if {up_var}_y.ndim > 1 and {up_var}_y.shape[1]==1 else {up_var}_y\n"
            f"{var}_model.fit({up_var}_X, _{var}_yf)\n"
            f"print(f\"{model} fitting complete\")\n"
        )

    return (
        f"# ── Regressor: {model} (TODO) ──\n"
        f"{var}_model = None  # implement {model}\n"
    )


def _gen_classifier(nd_data: dict, var: str, up_var: str) -> str:
    model = nd_data.get("model", "")
    hp    = _hp(nd_data)
    sklearn_map = {
        "RandomForest":     ("from sklearn.ensemble import RandomForestClassifier",
                             lambda h: f"RandomForestClassifier(n_estimators={h.get('n_estimators',100)}, max_depth={h.get('max_depth',None)}, random_state=42)"),
        "KNN":              ("from sklearn.neighbors import KNeighborsClassifier",
                             lambda h: f"KNeighborsClassifier(n_neighbors={h.get('n_neighbors',5)})"),
        "GradientBoosting": ("from sklearn.ensemble import GradientBoostingClassifier",
                             lambda h: f"GradientBoostingClassifier(n_estimators={h.get('n_estimators',100)}, learning_rate={h.get('learning_rate',0.1)}, max_depth={h.get('max_depth',3)})"),
        "LogisticRegression": ("from sklearn.linear_model import LogisticRegression",
                               lambda h: f"LogisticRegression(C={h.get('C',1.0)}, max_iter=1000)"),
    }
    if model in sklearn_map:
        imp, builder = sklearn_map[model]
        return (
            f"# ── Classifier: {model} ──\n"
            f"import numpy as np\n"
            f"{imp}\n"
            f"{var}_model = {builder(hp)}\n"
            f"{var}_model.fit({up_var}_X, {up_var}_y.ravel())\n"
            f"print(f\"{model} fitting complete\")\n"
        )
    return f"# ── Classifier: {model} (TODO) ──\n{var}_model = None\n"


def _gen_save(var: str, label: str, output_dir: str) -> str:
    return (
        f"# ── Save: {label} ──\n"
        f"import pickle\n"
        f"from pathlib import Path\n"
        f"Path(\"{output_dir}\").mkdir(parents=True, exist_ok=True)\n"
        f"with open(\"{output_dir}/{var}_model.pkl\", \"wb\") as _f:\n"
        f"    pickle.dump({var}_model, _f, protocol=pickle.HIGHEST_PROTOCOL)\n"
        f"print(f\"Model '{label}' saved to {output_dir}/{var}_model.pkl\")\n"
    )


def _generate_classic_script(
    subgraph_nodes: list[dict],
    all_edges: list[dict],
    exporter_node_id: str,
    output_dir: str,
) -> str:
    """Generate a sequential X/y training script for classic pipelines."""
    active_nodes = [n for n in subgraph_nodes if n["id"] != exporter_node_id]
    active_edges = [
        e for e in all_edges
        if e["source"] != exporter_node_id and e["target"] != exporter_node_id
    ]
    order     = _topo_sort(active_nodes, active_edges)
    node_map  = {n["id"]: _node_data(n) for n in active_nodes}
    upstream: dict[str, list[str]] = defaultdict(list)
    for e in active_edges:
        upstream[e["target"]].append(e["source"])
    node_var  = {nid: f"n{i}" for i, nid in enumerate(order)}

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = [
        "#!/usr/bin/env python3",
        '"""',
        "train.py  —  Generated by SurroMod",
        f"Generated : {timestamp}",
        "",
        "Standalone script  —  no SurroMod installation required.",
        "Dependencies:  pip install numpy pandas scikit-learn torch",
        '"""',
        "",
        "import numpy as np",
        "import pandas as pd",
        "",
    ]

    model_nodes: list[str] = []

    for nid in order:
        data    = node_map.get(nid, {})
        cat     = data.get("category", "")
        var     = node_var[nid]
        up_ids  = upstream.get(nid, [])
        up_var  = node_var[up_ids[0]] if up_ids else ""

        if cat == "input":
            lines.append(_gen_input(data, var))
        elif cat == "feature_engineering":
            if up_var:
                lines.append(_gen_feature_engineering(data, var, up_var))
            else:
                lines.append(f"# FE node '{data.get('label')}' has no upstream – skipped\n")
        elif cat == "regressor":
            if up_var:
                lines.append(_gen_regressor(data, var, up_var))
                model_nodes.append(nid)
        elif cat == "classifier":
            if up_var:
                lines.append(_gen_classifier(data, var, up_var))
                model_nodes.append(nid)
        elif cat in ("validator", "inference", "postprocessing", "hp_tuner",
                     "code_exporter"):
            pass  # not exported
        else:
            lines.append(f"# Node '{data.get('label', cat)}' ({cat}) – skipped\n")

    if model_nodes:
        lines.append("# ─── Save trained models ──────────────────────────────────────────────\n")
        for nid in model_nodes:
            data = node_map[nid]
            lines.append(_gen_save(node_var[nid], data.get("label", node_var[nid]), output_dir))
    else:
        lines.append("# No trainable model nodes found in pipeline.\n")

    lines.append("print(\"\\nTraining complete!\")\n")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def generate_train_script(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    exporter_node_id: str,
    output_dir: str = "outputs",
) -> str:
    """
    Generate a standalone train.py from the pipeline graph.

    Parameters
    ----------
    nodes            : serialised node dicts from the frontend store.
    edges            : serialised edge dicts.
    exporter_node_id : ID of the CodeExporter node.
    output_dir       : directory where model artefacts will be saved.

    Returns
    -------
    str : the generated Python source code.
    """
    reg_node = _find_connected_regressor(nodes, edges, exporter_node_id)
    if reg_node is None:
        return _generate_classic_script(nodes, edges, exporter_node_id, output_dir)

    subgraph = _collect_upstream(nodes, edges, reg_node["id"])
    return _generate_classic_script(
        subgraph + [{"id": exporter_node_id, "data": {"category": "code_exporter"}}],
        edges,
        exporter_node_id,
        output_dir,
    )
