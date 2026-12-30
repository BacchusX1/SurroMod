"""
SurroMod Backend Server
=======================
FastAPI-based REST server that exposes pipeline execution and helper
endpoints consumed by the Vite frontend.

Endpoints:
    POST /api/pipeline/run              – start a pipeline run (background job)
    GET  /api/pipeline/poll/{job_id}    – poll a pipeline run
    POST /api/pipeline/cancel/{job_id}  – cancel a pipeline run
    POST /api/pipeline/export           – generate a standalone train.py
    POST /api/upload                    – upload a data file (CSV / HDF5)
    POST /api/data/structure            – introspect a data file
    POST /api/workflow/save             – bundle a workflow as .pkl
    GET  /api/workflow/download/{id}    – download a saved workflow
    POST /api/workflow/load             – restore a workflow from .pkl
    POST /api/hp-tuner/agent/run        – run agent-based HP tuning
    POST /api/hp-tuner/agent/stop       – cancel agent-based HP tuning
    GET  /api/reports/{file}            – serve a rendered report (gif)
    GET  /api/logs/stream               – SSE stream of backend log messages
    GET  /api/health                    – health check
"""

from __future__ import annotations

import asyncio
import logging
import pickle
import re
import shutil
import sys
import threading
import traceback
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, Response
from pydantic import BaseModel

# ── Ensure project root is importable ─────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent.parent  # → SurroMod/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.pipeline_executor import PipelineCancelled, run_pipeline  # noqa: E402

# ── Upload directory ──────────────────────────────────────────────────────

UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

WORKFLOWS_DIR = ROOT / "workflows"
WORKFLOWS_DIR.mkdir(exist_ok=True)

LOGGING_DIR = ROOT / "proj_dir" / "logging"
LOGGING_DIR.mkdir(parents=True, exist_ok=True)
GUI_LOG_FILE = LOGGING_DIR / "gui-output.log"

# ── Log broadcasting infrastructure ──────────────────────────────────────

class _LogBroadcaster(logging.Handler):
    """
    Logging handler that pushes formatted log records into an
    async-safe queue so SSE clients can consume them in real time.
    """

    def __init__(self) -> None:
        super().__init__()
        self._subscribers: list[asyncio.Queue[str]] = []

    def subscribe(self) -> asyncio.Queue[str]:
        """Create and return a new subscriber queue."""
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=500)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[str]) -> None:
        """Remove a subscriber queue."""
        try:
            self._subscribers.remove(q)
        except ValueError:
            pass

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        dead: list[asyncio.Queue[str]] = []
        for q in self._subscribers:
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                # Drop oldest message to make room
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    logging.getLogger(__name__).debug(
                        "SSE log queue full — dropped message for a subscriber."
                    )
            except Exception:
                dead.append(q)
        for q in dead:
            self.unsubscribe(q)

log_broadcaster = _LogBroadcaster()
log_broadcaster.setFormatter(
    logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s  %(message)s")
)

# ── Logging ───────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

# Attach the broadcaster to the root logger so ALL log messages are captured
logging.getLogger().addHandler(log_broadcaster)


def _ensure_gui_file_logger() -> None:
    """Mirror GUI-visible backend logs into a persistent file."""
    root_logger = logging.getLogger()
    for h in root_logger.handlers:
        if isinstance(h, logging.FileHandler):
            try:
                if Path(h.baseFilename).resolve() == GUI_LOG_FILE.resolve():
                    return
            except Exception:
                pass

    fh = logging.FileHandler(GUI_LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"))
    root_logger.addHandler(fh)


_ensure_gui_file_logger()

logger = logging.getLogger(__name__)

# ── Pipeline job registry ────────────────────────────────────────────────
# Long-running pipelines run in a background thread so the HTTP response
# is returned immediately and the browser never times out.

_pipeline_jobs_lock = threading.Lock()
_pipeline_jobs: dict[str, dict] = {}
# Each entry: {"status": "running"|"done"|"error"|"cancelled",
#              "cancel": threading.Event, "result": ..., "error": ...}


_RESUME_FILE = Path(__file__).resolve().parents[2] / "proj_dir" / "resume" / "last_failed_run.pkl"
_resume_state: dict | None = None


def _store_resume_state(state: dict) -> bool:
    """Keep the finished nodes of a failed run (memory + disk, so it survives a reload)."""
    global _resume_state
    if not state.get("outputs"):
        return False
    _resume_state = state
    try:
        import pickle
        _RESUME_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_RESUME_FILE, "wb") as fh:
            pickle.dump(state, fh)
    except Exception as exc:  # unpicklable outputs: memory-only resume
        logger.warning("Could not persist resume state to disk (%s); memory only.", exc)
    return True


def _load_resume_state() -> dict | None:
    global _resume_state
    if _resume_state is None and _RESUME_FILE.exists():
        try:
            import pickle
            with open(_RESUME_FILE, "rb") as fh:
                _resume_state = pickle.load(fh)
        except Exception as exc:
            logger.warning("Could not load resume state: %s", exc)
    return _resume_state


def _clear_resume_state() -> None:
    global _resume_state
    _resume_state = None
    try:
        _RESUME_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def _pipeline_job_run(
    job_id: str, nodes: list, edges: list, seed: int | None, cancel: threading.Event,
    state: dict | None = None,
) -> None:
    """Background worker: run the pipeline and store the result."""
    state = state if state is not None else {}
    try:
        result = run_pipeline(nodes, edges, seed=seed, should_stop=cancel.is_set, state=state)
        update = {"status": "done", "result": result}
        _clear_resume_state()
    except PipelineCancelled:
        logger.info("Pipeline job %s cancelled.", job_id)
        update = {"status": "cancelled"}
        _store_resume_state(state)
    except Exception as exc:
        logger.error("Pipeline job %s error:\n%s", job_id, traceback.format_exc())
        update = {
            "status": "error", "error": f"{type(exc).__name__}: {exc}",
            "resumable": _store_resume_state(state),
        }
    finally:
        _release_gpu_memory()
    with _pipeline_jobs_lock:
        _pipeline_jobs[job_id].update(update)


def _release_gpu_memory() -> None:
    """Return cached CUDA memory after a job so the next run starts clean."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # torch missing or CUDA unusable — nothing to release
        pass


# ── Agent-based tuning cancellation registry ─────────────────────────────

_hp_tuning_stop_lock = threading.Lock()
_hp_tuning_stop_flags: set[str] = set()


def _hp_tuning_job_key(canvas_id: str | None, tuner_node_id: str) -> str:
    return f"{_sanitize_canvas_segment(canvas_id)}::{_sanitize_canvas_segment(tuner_node_id)}"


def _request_hp_tuning_stop(job_key: str) -> None:
    with _hp_tuning_stop_lock:
        _hp_tuning_stop_flags.add(job_key)


def _clear_hp_tuning_stop(job_key: str) -> None:
    with _hp_tuning_stop_lock:
        _hp_tuning_stop_flags.discard(job_key)


def _is_hp_tuning_stop_requested(job_key: str) -> bool:
    with _hp_tuning_stop_lock:
        return job_key in _hp_tuning_stop_flags

# ── App ───────────────────────────────────────────────────────────────────

app = FastAPI(title="SurroMod Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────

class PipelineRequest(BaseModel):
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    seed: int | None = None
    resume: bool = False


class StructureRequest(BaseModel):
    path: str


# ── Helpers ───────────────────────────────────────────────────────────────

def resolve_upload_path(source: str) -> Path:
    """
    Resolve a source string to an actual file path.
    Accepts either an upload ID (uuid-style filename in uploads/) or a raw path.

    Delegates to the canonical implementation in :mod:`src`.
    """
    from src import resolve_upload_path as _resolve
    return _resolve(source)


# ── Routes ────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/pipeline/run")
def pipeline_run(req: PipelineRequest) -> dict[str, Any]:
    """
    Start a pipeline execution in a background thread and return immediately.

    Returns ``{"ok": True, "job_id": "<id>"}`` — poll
    ``GET /api/pipeline/poll/{job_id}`` for the result.
    """
    job_id = uuid.uuid4().hex
    cancel = threading.Event()
    with _pipeline_jobs_lock:
        _pipeline_jobs[job_id] = {"status": "running", "cancel": cancel}

    t = threading.Thread(
        target=_pipeline_job_run,
        args=(job_id, req.nodes, req.edges, req.seed, cancel,
              (_load_resume_state() if req.resume else None)),
        daemon=True,
    )
    t.start()
    logger.info("Pipeline job %s started (background thread)", job_id)
    return {"ok": True, "job_id": job_id}


@app.get("/api/pipeline/poll/{job_id}")
def pipeline_poll(job_id: str) -> dict[str, Any]:
    """
    Poll a running pipeline job.

    Returns one of:
      ``{"status": "running"}``
      ``{"status": "done",  "node_results": {...}, ...}``
      ``{"status": "error", "error": "..."}``
    """
    with _pipeline_jobs_lock:
        job = _pipeline_jobs.get(job_id)

    if job is None:
        return JSONResponse(status_code=404, content={"ok": False, "error": "Job not found"})

    if job["status"] == "running":
        return {"ok": True, "status": "running"}

    # Finished — drop the job to avoid unbounded memory growth.
    with _pipeline_jobs_lock:
        _pipeline_jobs.pop(job_id, None)

    if job["status"] == "error":
        return {"ok": True, "status": "error", "error": job.get("error", "Unknown error"),
                "resumable": bool(job.get("resumable"))}
    if job["status"] == "cancelled":
        return {"ok": True, "status": "cancelled"}
    return {"ok": True, "status": "done", **job.get("result", {})}


@app.post("/api/pipeline/cancel/{job_id}")
def pipeline_cancel(job_id: str) -> dict[str, Any]:
    """Ask a running pipeline to stop before its next node."""
    with _pipeline_jobs_lock:
        job = _pipeline_jobs.get(job_id)
    if job is None:
        return JSONResponse(status_code=404, content={"ok": False, "error": "Job not found"})
    job["cancel"].set()
    logger.info("Pipeline job %s: cancellation requested (stops before next node).", job_id)
    return {"ok": True}


@app.post("/api/data/structure")
def data_structure(req: StructureRequest) -> dict[str, Any]:
    """
    Return the structure of a data file (CSV or HDF5).

    CSV  → ``{"format": "csv", "columns": [...]}``
    HDF5 → ``{"format": "h5", "groups": {...}}``
    """
    try:
        resolved = resolve_upload_path(req.path)
        from src.backend.data_digester import DataDigester

        fmt = DataDigester.detect_format(str(resolved))

        if fmt == "h5":
            from src.backend.data_digester.utils.h5_loader import H5Loader
            struct = H5Loader.read_structure(str(resolved))
        else:
            from src.backend.data_digester.scalar_data_digester import ScalarDataDigester
            struct = ScalarDataDigester.read_structure(str(resolved))

        return {"ok": True, "structure": struct}
    except Exception as exc:
        logger.error("Data structure error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": str(exc)},
        )


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    Accept a file upload (e.g. CSV), store it in the uploads/ directory,
    and return the file ID and detected columns.
    """
    try:
        # Generate a unique filename preserving the original extension
        original = file.filename or "uploaded_file"
        suffix = Path(original).suffix or ".csv"
        file_id = f"{uuid.uuid4().hex}{suffix}"
        dest = UPLOAD_DIR / file_id

        # Stream file to disk
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)

        logger.info("Uploaded file saved: %s → %s", original, dest)

        # Introspect file structure (best-effort)
        structure: dict[str, Any] = {}
        columns: list[str] = []
        try:
            from src.backend.data_digester import DataDigester
            fmt = DataDigester.detect_format(str(dest))
            if fmt == "h5":
                from src.backend.data_digester.utils.h5_loader import H5Loader
                structure = H5Loader.read_structure(str(dest))
            else:
                import pandas as pd
                df = pd.read_csv(dest, nrows=0)
                columns = list(df.columns)
                structure = {"format": "csv", "columns": columns}
        except Exception:
            logger.warning("Could not read structure from uploaded file %s", file_id)

        return {
            "ok": True,
            "fileId": file_id,
            "originalName": original,
            "columns": columns,
            "structure": structure,
        }
    except Exception as exc:
        logger.error("Upload error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": str(exc)},
        )


@app.get("/api/logs/stream")
async def logs_stream():
    """
    Server-Sent Events endpoint that streams backend log messages
    to the frontend output panel in real time.
    """
    sub_queue = log_broadcaster.subscribe()

    async def event_generator():
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(sub_queue.get(), timeout=30.0)
                    # SSE: every line of a multi-line message (e.g. a traceback)
                    # needs its own "data:" prefix, otherwise browsers drop it.
                    data = "\n".join(f"data: {line}" for line in msg.splitlines() or [""])
                    yield f"{data}\n\n"
                except asyncio.TimeoutError:
                    # Send a keep-alive comment to prevent connection timeout
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            log_broadcaster.unsubscribe(sub_queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ── Workflow Save / Load ─────────────────────────────────────────────────

class WorkflowSaveRequest(BaseModel):
    name: str
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]


@app.post("/api/workflow/save")
def workflow_save(req: WorkflowSaveRequest) -> dict[str, Any]:
    """
    Save a workflow (nodes + edges + referenced data files) as a pickle.
    The pickle bundles:
      - nodes, edges (JSON-serialisable dicts)
      - data_files: {fileId: bytes} for every upload referenced by Input nodes
    """
    try:
        # Collect referenced upload files
        data_files: dict[str, bytes] = {}
        for nd in req.nodes:
            nd_data = nd.get("data", nd)
            if nd_data.get("category") == "input":
                source = nd_data.get("source", "")
                if source:
                    fpath = UPLOAD_DIR / source
                    if fpath.exists():
                        data_files[source] = fpath.read_bytes()

        bundle = {
            "name": req.name,
            "nodes": req.nodes,
            "edges": req.edges,
            "data_files": data_files,
        }

        safe_name = "".join(
            c if c.isalnum() or c in "-_ " else "_" for c in req.name
        ).strip() or "workflow"
        file_id = f"{safe_name}_{uuid.uuid4().hex[:8]}.pkl"
        dest = WORKFLOWS_DIR / file_id

        with open(dest, "wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info("Workflow saved: %s → %s", req.name, dest)
        return {"ok": True, "fileId": file_id, "path": str(dest)}
    except Exception as exc:
        logger.error("Workflow save error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": str(exc)},
        )


@app.get("/api/workflow/download/{file_id}")
def workflow_download(file_id: str) -> Response:
    """Download a saved workflow pickle file."""
    fpath = (WORKFLOWS_DIR / file_id).resolve()
    if fpath.parent != WORKFLOWS_DIR.resolve() or not fpath.is_file():
        return Response(content="Not found", status_code=404)
    data = fpath.read_bytes()
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{file_id}"'},
    )


@app.post("/api/workflow/load")
async def workflow_load(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    Load a workflow from an uploaded pickle file.
    Restores referenced data files into uploads/ and returns nodes + edges.
    """
    try:
        raw = await file.read()
        bundle = pickle.loads(raw)

        nodes = bundle.get("nodes", [])
        edges = bundle.get("edges", [])
        name = bundle.get("name", "Loaded Workflow")
        data_files_raw = bundle.get("data_files", {})
        # Tolerate legacy/malformed bundles where data_files was stored as
        # a list (e.g. early v6 saves).  Coerce to dict or empty.
        if isinstance(data_files_raw, dict):
            data_files: dict[str, bytes] = data_files_raw
        elif isinstance(data_files_raw, list) and all(
            isinstance(it, tuple) and len(it) == 2 for it in data_files_raw
        ):
            data_files = dict(data_files_raw)
        else:
            data_files = {}

        # Restore data files to uploads/
        for file_id, content in data_files.items():
            dest = UPLOAD_DIR / file_id
            if not dest.exists():
                dest.write_bytes(content)
                logger.info("Restored data file: %s", file_id)

        logger.info(
            "Workflow loaded: '%s' (%d nodes, %d edges, %d data files)",
            name, len(nodes), len(edges), len(data_files),
        )
        return {"ok": True, "name": name, "nodes": nodes, "edges": edges}
    except Exception as exc:
        logger.error("Workflow load error:\n%s", traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": str(exc)},
        )


# ── Agent-Based HP Tuning ────────────────────────────────────────────────

class HPTunerAgentRunRequest(BaseModel):
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    tuner_node_id: str
    predictor_node_id: str
    canvas_id: str | None = None
    canvas_name: str | None = None
    selected_params: list[dict[str, Any]]
    n_iterations: int = 50
    exploration_rate: float = 0.1
    scoring_metric: str = "r2"
    metric_source: str = "train"
    seed: int | None = None
    data_info: dict[str, Any] | None = None


class HPTunerAgentStopRequest(BaseModel):
    tuner_node_id: str
    canvas_id: str | None = None


def _augment_data_info(raw_info: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Enrich the frontend-provided data_info with actual file statistics
    (number of samples, column dtypes) by reading the uploaded file.
    """
    if raw_info is None:
        return None

    info = dict(raw_info)
    source = info.get("source", "")

    if not source:
        return info

    # Resolve the uploaded file path
    file_path = UPLOAD_DIR / source
    if not file_path.exists():
        # Try as absolute path
        file_path = Path(source)

    if file_path.exists() and file_path.suffix.lower() == ".csv":
        try:
            import pandas as pd

            df = pd.read_csv(file_path)
            info["n_samples"] = len(df)

            # Collect per-column dtype info for the feature + label columns
            feature_names = info.get("feature_names", [])
            label_names = info.get("label_names", [])
            col_dtypes: dict[str, str] = {}
            for col in feature_names + label_names:
                if col in df.columns:
                    dtype = df[col].dtype
                    if pd.api.types.is_integer_dtype(dtype):
                        col_dtypes[col] = "integer"
                    elif pd.api.types.is_float_dtype(dtype):
                        col_dtypes[col] = "float"
                    elif pd.api.types.is_bool_dtype(dtype):
                        col_dtypes[col] = "boolean"
                    else:
                        col_dtypes[col] = "categorical/string"
            info["column_dtypes"] = col_dtypes

            # Compute estimated training samples if holdout_ratio is known
            holdout = info.get("holdout_ratio")
            if holdout is not None:
                info["n_train_samples"] = int(round(len(df) * (1.0 - float(holdout))))
                info["n_holdout_samples"] = len(df) - info["n_train_samples"]

        except Exception as exc:
            logger.warning("Could not read data file for HP tuner info: %s", exc)

    return info


def _sanitize_canvas_segment(value: str | None) -> str:
    raw = (value or "").strip()
    if not raw:
        return "unknown"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    return cleaned[:120] or "unknown"


def _resolve_canvas_logging_dir(canvas_id: str | None, canvas_name: str | None) -> Path:
    """Return the stable per-canvas logging directory under proj_dir/logging."""
    cid = _sanitize_canvas_segment(canvas_id)
    cname = _sanitize_canvas_segment(canvas_name)
    folder = f"{cname}_{cid}" if cname != "unknown" else cid
    out_dir = LOGGING_DIR / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


@app.post("/api/hp-tuner/agent/run")
def hp_tuner_agent_run(req: HPTunerAgentRunRequest) -> dict[str, Any]:
    """
    Run agent-based HP tuning using a local LLM.

    The LLM iteratively suggests hyperparameter configurations,
    each of which is evaluated by running the full pipeline.

    NOTE: This is intentionally a **sync** endpoint.  FastAPI runs it
    in a threadpool worker automatically, which keeps the event loop
    free for SSE / health-check requests.  We must NOT use
    ``asyncio.to_thread`` because the NVIDIA PTX JIT compiler
    (used by llama-cpp CUDA) segfaults when called from Python's
    default ThreadPoolExecutor.
    """
    try:
        from src.backend.hp_tuner.agent_based import AgentBasedTuner

        config_path = Path(__file__).parent / "backend_config.yaml"
        tuner = AgentBasedTuner(config_path=str(config_path))

        canvas_log_dir = _resolve_canvas_logging_dir(req.canvas_id, req.canvas_name)
        prompt_dump_dir = canvas_log_dir / "hp-tuning-prompt"
        prompt_dump_dir.mkdir(parents=True, exist_ok=True)

        # Augment data_info with actual file statistics
        data_info = _augment_data_info(req.data_info)
        job_key = _hp_tuning_job_key(req.canvas_id, req.tuner_node_id)
        _clear_hp_tuning_stop(job_key)

        try:
            result = tuner.run(
                nodes=req.nodes,
                edges=req.edges,
                predictor_node_id=req.predictor_node_id,
                selected_params=req.selected_params,
                n_iterations=req.n_iterations,
                exploration_rate=req.exploration_rate,
                scoring_metric=req.scoring_metric,
                metric_source=req.metric_source,
                seed=req.seed,
                data_info=data_info,
                prompt_dump_dir=str(prompt_dump_dir),
                stop_requested=lambda: _is_hp_tuning_stop_requested(job_key),
            )
        finally:
            _clear_hp_tuning_stop(job_key)

        return {"ok": True, **result}
    except Exception as exc:
        logger.error("HP tuning error:\n%s", traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": str(exc)},
        )


@app.post("/api/hp-tuner/agent/stop")
def hp_tuner_agent_stop(req: HPTunerAgentStopRequest) -> dict[str, Any]:
    """Request cancellation of an active agent-based HP tuning job."""
    job_key = _hp_tuning_job_key(req.canvas_id, req.tuner_node_id)
    _request_hp_tuning_stop(job_key)
    logger.info("HP Tuner: stop requested for job %s", job_key)
    return {"ok": True}


# ── Pipeline Code Export ──────────────────────────────────────────────────

OUTPUTS_DIR = ROOT / "proj_dir" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


class PipelineExportRequest(BaseModel):
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    exporter_node_id: str
    output_filename: str = "train.py"


@app.post("/api/pipeline/export")
def pipeline_export(req: PipelineExportRequest) -> dict[str, Any]:
    """
    Generate a standalone train.py from the current pipeline graph and
    save it to proj_dir/outputs/.
    """
    try:
        from src.backend.code_generator import generate_train_script

        # Sanitise the requested filename
        safe_name = "".join(
            c if c.isalnum() or c in "-_." else "_"
            for c in req.output_filename
        ).strip() or "train.py"
        if not safe_name.endswith(".py"):
            safe_name += ".py"

        script = generate_train_script(
            nodes=req.nodes,
            edges=req.edges,
            exporter_node_id=req.exporter_node_id,
            output_dir="proj_dir/outputs",
        )

        dest = OUTPUTS_DIR / safe_name
        dest.write_text(script, encoding="utf-8")

        logger.info("Pipeline exported to %s", dest)
        return {"ok": True, "output_path": str(dest.relative_to(ROOT))}

    except Exception as exc:
        logger.error("Pipeline export error:\n%s", traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": str(exc)},
        )


# ── Rendered reports ─────────────────────────────────────────────────────

REPORTS_DIR = ROOT / "proj_dir" / "finite_graph_reports"


@app.get("/api/reports/{file_name}")
def report_file(file_name: str) -> Response:
    """Serve a rendered report (e.g. a Field Slice Video gif) by file name."""
    path = (REPORTS_DIR / file_name).resolve()
    if path.parent != REPORTS_DIR.resolve() or not path.is_file():
        return Response(content="Not found", status_code=404)
    media = {".gif": "image/gif", ".html": "text/html; charset=utf-8"}.get(path.suffix, "application/octet-stream")
    return Response(
        content=path.read_bytes(), media_type=media,
        headers={"Cache-Control": "no-cache"},
    )


class FieldSliceVideoRequest(BaseModel):
    digester_hp: dict[str, Any] = {}
    split_hp: dict[str, Any] = {}
    case_index: int = 0
    plane: str = "xz"
    slice_idx: int = 1
    quantity: str = "velocity_magnitude"
    theme: str = "dark"
    layout: str = "row"
    force: bool = False
    model_key: str = ""   # checkpoint prefix, e.g. 'dnn'; '' = newest


@app.post("/api/postprocess/field-slice-video")
def field_slice_video(req: FieldSliceVideoRequest) -> dict[str, Any]:
    """Render a slice video from the newest trained checkpoint — no pipeline run.

    The test chunks are recomputed from the canvas' digester / dataset-split
    settings (the split is deterministic), so after a reload only the saved
    workflow has to be loaded.
    """
    try:
        import torch

        from src.backend.data_digester.three_d_data_digester import ThreeDFieldDigester
        from src.backend.feature_engineering.dataset_split import DatasetSplit
        from src.backend.finite_graph import core as fg_core
        from src.backend.finite_graph import postprocess as fg_pp

        prefix = re.sub(r"[^a-z0-9_]", "", req.model_key.lower()) or "*"
        ckpts = [
            p for p in fg_core.CKPT_DIR.glob(f"{prefix}_seed*.pt")
            if "_ep" not in p.stem
        ]
        if not ckpts:
            return {"ok": False, "error": "No trained Finite Graph v4 checkpoint found — train once first."}
        ckpt = max(ckpts, key=lambda p: p.stat().st_mtime)

        digest = ThreeDFieldDigester({"hyperparams": req.digester_hp}).execute({})
        split_hp = {**req.split_hp, "data_kind": "3d_field", "fit_stats": False}
        split = DatasetSplit(split_hp).execute(digest)
        test_chunks = split["test_chunks"]
        if not test_chunks:
            return {"ok": False, "error": "The dataset split has no test chunks."}

        idx = max(0, min(req.case_index, len(test_chunks) - 1))
        chunk_path = test_chunks[idx].path
        device = "cuda" if torch.cuda.is_available() else "cpu"
        out = fg_pp.render_case_video(
            ckpt.name.split("_seed")[0], chunk_path.stem,
            plane=req.plane, slice_idx=req.slice_idx, quantity=req.quantity,
            device=device, ckpt_path=ckpt, fmt="gif", data_dir=chunk_path.parent,
            theme=req.theme, layout=req.layout, use_cache=not req.force,
        )
        return {
            "ok": True, "video_file": out.name, "case": chunk_path.stem,
            "video_version": int(out.stat().st_mtime),
            "checkpoint": ckpt.name, "n_test_chunks": len(test_chunks),
        }
    except Exception as exc:
        logger.error("Field slice video failed:\n%s", traceback.format_exc())
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        _release_gpu_memory()


@app.get("/api/field-models/summaries")
def field_model_summaries(keys: str = "", slim: bool = False) -> dict[str, Any]:
    """Run summaries (history, metrics, diagnostics) of the newest checkpoint per model key."""
    from src.backend.finite_graph.run_summary import load_run_summary

    out: dict[str, Any] = {}
    for k in [re.sub(r"[^a-z0-9_]", "", k.lower()) for k in keys.split(",") if k.strip()]:
        s = load_run_summary(k)
        if s and slim and s.get("diagnostics"):
            s["diagnostics"] = {a: b for a, b in s["diagnostics"].items() if a != "per_chunk"}
        out[k] = s
    return {"ok": True, "summaries": out}


class SliceFramesRequest(BaseModel):
    digester_hp: dict[str, Any] = {}
    split_hp: dict[str, Any] = {}
    case_index: int = 0
    plane: str = "xz"
    resolution: int = 3
    slice_idx: int = 1
    quantity: str = "velocity_magnitude"
    time_step: int = 4
    theme: str = "dark"
    layout: str = "row"
    model_keys: list[str] = []


@app.post("/api/postprocess/field-slice-frames")
def field_slice_frames(req: SliceFramesRequest) -> dict[str, Any]:
    """One still frame (GT | prediction | error) per model for a chosen test case,
    slice and forecast step. Predictions are cached, so scrubbing is fast."""
    try:
        import base64

        import imageio.v3 as iio
        import torch

        from src.backend.data_digester.three_d_data_digester import ThreeDFieldDigester
        from src.backend.feature_engineering.dataset_split import DatasetSplit
        from src.backend.finite_graph import core as fg_core
        from src.backend.finite_graph import postprocess as fg_pp

        digest = ThreeDFieldDigester({"hyperparams": req.digester_hp}).execute({})
        split = DatasetSplit({**req.split_hp, "data_kind": "3d_field", "fit_stats": False}).execute(digest)
        test_chunks = split["test_chunks"]
        if not test_chunks:
            return {"ok": False, "error": "The dataset split has no test chunks."}
        idx = max(0, min(req.case_index, len(test_chunks) - 1))
        ref = test_chunks[idx]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        res = max(1, min(int(req.resolution), 15))
        frames, errors = [], {}
        for key in [re.sub(r"[^a-z0-9_]", "", k.lower()) for k in req.model_keys]:
            ckpts = [p for p in fg_core.CKPT_DIR.glob(f"{key}_seed*.pt") if "_ep" not in p.stem]
            if not ckpts:
                errors[key] = "no checkpoint"
                continue
            ckpt = max(ckpts, key=lambda p: p.stat().st_mtime)
            try:
                arr = fg_pp.render_case_video(
                    key, ref.path.stem, plane=req.plane, slice_idx=max(0, min(req.slice_idx, res - 1)),
                    resolution=res, quantity=req.quantity, device=device, ckpt_path=ckpt,
                    data_dir=ref.path.parent, theme=req.theme, layout=req.layout,
                    frame_indices=[req.time_step], return_frames=True,
                )[0]
                png = iio.imwrite("<bytes>", arr, extension=".png")
                frames.append({"model_key": key, "png": "data:image/png;base64," + base64.b64encode(png).decode()})
            except Exception as exc:
                errors[key] = f"{type(exc).__name__}: {exc}"
        return {"ok": True, "case": ref.path.stem, "n_test_chunks": len(test_chunks),
                "case_names": [c.path.stem for c in test_chunks], "frames": frames, "errors": errors}
    except Exception as exc:
        logger.error("Field slice frames failed:\n%s", traceback.format_exc())
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        _release_gpu_memory()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
