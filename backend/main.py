import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:                                   # uvicorn main:app          (run from the backend folder)
    from ids_pipeline import (
        MAX_ROWS, THRESHOLD, Artifacts, IDSInputError,
        analyze, check_model_matches, find_artifacts_dir, parse_csv, records_to_frame,
    )
except ImportError:                    # uvicorn backend.main:app  (run from the project folder)
    from .ids_pipeline import (
        MAX_ROWS, THRESHOLD, Artifacts, IDSInputError,
        analyze, check_model_matches, find_artifacts_dir, parse_csv, records_to_frame,
    )

MAX_UPLOAD_MB = 25
FRONTEND_PAGE = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

# Only a few analyses at once, so several friends using the site cannot exhaust memory.
MAX_CONCURRENT_ANALYSES = int(os.environ.get("IDS_MAX_CONCURRENT", "2"))
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_ANALYSES)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading Enhanced IDS artifacts and model...")
    folder = find_artifacts_dir(Path(__file__).resolve().parent)
    app.state.artifacts = Artifacts.load(folder)
    model = tf.keras.models.load_model(str(app.state.artifacts.model_path), compile=False)
    check_model_matches(model, app.state.artifacts)
    app.state.model = model
    print(f"Enhanced IDS model loaded successfully! (folder: {folder.name}, model: {app.state.artifacts.model_path.name}, features: {len(app.state.artifacts.selected)})")
    yield
    print("Enhanced IDS backend stopped.")


app = FastAPI(
    title="Enhanced IDS API",
    description="API for the Enhanced Intrusion Detection System research prototype.",
    version="1.1.0",
    lifespan=lifespan,
)

# CORS. Local default is "*" so a page opened from a file still works.
# When the page is served by this API (the deployed setup) it is same-origin and needs no CORS:
# set IDS_ALLOWED_ORIGINS to an empty value (the Dockerfile does) or to a comma-separated list of sites.
_origins = [o.strip() for o in os.environ.get("IDS_ALLOWED_ORIGINS", "*").split(",") if o.strip()]
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


class PredictRequest(BaseModel):
    records: list[dict[str, Any]]   # each record holds the 41 raw NSL-KDD features


def _ready():
    model = getattr(app.state, "model", None)
    art = getattr(app.state, "artifacts", None)
    if model is None or art is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return model, art


@app.get("/", include_in_schema=False)
def home():
    if FRONTEND_PAGE.is_file():
        return FileResponse(FRONTEND_PAGE, media_type="text/html")
    return {"message": "Enhanced IDS API is running", "docs": "/docs"}


@app.get("/health")
def health():
    model = getattr(app.state, "model", None)
    art = getattr(app.state, "artifacts", None)
    return {
        "status": "healthy" if model is not None and art is not None else "not_ready",
        "model_loaded": model is not None,
        "artifacts_loaded": art is not None,
        "artifacts_folder": art.folder.name if art is not None else None,
        "model_file": art.model_path.name if art is not None else None,
    }


@app.get("/model-info")
def model_info():
    _, art = _ready()
    meta = art.metadata
    return {
        "architecture": "CNN + BiGRU + Attention",
        "dataset": meta.get("dataset", "NSL-KDD"),
        "classes": meta.get("classification", {"0": "Normal", "1": "Anomaly"}),
        "raw_features": len(art.raw_cols),
        "encoded_features": len(art.encoded_cols),
        "selected_features": len(art.selected),
        "input_shape": meta.get("input_shape"),
        "feature_selection": meta.get("feature_selection"),
        "hyperparameter_search": meta.get("hyperparameter_search"),
        "hyperparameters": meta.get("best_hyperparameters"),
        "threshold": THRESHOLD,
        "max_rows_per_request": MAX_ROWS,
        "test_metrics": art.test_metrics,
    }


@app.get("/shap")
def shap_importance(top: int = 10):
    _, art = _ready()
    if art.shap.empty:
        return {"features": []}          # no SHAP file in the artifacts folder; the page keeps its built-in list
    df = art.shap.sort_values("MeanAbsoluteSHAP", ascending=False).head(max(1, min(top, 30)))
    peak = float(df["MeanAbsoluteSHAP"].max()) or 1.0
    return {"features": [
        {"feature": str(r.Feature),
         "importance": round(float(r.MeanAbsoluteSHAP), 6),
         "percent_of_top": round(100.0 * float(r.MeanAbsoluteSHAP) / peak, 1)}
        for r in df.itertuples()
    ]}


def _busy():
    return HTTPException(status_code=503, detail="The server is busy analysing other files. Please try again in a few seconds.")


@app.post("/predict")
def predict(request: PredictRequest):
    """Predict for rows sent as JSON: {"records": [{"duration": 0, "protocol_type": "tcp", ...}]}"""
    model, art = _ready()
    if not _slots.acquire(blocking=False):
        raise _busy()
    try:
        df = records_to_frame(request.records, art)
        return analyze(df, model, art, detail_rows=len(df))
    except IDSInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        _slots.release()


@app.post("/predict-csv")
def predict_csv(file: UploadFile = File(...)):
    """Predict for an uploaded NSL-KDD style CSV (header optional, 41-43 columns)."""
    model, art = _ready()
    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not _slots.acquire(blocking=False):
        raise _busy()
    try:
        df = parse_csv(data, art)
        result = analyze(df, model, art)
    except IDSInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        _slots.release()
    result["filename"] = file.filename
    return result
