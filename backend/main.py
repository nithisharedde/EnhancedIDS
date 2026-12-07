import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

try:
    from ids_pipeline import (
        MAX_ROWS, THRESHOLD, Artifacts, IDSInputError, analyze,
        check_model_matches, find_artifacts_dir, parse_csv, preprocess,
        records_to_frame,
    )
except ImportError:
    from .ids_pipeline import (
        MAX_ROWS, THRESHOLD, Artifacts, IDSInputError, analyze,
        check_model_matches, find_artifacts_dir, parse_csv, preprocess,
        records_to_frame,
    )

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_PAGE = ROOT / "frontend" / "index.html"
DB_PATH = ROOT / "ids_users.sqlite3"
MAX_UPLOAD_MB = 25
SESSION_DAYS = 7
PBKDF2_ITERATIONS = 310_000
MAX_CONCURRENT_ANALYSES = int(os.environ.get("IDS_MAX_CONCURRENT", "2"))
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_ANALYSES)
_shap_lock = threading.Lock()


@contextmanager
def _db():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _init_db():
    with _db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_expiry ON sessions(expires_at)")


def _password_hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    ).hex()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _cookie_secure() -> bool:
    return os.environ.get("IDS_COOKIE_SECURE", "0").lower() in {"1", "true", "yes"}


def _set_session(response: JSONResponse, user_id: int):
    token = secrets.token_urlsafe(32)
    expires = int(time.time()) + SESSION_DAYS * 24 * 60 * 60
    with _db() as conn:
        conn.execute(
            "INSERT INTO sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_token_hash(token), user_id, expires),
        )
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (int(time.time()),))
    response.set_cookie(
        "ids_session", token,
        max_age=SESSION_DAYS * 24 * 60 * 60,
        httponly=True,
        secure=_cookie_secure(),
        samesite="lax",
        path="/",
    )


def _clear_session(response: JSONResponse):
    token = None
    response.delete_cookie("ids_session", path="/", httponly=True, samesite="lax",
                           secure=_cookie_secure())
    return token


def _current_user(request: Request):
    token = request.cookies.get("ids_session")
    if not token:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    with _db() as conn:
        row = conn.execute(
            """SELECT users.id, users.name, users.email
               FROM sessions JOIN users ON users.id = sessions.user_id
               WHERE sessions.token_hash = ? AND sessions.expires_at > ?""",
            (_token_hash(token), int(time.time())),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Your session expired. Please log in again.")
    return {"id": row["id"], "name": row["name"], "email": row["email"]}


def _require_user(request: Request):
    return _current_user(request)


def _ready():
    model = getattr(app.state, "model", None)
    art = getattr(app.state, "artifacts", None)
    if model is None or art is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return model, art


def _get_explainer(model, art):
    """Create one reusable local SHAP explainer using real NSL-KDD training rows."""
    with _shap_lock:
        existing = getattr(app.state, "shap_explainer", None)
        if existing is not None:
            return existing

        train_path = ROOT / "KDDTrain+.csv"
        if not train_path.is_file():
            raise HTTPException(
                status_code=503,
                detail="Local SHAP needs KDDTrain+.csv in the project root as its background dataset.",
            )
        names = art.raw_cols + ["label", "difficulty"]
        try:
            train = pd.read_csv(train_path, header=None, names=names, low_memory=False)
            if train.empty:
                raise ValueError("The training CSV contains no rows.")
            background_raw = train.sample(n=min(32, len(train)), random_state=42)[art.raw_cols]
            background = preprocess(background_raw, art)
            explainer = shap.GradientExplainer(model, background)
            app.state.shap_explainer = explainer
            return explainer
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not initialize local SHAP: {exc}") from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_db()
    print("Loading Enhanced IDS artifacts and model...")
    folder = find_artifacts_dir(Path(__file__).resolve().parent)
    app.state.artifacts = Artifacts.load(folder)
    model = tf.keras.models.load_model(str(app.state.artifacts.model_path), compile=False)
    check_model_matches(model, app.state.artifacts)
    app.state.model = model
    app.state.shap_explainer = None
    print(
        f"Enhanced IDS model loaded: {folder.name} / "
        f"{app.state.artifacts.model_path.name} / {len(app.state.artifacts.selected)} features"
    )
    yield
    print("Enhanced IDS backend stopped.")


app = FastAPI(
    title="Enhanced IDS API",
    description="Authenticated API for the Enhanced Intrusion Detection System research prototype.",
    version="2.0.0",
    lifespan=lifespan,
)

_origins = [o.strip() for o in os.environ.get("IDS_ALLOWED_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=60)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    password: str = Field(min_length=1, max_length=128)


class PredictRequest(BaseModel):
    records: list[dict[str, Any]]


class ExplainRequest(BaseModel):
    record: dict[str, Any]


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


@app.post("/auth/register")
def register(payload: RegisterRequest):
    name = payload.name.strip()
    email = payload.email.strip().lower()
    if len(name) < 2:
        raise HTTPException(status_code=422, detail="Please enter a name with at least 2 characters.")
    salt = secrets.token_bytes(16)
    digest = _password_hash(payload.password, salt)
    try:
        with _db() as conn:
            cur = conn.execute(
                "INSERT INTO users(name, email, password_hash, salt, created_at) VALUES (?, ?, ?, ?, ?)",
                (name, email, digest, salt.hex(), int(time.time())),
            )
            user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    response = JSONResponse({"message": "Account created.", "user": {"name": name, "email": email}})
    _set_session(response, user_id)
    return response


@app.post("/auth/login")
def login(payload: LoginRequest):
    email = payload.email.strip().lower()
    with _db() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, salt FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    expected = row["password_hash"]
    actual = _password_hash(payload.password, bytes.fromhex(row["salt"]))
    if not hmac.compare_digest(actual, expected):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    response = JSONResponse({
        "message": "Logged in.",
        "user": {"name": row["name"], "email": row["email"]},
    })
    _set_session(response, row["id"])
    return response


@app.get("/auth/me")
def auth_me(request: Request):
    return {"user": _current_user(request)}


@app.post("/auth/logout")
def logout(request: Request):
    token = request.cookies.get("ids_session")
    if token:
        with _db() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
    response = JSONResponse({"message": "Logged out."})
    _clear_session(response)
    return response


@app.get("/model-info")
def model_info(user=Depends(_require_user)):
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
        "threshold": art.threshold,
        "max_rows_per_request": MAX_ROWS,
        "test_metrics": art.test_metrics,
    }


@app.get("/shap")
def shap_importance(top: int = 10, user=Depends(_require_user)):
    _, art = _ready()
    if art.shap.empty:
        return {"features": []}
    df = art.shap.sort_values("MeanAbsoluteSHAP", ascending=False).head(max(1, min(top, 30)))
    peak = float(df["MeanAbsoluteSHAP"].max()) or 1.0
    return {"features": [
        {"feature": str(r.Feature),
         "importance": round(float(r.MeanAbsoluteSHAP), 6),
         "percent_of_top": round(100.0 * float(r.MeanAbsoluteSHAP) / peak, 1)}
        for r in df.itertuples()
    ]}


def _busy():
    return HTTPException(
        status_code=503,
        detail="The server is busy analysing other files. Please try again in a few seconds.",
    )


def _add_explain_records(result: dict, df: pd.DataFrame, art: Artifacts):
    # Return raw values only for the ten displayed suspicious rows, so the signed-in
    # browser can request an explanation for a selected row without uploading twice.
    result["explain_records"] = [
        {
            "row": int(item["row"]),
            "prediction": item["prediction"],
            "anomaly_probability": item["anomaly_probability"],
            "record": {
                col: (
                    None if pd.isna(df.iloc[int(item["row"]) - 1][col])
                    else (df.iloc[int(item["row"]) - 1][col].item()
                          if isinstance(df.iloc[int(item["row"]) - 1][col], np.generic)
                          else df.iloc[int(item["row"]) - 1][col])
                )
                for col in art.raw_cols
            },
        }
        for item in result["top_suspicious"]
    ]
    return result


@app.post("/predict")
def predict(request: PredictRequest, user=Depends(_require_user)):
    model, art = _ready()
    if not _slots.acquire(blocking=False):
        raise _busy()
    try:
        df = records_to_frame(request.records, art)
        result = analyze(df, model, art, detail_rows=len(df))
        return _add_explain_records(result, df, art)
    except IDSInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        _slots.release()


@app.post("/predict-csv")
def predict_csv(file: UploadFile = File(...), user=Depends(_require_user)):
    model, art = _ready()
    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not _slots.acquire(blocking=False):
        raise _busy()
    try:
        df = parse_csv(data, art)
        result = analyze(df, model, art)
        result = _add_explain_records(result, df, art)
    except IDSInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        _slots.release()
    result["filename"] = file.filename
    return result


@app.post("/explain")
def explain_record(payload: ExplainRequest, user=Depends(_require_user)):
    model, art = _ready()
    try:
        df = records_to_frame([payload.record], art)
        X = preprocess(df, art)
        explainer = _get_explainer(model, art)
        raw_values = explainer.shap_values(X, nsamples=50)
        if isinstance(raw_values, list):
            raw_values = raw_values[0]
        values = np.asarray(raw_values, dtype=np.float64).reshape(-1)
        if len(values) != len(art.selected) or not np.isfinite(values).all():
            raise ValueError("SHAP returned an unexpected contribution array.")
        probability = float(np.asarray(model.predict(X, verbose=0)).reshape(-1)[0])
        order = np.argsort(np.abs(values))[::-1][:15]
        peak = float(np.max(np.abs(values))) or 1.0
        features = [
            {
                "feature": str(art.selected[i]),
                "value": round(float(values[i]), 7),
                "absolute_value": round(float(abs(values[i])), 7),
                "relative_strength": round(float(abs(values[i]) / peak * 100), 1),
                "direction": "toward Anomaly" if values[i] > 0 else "toward Normal" if values[i] < 0 else "neutral",
            }
            for i in order
        ]
        return {
            "prediction": "Anomaly" if probability >= art.threshold else "Normal",
            "anomaly_probability": round(probability, 6),
            "threshold": art.threshold,
            "features": features,
            "explanation_type": "local",
            "note": "Signed SHAP contributions explain this record relative to the training background. Positive values push the model output toward Anomaly; negative values push it toward Normal. They are not causal claims.",
        }
    except IDSInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not calculate this record's SHAP explanation: {exc}") from exc
