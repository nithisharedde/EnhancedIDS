"""
Data pipeline for the Enhanced IDS backend.

Everything here is plain pandas / numpy / scikit-learn, so it can be tested without TensorFlow.
It reproduces, step by step, the preprocessing used in the training notebook:

    (improved model: raw 41 columns -> log1p on 7 heavy-tailed columns -> one-hot -> StandardScaler -> selected features)
    (original model, below:) raw 41 columns -> median-fill numerics -> one-hot encode (service/protocol/flag)
    -> mean-range normalisation (training statistics) -> keep the 54 MVO-selected features
    -> reshape to (rows, 54, 1)
"""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

THRESHOLD = 0.5            # the threshold used for the saved test metrics
MAX_ROWS = 50_000          # safety limit per request
KNOWN_MODEL_FILES = ["final_cnn_bigru_attention_alo.keras", "final_ids_model.keras"]
IMPROVED_FILE = "ids_preprocessor.joblib"   # written by Improved_IDS_Pipeline.ipynb (log1p + StandardScaler + threshold)


class IDSInputError(ValueError):
    """The uploaded data cannot be analysed (bad columns, empty file, too many rows...)."""


# --------------------------------------------------------------------------- artifacts
def find_model_file(folder: Path):
    """The .keras model inside an artifacts folder (known names first, otherwise the only .keras file)."""
    for name in KNOWN_MODEL_FILES:
        if (folder / name).exists():
            return folder / name
    found = sorted(folder.glob("*.keras")) if folder.is_dir() else []
    return found[0] if found else None


def find_artifacts_dir(start: Path) -> Path:
    """Locate the artifacts folder. The folder name comes from the IDS_ARTIFACTS environment variable
    (default: 'artifacts'), so a candidate model can be tried without touching the working one:
        Windows:  set IDS_ARTIFACTS=artifacts_v2        Mac/Linux:  export IDS_ARTIFACTS=artifacts_v2
    The folder is searched next to main.py, one level up, and in the working directory."""
    name = os.environ.get("IDS_ARTIFACTS", "artifacts")
    if Path(name).is_absolute():
        candidates = [Path(name)]
    else:
        candidates = [start / name, start.parent / name, Path.cwd() / name, Path.cwd().parent / name]
    for folder in candidates:
        if find_model_file(folder) is not None:
            return folder
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find a .keras model in a folder named '{name}'. Looked in:\n  {tried}")


# Built-in knowledge of the NSL-KDD layout, used when an artifacts folder only has the minimal files
# produced by the teammate's notebooks (encoder.pkl, train_mean.npy, train_range.npy, selected_feature_indices.npy).
RAW_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]
CAT_COLUMNS = ["protocol_type", "service", "flag"]
MINIMAL_FILES = ["encoder.pkl", "train_mean.npy", "train_range.npy", "selected_feature_indices.npy"]
FULL_FILES = [f"{n}.joblib" for n in (
    "onehot_encoder", "numeric_medians", "train_means", "train_ranges", "selected_features",
    "raw_feature_columns", "categorical_columns", "numeric_columns", "encoded_feature_columns")]

# Used only if test_metrics.json is absent: the saved results of the CNN-BiGRU-Attention-ALO notebook
# (confusion matrix [[9017, 693], [3287, 9546]] on KDDTest+).
FALLBACK_TEST_METRICS = {"accuracy": 0.8234, "precision": 0.9323, "recall": 0.7439, "f1_score": 0.8275,
                         "note": "built-in values from the training notebook (test_metrics.json not found)"}


def _read_json(path: Path, default: dict) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    except Exception:
        return default


@dataclass
class Artifacts:
    folder: Path
    model_path: Path
    encoder: Any
    medians: pd.Series
    means: pd.Series
    ranges: pd.Series
    selected: list
    raw_cols: list
    cat_cols: list
    num_cols: list
    encoded_cols: list
    metadata: dict
    test_metrics: dict
    shap: pd.DataFrame
    layout: str = "full"
    threshold: float = THRESHOLD     # decision threshold (the improved notebook saves its own)
    scaler: Any = None               # fitted StandardScaler (improved layout only)
    log_cols: list = None            # columns that get log1p (improved layout only)

    @classmethod
    def load(cls, folder: Path) -> "Artifacts":
        folder = Path(folder)
        if (folder / IMPROVED_FILE).exists():          # the Improved_IDS_Pipeline.ipynb model
            return cls._load_improved(folder)
        missing_min = [f for f in MINIMAL_FILES if not (folder / f).exists()]
        missing_full = [f for f in FULL_FILES if not (folder / f).exists()]
        # The teammate's files are preferred: they belong to the CNN-BiGRU-Attention-ALO model.
        if not missing_min:
            return cls._load_minimal(folder)
        if not missing_full:
            return cls._load_full(folder)
        raise FileNotFoundError(
            f"The artifacts folder is incomplete: {folder}\n"
            f"  For your friend's model it needs: {', '.join(MINIMAL_FILES)} and the .keras model.\n"
            f"  Missing from that set: {', '.join(missing_min) or 'nothing'}\n"
            f"  (The alternative full .joblib set is also incomplete; missing: {', '.join(missing_full[:4])}"
            f"{' ...' if len(missing_full) > 4 else ''})")

    @staticmethod
    def _optional_parts(folder: Path, selected: list, fallback_metrics: dict):
        """metadata.json, test_metrics.json and the SHAP csv are display-only. They are used only when
        metadata.json confirms they belong to THIS model (same number of selected features); otherwise
        leftovers from a different model could show wrong numbers on the page."""
        default_meta = {
            "dataset": "NSL-KDD", "classification": {"0": "Normal", "1": "Anomaly"},
            "selected_features_count": len(selected), "input_shape": [len(selected), 1],
            "feature_selection": "MVO", "hyperparameter_search": "ALO"}
        meta = _read_json(folder / "metadata.json", None)
        shape = (meta or {}).get("input_shape") or [None]
        trusted = meta is not None and (meta.get("selected_features_count") == len(selected) or shape[0] == len(selected))
        if not trusted:
            return default_meta, dict(fallback_metrics), pd.DataFrame(columns=["Feature", "MeanAbsoluteSHAP"])
        metrics = _read_json(folder / "test_metrics.json", fallback_metrics)
        shap_file = folder / "shap_feature_importance.csv"
        try:
            shap = pd.read_csv(shap_file) if shap_file.exists() else pd.DataFrame()
            if "Importance" in shap.columns and "MeanAbsoluteSHAP" not in shap.columns:
                shap = shap.rename(columns={"Importance": "MeanAbsoluteSHAP"})
            if not {"Feature", "MeanAbsoluteSHAP"} <= set(shap.columns):
                shap = pd.DataFrame(columns=["Feature", "MeanAbsoluteSHAP"])
        except Exception:
            shap = pd.DataFrame(columns=["Feature", "MeanAbsoluteSHAP"])
        return meta, metrics, shap

    @classmethod
    def _load_full(cls, folder: Path) -> "Artifacts":
        j = lambda name: joblib.load(folder / f"{name}.joblib")
        selected = list(j("selected_features"))
        metadata, metrics, shap = cls._optional_parts(folder, selected, {})
        art = cls(folder=folder, model_path=find_model_file(folder), encoder=j("onehot_encoder"),
                  medians=j("numeric_medians"), means=j("train_means"), ranges=j("train_ranges"),
                  selected=selected, raw_cols=list(j("raw_feature_columns")), cat_cols=list(j("categorical_columns")),
                  num_cols=list(j("numeric_columns")), encoded_cols=list(j("encoded_feature_columns")),
                  metadata=metadata, test_metrics=metrics, shap=shap, layout="full")
        art._check()
        return art

    @classmethod
    def _load_improved(cls, folder: Path) -> "Artifacts":
        p = joblib.load(folder / IMPROVED_FILE)
        num_cols, cat_cols = list(p["num"]), list(p["cat"])
        encoded_cols = list(p["feature_names"])
        selected = [encoded_cols[int(i)] for i in p["FEATS"]]
        scaler = p["sc"]
        # missing numeric values are filled with the training mean (already in log space for log columns)
        medians = pd.Series(np.asarray(scaler.mean_, dtype="float64")[:len(num_cols)], index=num_cols)
        metadata, _, shap = cls._optional_parts(folder, selected, {})
        metadata = dict(metadata)
        metadata["feature_selection"] = "none (all features)" if len(selected) == len(encoded_cols) else "MVO"
        metadata["hyperparameter_search"] = "ALO"
        metadata["best_hyperparameters"] = _read_json(folder / "alo_best_hp.json", None)
        metrics = _read_json(folder / "test_metrics.json", {"note": "test_metrics.json not found in the artifacts folder"})
        # the improved model must be used with ITS preprocessing, so prefer its own file name
        # even if an older .keras file is also sitting in the same folder
        model_path = folder / "final_ids_model.keras"
        if not model_path.exists():
            model_path = find_model_file(folder)
        art = cls(folder=folder, model_path=model_path, encoder=p["enc"],
                  medians=medians, means=pd.Series(dtype="float64"), ranges=pd.Series(dtype="float64"),
                  selected=selected, raw_cols=list(RAW_COLUMNS), cat_cols=cat_cols, num_cols=num_cols,
                  encoded_cols=encoded_cols, metadata=metadata, test_metrics=metrics, shap=shap,
                  layout="improved", threshold=float(p["THR"]), scaler=scaler, log_cols=list(p["log_cols"]))
        art._check()
        return art

    @classmethod
    def _load_minimal(cls, folder: Path) -> "Artifacts":
        encoder = joblib.load(folder / "encoder.pkl")
        num_cols = [c for c in RAW_COLUMNS if c not in CAT_COLUMNS]
        encoded_cols = num_cols + list(encoder.get_feature_names_out(CAT_COLUMNS))
        means = pd.Series(np.load(folder / "train_mean.npy"), index=encoded_cols, dtype="float64")
        ranges = pd.Series(np.load(folder / "train_range.npy"), index=encoded_cols, dtype="float64")
        indices = np.load(folder / "selected_feature_indices.npy").astype(int).tolist()
        if len(means) != len(encoded_cols) or max(indices) >= len(encoded_cols):
            raise ValueError("train_mean.npy / selected_feature_indices.npy do not match the encoder's column count.")
        selected = [encoded_cols[i] for i in indices]
        metadata, metrics, shap = cls._optional_parts(folder, selected, FALLBACK_TEST_METRICS)
        art = cls(folder=folder, model_path=find_model_file(folder), encoder=encoder,
                  medians=means[num_cols],      # the teammate's pipeline has no medians; the training mean is used for missing values
                  means=means, ranges=ranges, selected=selected, raw_cols=list(RAW_COLUMNS),
                  cat_cols=list(CAT_COLUMNS), num_cols=num_cols, encoded_cols=encoded_cols,
                  metadata=metadata, test_metrics=metrics, shap=shap, layout="minimal")
        art._check()
        return art

    def _check(self):
        # Fail early, with a clear message, if the pieces disagree with each other
        if self.model_path is None:
            raise FileNotFoundError(f"No .keras model file found in {self.folder}")
        if len(self.raw_cols) != 41 or len(self.encoded_cols) != 122:
            raise ValueError("unexpected feature counts (expected 41 raw and 122 encoded columns)")
        if not set(self.selected) <= set(self.encoded_cols):
            raise ValueError("selected features are missing from the encoded columns")


# --------------------------------------------------------------------------- input parsing
def parse_csv(data: bytes, art: Artifacts) -> pd.DataFrame:
    """Read an uploaded CSV. Accepts a header row or none, and 41 / 42 / 43 columns
    (41 features, optionally followed by `label` and `difficulty`, as in NSL-KDD)."""
    if not data or not data.strip():
        raise IDSInputError("The uploaded file is empty.")
    text = data.decode("utf-8-sig", errors="replace")
    try:
        first = pd.read_csv(io.StringIO(text), header=None, nrows=1, skipinitialspace=True)
    except Exception as exc:
        raise IDSInputError(f"Could not read the file as CSV: {exc}") from exc

    first_row = [str(v).strip() for v in first.iloc[0]]
    has_header = first_row[0].lower() == "duration" or any(v in art.raw_cols for v in first_row)

    if has_header:
        df = pd.read_csv(io.StringIO(text), header=0, skipinitialspace=True)
        df.columns = [str(c).strip() for c in df.columns]
        missing = [c for c in art.raw_cols if c not in df.columns]
        if missing:
            raise IDSInputError(
                f"Missing {len(missing)} required column(s): {', '.join(missing[:8])}"
                f"{' ...' if len(missing) > 8 else ''}")
    else:
        df = pd.read_csv(io.StringIO(text), header=None, skipinitialspace=True)
        names = {41: art.raw_cols, 42: art.raw_cols + ["label"],
                 43: art.raw_cols + ["label", "difficulty"]}
        if df.shape[1] not in names:
            raise IDSInputError(
                f"Expected 41, 42 or 43 columns without a header row, found {df.shape[1]}.")
        df.columns = names[df.shape[1]]

    if len(df) == 0:
        raise IDSInputError("The file has a header but no data rows.")
    if len(df) > MAX_ROWS:
        raise IDSInputError(f"Too many rows ({len(df):,}). The limit is {MAX_ROWS:,} per request.")
    return df.reset_index(drop=True)


def records_to_frame(records: list, art: Artifacts) -> pd.DataFrame:
    if not records:
        raise IDSInputError("No records were provided.")
    if len(records) > MAX_ROWS:
        raise IDSInputError(f"Too many records ({len(records):,}). The limit is {MAX_ROWS:,}.")
    df = pd.DataFrame(records)
    missing = [c for c in art.raw_cols if c not in df.columns]
    if missing:
        raise IDSInputError(f"Missing required field(s): {', '.join(missing[:8])}")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- preprocessing
def preprocess(raw: pd.DataFrame, art: Artifacts) -> np.ndarray:
    """Raw 41-column rows -> model input of shape (rows, 54, 1)."""
    raw = raw[art.raw_cols].copy()

    num = raw[art.num_cols].apply(pd.to_numeric, errors="coerce")
    num = num.replace([np.inf, -np.inf], np.nan)
    if art.layout == "improved":
        for c in art.log_cols:
            num[c] = np.log1p(num[c].clip(lower=0))
    num = num.fillna(art.medians)

    cat = raw[art.cat_cols].astype(str).apply(lambda s: s.str.strip())
    cat_arr = art.encoder.transform(cat)
    if hasattr(cat_arr, "toarray"):
        cat_arr = cat_arr.toarray()
    cat_df = pd.DataFrame(cat_arr, columns=art.encoder.get_feature_names_out(art.cat_cols),
                          index=raw.index)

    encoded = pd.concat([num, cat_df], axis=1).reindex(columns=art.encoded_cols, fill_value=0)
    if art.layout == "improved":      # log1p (above) -> StandardScaler fitted on the training split
        normalised = pd.DataFrame(art.scaler.transform(encoded.to_numpy()).astype(np.float32),
                                  columns=art.encoded_cols, index=encoded.index)
    else:                             # original pipeline: mean-range normalisation
        normalised = ((encoded - art.means) / art.ranges).astype(np.float32)
    selected = normalised[art.selected]
    return selected.to_numpy(np.float32)[..., np.newaxis]


def data_warnings(raw: pd.DataFrame, art: Artifacts) -> list:
    notes = []
    num = raw[art.num_cols].apply(pd.to_numeric, errors="coerce")
    bad = int(num.isna().sum().sum())
    if bad:
        notes.append(f"{bad} missing or non-numeric numeric value(s) were replaced with typical training values.")
    for col, cats in zip(art.cat_cols, art.encoder.categories_):
        unseen = int((~raw[col].astype(str).str.strip().isin(set(cats))).sum())
        if unseen:
            notes.append(f"{unseen} row(s) have a '{col}' value not seen in training "
                         f"(treated as all-zero for that field).")
    return notes


# --------------------------------------------------------------------------- analysis
def _actual_from_label(series: pd.Series):
    """Return (is_attack array, attack_type strings) from an NSL-KDD style label column."""
    s = series.astype(str).str.strip().str.rstrip(".").str.lower()      # "normal." -> "normal"
    if set(s.unique()) <= {"0", "1", "0.0", "1.0"}:
        return s.isin({"1", "1.0"}).astype(int).to_numpy(), None
    return (s != "normal").astype(int).to_numpy(), series.astype(str).str.strip().str.rstrip(".").to_numpy()


def analyze(df: pd.DataFrame, model, art: Artifacts,
            threshold: float | None = None, detail_rows: int = 200) -> dict:
    if threshold is None:
        threshold = art.threshold
    X = preprocess(df, art)
    probs = np.asarray(model.predict(X, batch_size=1024, verbose=0)).reshape(-1)
    if not np.all(np.isfinite(probs)):
        raise RuntimeError("The model returned non-finite values.")
    pred = (probs >= threshold).astype(int)

    n, n_anom = len(pred), int(pred.sum())
    actual, attack_type = (None, None)
    if "label" in df.columns:
        actual, attack_type = _actual_from_label(df["label"])

    def describe(i: int) -> dict:
        row = {"row": int(i) + 1,
               "prediction": "Anomaly" if pred[i] else "Normal",
               "anomaly_probability": round(float(probs[i]), 4),
               "protocol_type": str(df.at[i, "protocol_type"]).strip(),
               "service": str(df.at[i, "service"]).strip(),
               "flag": str(df.at[i, "flag"]).strip()}
        if actual is not None:
            row["actual"] = "Anomaly" if actual[i] else "Normal"
            if attack_type is not None:
                row["attack_type"] = str(attack_type[i])
        return row

    top = np.argsort(-probs)[:10]
    result = {
        "summary": {"total_rows": n, "anomalies": n_anom, "normal": n - n_anom,
                    "anomaly_rate": round(n_anom / n, 4), "threshold": threshold,
                    "mean_anomaly_probability": round(float(probs.mean()), 4)},
        "top_suspicious": [describe(i) for i in top],
        "rows": [describe(i) for i in range(min(n, detail_rows))],
        "rows_truncated": n > detail_rows,
        "evaluation": None,
        "warnings": data_warnings(df, art),
    }
    if actual is not None:
        tn = int(((pred == 0) & (actual == 0)).sum()); fp = int(((pred == 1) & (actual == 0)).sum())
        fn = int(((pred == 0) & (actual == 1)).sum()); tp = int(((pred == 1) & (actual == 1)).sum())
        result["evaluation"] = {
            "accuracy": round(float(accuracy_score(actual, pred)), 4),
            "precision": round(float(precision_score(actual, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(actual, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(actual, pred, zero_division=0)), 4),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }
    return result


def check_model_matches(model, art: Artifacts) -> None:
    """Stop with a clear message if the model and the preprocessing files come from different models."""
    try:
        expected = int(model.input_shape[1])
    except Exception:
        return
    if expected != len(art.selected):
        raise ValueError(
            f"The model expects {expected} input features but the artifacts select {len(art.selected)}. "
            f"The .keras file and the preprocessing files in '{art.folder.name}' come from different models "
            f"(model file: {art.model_path.name}). Put the files of ONE model together in the folder.")
