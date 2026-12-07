
from pathlib import Path
import json

import numpy as np
import pandas as pd
import shap
import tensorflow as tf

from backend.ids_pipeline import Artifacts, preprocess

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "ids_artifacts"

print("Loading improved model artifacts...")
art = Artifacts.load(ARTIFACTS)

print("Loading trained CNN-BiGRU model...")
model = tf.keras.models.load_model(
    art.model_path,
    compile=False
)

print("Reading NSL-KDD training dataset...")
columns = art.raw_cols + ["label", "difficulty"]

df = pd.read_csv(
    ROOT / "KDDTrain+.csv",
    header=None,
    names=columns,
    low_memory=False
)

# Use a reproducible sample for global explanations.
sample_size = min(282, len(df))
sample = df.sample(
    n=sample_size,
    random_state=42
).reset_index(drop=True)

# Background records used by SHAP.
background_raw = sample.iloc[:32]
explain_raw = sample.iloc[32:]

if explain_raw.empty:
    raise ValueError("Not enough training records for SHAP.")

print("Preprocessing background records...")
background = preprocess(background_raw, art)

print("Preprocessing explanation records...")
X = preprocess(explain_raw, art)

print("Background shape:", background.shape)
print("Explanation shape:", X.shape)

print("Creating GradientExplainer...")
explainer = shap.GradientExplainer(model, background)

print("Calculating global SHAP values...")
values = explainer.shap_values(X, nsamples=50)

if isinstance(values, list):
    values = values[0]

values = np.asarray(values)

# Expected model output: (records, features, 1, 1).
values = values.reshape(len(X), -1)

if values.shape[1] != len(art.selected):
    raise ValueError(
        f"SHAP feature count {values.shape[1]} "
        f"does not match model features {len(art.selected)}"
    )

if not np.isfinite(values).all():
    raise ValueError("SHAP produced non-finite values.")

# Global importance = mean absolute SHAP contribution.
importance = np.mean(np.abs(values), axis=0)

result = pd.DataFrame({
    "Feature": art.selected,
    "MeanAbsoluteSHAP": importance
})

result = result.sort_values(
    "MeanAbsoluteSHAP",
    ascending=False
)

# Save the file in the exact format expected by ids_pipeline.py.
result.to_csv(
    ARTIFACTS / "shap_feature_importance.csv",
    index=False
)

# Metadata must match this improved model.
metadata = {
    "dataset": "NSL-KDD",
    "classification": {
        "0": "Normal",
        "1": "Anomaly"
    },
    "selected_features_count": len(art.selected),
    "input_shape": [len(art.selected), 1],
    "feature_selection": "MVO-inspired",
    "hyperparameter_search": "ALO-inspired",
    "explainability": "SHAP GradientExplainer",
    "shap_background_records": len(background),
    "shap_explained_records": len(X)
}

(ARTIFACTS / "metadata.json").write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8"
)

print("\n========== GLOBAL SHAP COMPLETED ==========")
print("Explained records:", len(X))
print("Features:", len(result))
print("\nTop 10 important features:")
print(result.head(10).to_string(index=False))

print("\nSaved:")
print(ARTIFACTS / "shap_feature_importance.csv")
print(ARTIFACTS / "metadata.json")
