
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import tensorflow as tf

from backend.ids_pipeline import Artifacts, preprocess

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "ids_artifacts"

print("Loading preprocessing artifacts...")
art = Artifacts.load(ARTIFACTS)

print("Loading trained model...")
model = tf.keras.models.load_model(
    art.model_path,
    compile=False
)

print("Loading a few training records...")
columns = art.raw_cols + ["label", "difficulty"]

df = pd.read_csv(
    ROOT / "KDDTrain+.csv",
    header=None,
    names=columns
)

sample = df.sample(n=12, random_state=42).reset_index(drop=True)

background = preprocess(sample.iloc[:8], art)
test_record = preprocess(sample.iloc[8:10], art)

print("Background shape:", background.shape)
print("Test record shape:", test_record.shape)

print("Creating GradientExplainer...")
explainer = shap.GradientExplainer(model, background)

print("Calculating local SHAP values...")
values = explainer.shap_values(test_record, nsamples=20)

if isinstance(values, list):
    values = values[0]

values = np.asarray(values)

print("\n========== SHAP TEST RESULT ==========")
print("SHAP output shape:", values.shape)
print("All values finite:", np.isfinite(values).all())
print("Number of feature contributions:", values.size)
print("Sample contributions:", values.reshape(-1)[:10])
print(
    "Are explanations different?",
    not np.allclose(values[0], values[1])
)
print("SHAP TEST COMPLETED")
