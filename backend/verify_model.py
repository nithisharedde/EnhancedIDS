"""
One-off check that the backend pipeline + your real model reproduce the metrics saved by the notebook.

Run from the backend folder (with your .venv active):
    python verify_model.py                       # uses ../KDDTest+.csv or ./KDDTest+.csv
    python verify_model.py path/to/KDDTest+.csv
Expected: accuracy ~= 0.7654, precision ~= 0.9719, recall ~= 0.6055 (from test_metrics.json).
"""
import sys
from pathlib import Path

import tensorflow as tf

from ids_pipeline import Artifacts, analyze, check_model_matches, find_artifacts_dir, parse_csv

here = Path(__file__).resolve().parent
folder = find_artifacts_dir(here)
art = Artifacts.load(folder)
model = tf.keras.models.load_model(str(art.model_path), compile=False)

if len(sys.argv) > 1:
    csv_path = Path(sys.argv[1])
else:
    found = [p for d in (here, here.parent, folder, Path.cwd()) for p in d.glob("*[Tt]est*.csv")]
    if not found:
        sys.exit("Pass the path to KDDTest+.csv:  python verify_model.py path/to/KDDTest+.csv")
    csv_path = found[0]

check_model_matches(model, art)
print("Artifacts:", folder, "| model:", art.model_path.name, "| layout:", art.layout, "| features:", len(art.selected))
print("Using:", csv_path)
result = analyze(parse_csv(csv_path.read_bytes(), art), model, art)
got, saved = result["evaluation"], art.test_metrics
if not all(k in saved for k in ("accuracy", "precision", "recall", "f1_score")):
    print(f"accuracy={got['accuracy']:.4f} precision={got['precision']:.4f} recall={got['recall']:.4f} f1={got['f1']:.4f}")
    sys.exit("No saved metrics to compare with, so only the results above are shown.")
checks = [("accuracy", got["accuracy"], saved["accuracy"]),
          ("precision", got["precision"], saved["precision"]),
          ("recall", got["recall"], saved["recall"]),
          ("f1", got["f1"], saved["f1_score"])]
ok = True
for name, now, before in checks:
    good = abs(now - before) < 0.005
    ok &= good
    print(f"{name:10s} backend={now:.4f}  notebook={before:.4f}  {'OK' if good else 'MISMATCH'}")
print("\nPASS: pipeline and model reproduce the notebook results." if ok else
      "\nFAIL: results differ from the notebook. Check scikit-learn version and the artifacts folder.")
sys.exit(0 if ok else 1)
