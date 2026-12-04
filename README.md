---
title: Enhanced IDS
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Enhanced IDS — Explainable Intrusion Detection (NSL-KDD)

Research prototype: CNN + BiGRU + Attention binary classifier (Normal / Anomaly) with MVO-inspired feature
selection, ALO-inspired hyperparameter search and SHAP feature-importance display. FastAPI backend + single-page dashboard.

**Evaluation (KDDTest+):** accuracy 82.3%, anomaly precision 93.2%, anomaly recall 74.4%.
The model misses a substantial share of attacks — for research and demonstration only, not production security.

## Run locally (Windows)
Double-click `START.bat` (needs the `.venv`, `backend/`, `frontend/` and `artifacts/` folders). The dashboard opens at http://127.0.0.1:8000/.

## Run with Docker
```
docker build -t enhanced-ids .
docker run -p 7860:7860 enhanced-ids
```
Then open http://localhost:7860/.

## Data and credits
NSL-KDD is not included — download KDDTrain+ / KDDTest+ from the official source.
The preprocessing, MVO, CNN-BiGRU-Attention and ALO notebooks and the trained model were contributed by all the team members.
