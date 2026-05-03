# MLFlowOps Pipeline

A practical end-to-end MLOps project for customer churn prediction demonstrating reproducible data
preprocessing (DVC), multi-model experiment tracking (MLflow), champion selection, real-time
inference (FastAPI), drift monitoring (Evidently AI), and a React monitoring UI.

---

## Architecture

```
                        ┌─────────────────────────────────────────────────────┐
                        │                   DVC Pipeline                      │
                        │                                                     │
  data/raw/train.csv ──►│  data_preprocessing.py                              │
  (or synthetic data)   │    • one-hot encoding                               │
                        │    • standard scaling          preprocessor.pkl ────┼──────────────┐
                        │    • null imputation                                 │              │
                        │    • train/test split                                │              │
                        │         │                                            │              │
                        │         ▼                                            │              │
                        │  data/processed/                                     │              │
                        │    train_processed.csv                               │              │
                        │    test_processed.csv                                │              │
                        │         │                                            │              │
                        │    ┌────┴──────────────────────┐                    │              │
                        │    │                           │                    │              │
                        │    ▼           ▼               ▼                    │              │
                        │  train.py    train.py       train.py                │              │
                        │  RandomForest LogisticReg  XGBoost                  │              │
                        │    │           │               │                    │              │
                        │    └─────┬─────┘───────────────┘                    │              │
                        │          │  logs params + metrics + artifacts        │              │
                        │          ▼                                           │              │
                        │  ┌──────────────────┐                               │              │
                        │  │  MLflow Tracking  │◄──────────────────────────── │ ─────────────┤
                        │  │     Server        │                               │              │
                        │  │  :5000            │                               │              │
                        │  └────────┬─────────┘                               │              │
                        │           │                                          │              │
                        │           ▼                                          │              │
                        │  evaluate.py                                         │              │
                        │    • compare F1 scores                               │              │
                        │    • register champion                               │              │
                        │    • transition → Production                         │              │
                        │           │                                          │              │
                        └───────────┼──────────────────────────────────────────┘              │
                                    │                                                         │
                                    ▼                                                         │
                        ┌───────────────────────┐                                             │
                        │   MLflow Model        │                                             │
                        │   Registry            │                                             │
                        │   (Production stage)  │                                             │
                        └──────────┬────────────┘                                             │
                                   │ loads champion model                                     │
                                   ▼                                                          │
                        ┌───────────────────────┐          ┌──────────────────────────┐      │
                        │   api/main.py         │◄─────────│  preprocessor.pkl        │◄─────┘
                        │   FastAPI :8000       │          └──────────────────────────┘
                        │                       │
                        │  POST /predict        │──► prediction_logs.db (SQLite)
                        │  GET  /health         │
                        │  GET  /metrics        │
                        └──────────┬────────────┘
                                   │
                    ┌──────────────┼──────────────────────┐
                    │                                     │
                    ▼                                     ▼
           Client requests                       drift_monitor.py
                                                   • Evidently AI
                                                   • drift_score
                                                   • HTML report
                                                     → reports/
```

**Data flow summary:**
`raw data → preprocessing → training (3 models) → evaluation → MLflow Registry → serving API`

Drift monitoring runs as a side-car concern, triggered by the API.

---

## Prerequisites

- Python 3.11
- Node.js 20+
- DVC 3.x (`pip install dvc`)

---

## Local Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run each pipeline stage manually

```bash
# Step 1 — preprocess raw data (generates synthetic data if data/raw/train.csv is absent)
python src/data_preprocessing.py

# Step 2 — train all three model variants and log to MLflow
# This also writes artifacts/run_manifest.json for evaluation.
python src/train.py

# Step 3 — evaluate runs, select champion, register in MLflow Model Registry
python src/evaluate.py

# Step 4 — start the serving API (requires MLflow tracking server to be running)
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Step 5 — start the React frontend
cd frontend
npm install
npm run dev


```

> For local runs, start an MLflow tracking server first:
> ```bash
> mlflow server --host 0.0.0.0 --port 5000
> ```

---

## Running the DVC Pipeline

DVC manages the full preprocessing → training → evaluation DAG. To reproduce the entire pipeline:

```bash
dvc repro
```

This executes the stages defined in `dvc.yaml` in dependency order:

1. `preprocess` — runs `src/data_preprocessing.py`
2. `train` — runs `src/train.py` and writes `artifacts/run_manifest.json`
3. `evaluate` — runs `src/evaluate.py` using the generated manifest

DVC skips stages whose inputs and parameters have not changed since the last run.

To force a full re-run:

```bash
dvc repro --force
```

---

## API Endpoints

Base URL: `http://localhost:8000`

Additional read endpoints used by the React frontend:

- `GET /runs`
- `GET /prediction-logs`
- `GET /model-info`
- `GET /stats`
- `POST /drift-check`

### POST /predict

Run inference on a single customer record.

**Request body** (`application/json`):

```json
{
  "feature_0": 1.23,
  "feature_1": -0.45,
  "feature_2": 0.78,
  "feature_3": 2.10,
  "feature_4": -1.05,
  "feature_5": 0.33,
  "feature_6": -0.67,
  "feature_7": 1.89,
  "feature_8": 0.02,
  "feature_9": -0.91,
  "feature_10": 0.55,
  "feature_11": 1.12,
  "feature_12": -0.38,
  "feature_13": 0.74,
  "feature_14": -1.20,
  "feature_15": 0.09,
  "feature_16": 1.67,
  "feature_17": -0.53,
  "feature_18": 0.41,
  "feature_19": -0.88
}
```

**Response** (`200 OK`):

```json
{
  "prediction": 1,
  "probability": 0.82,
  "risk_level": "High"
}
```

| Field         | Type    | Description                                      |
|---------------|---------|--------------------------------------------------|
| `prediction`  | integer | `0` = no churn, `1` = churn                      |
| `probability` | float   | Churn probability in `[0.0, 1.0]`                |
| `risk_level`  | string  | `"High"` (≥0.7), `"Medium"` (0.4–0.7), `"Low"` (<0.4) |

**Error responses:**
- `422 Unprocessable Entity` — missing or invalid fields in the request body
- `503 Service Unavailable` — champion model failed to load at startup

---

### GET /health

Liveness check. Returns the service status and the name of the currently loaded model.

**Response** (`200 OK`):

```json
{
  "status": "ok",
  "model_name": "churn_champion"
}
```

| Field        | Type   | Description                                          |
|--------------|--------|------------------------------------------------------|
| `status`     | string | `"ok"` when model is loaded, `"degraded"` otherwise  |
| `model_name` | string | Name of the champion model from the MLflow registry  |

---

### GET /metrics

Returns the champion model's classification metrics and the latest drift score.

**Response** (`200 OK`):

```json
{
  "accuracy": 0.934,
  "precision": 0.921,
  "recall": 0.908,
  "f1": 0.914,
  "roc_auc": 0.967,
  "drift_score": 0.12
}
```

| Field         | Type           | Description                                          |
|---------------|----------------|------------------------------------------------------|
| `accuracy`    | float or null  | Classification accuracy on the test set              |
| `precision`   | float or null  | Precision score                                      |
| `recall`      | float or null  | Recall score                                         |
| `f1`          | float or null  | F1 score (primary champion selection metric)         |
| `roc_auc`     | float or null  | ROC-AUC score                                        |
| `drift_score` | float or null  | Latest data drift score in `[0.0, 1.0]`; `null` if drift has not been computed |

---

## Frontend UI

The React app lives in `frontend/` and provides pages for:

- dashboard analytics
- model registry details
- experiment comparison
- live prediction
- drift monitoring
- prediction history

Run it locally with:

```bash
cd frontend
npm install
npm run dev
```

By default it proxies API requests from `/api` to `http://127.0.0.1:8000`.

---


## MLflow UI

Access the MLflow tracking server at **http://localhost:5000**

From the MLflow UI you can:
- Browse all experiment runs and compare metrics across model variants
- Inspect logged parameters, metrics, and artifacts for each run
- View the Model Registry and the current Production champion

### Screenshots

#### Experiment Runs Overview

![MLflow experiment runs overview](docs/screenshots/mlflow_runs.png)

#### Metric Comparison

![MLflow metric comparison chart](docs/screenshots/mlflow_metrics.png)

#### Model Registry

![MLflow model registry with Production champion](docs/screenshots/mlflow_registry.png)

> Screenshots are placeholders. Run the pipeline and capture your own from http://localhost:5000.

---

## Project Structure

```
MLOps/
├── api/
│   └── main.py               # FastAPI app — /predict, /health, /metrics
├── frontend/                 # React + Vite monitoring UI
├── data/
│   ├── raw/                  # Raw input CSV (DVC tracked)
│   └── processed/            # Preprocessed train/test splits (generated)
├── artifacts/
│   └── run_manifest.json     # Training output consumed by evaluation
├── models/
│   └── preprocessor.pkl      # Fitted sklearn preprocessing pipeline (generated)
├── reports/
│   └── *.html                # Evidently AI drift reports (generated at runtime)
├── src/
│   ├── data_preprocessing.py # Stage 1 — load/generate, encode, scale, split
│   ├── config.py             # Shared env-aware config loader
│   ├── train.py              # Stage 2 — train 3 models, log to MLflow
│   ├── evaluate.py           # Stage 3 — select champion, register in MLflow
│   └── drift_monitor.py      # Drift detection via Evidently AI
├── tests/
│   └── test_stability.py     # Focused regression tests for config and workflow helpers
├── dvc.yaml                  # DVC pipeline stage definitions
├── params.yaml               # Default configuration values
└── requirements.txt          # Pinned Python dependencies
```

---

## Configuration

Default values live in `params.yaml`, and runtime-sensitive paths can be overridden with
environment variables. Supported overrides include:

- `MLFLOW_TRACKING_URI`
- `PREPROCESSOR_PATH`
- `PROCESSED_DATA_DIR`
- `PREDICTION_DB_PATH`
- `DRIFT_REPORT_PATH`
- `RUN_MANIFEST_PATH`

Key sections:

| Section        | Controls                                                    |
|----------------|-------------------------------------------------------------|
| `data`         | Raw data path, processed output dir, train/test split ratio |
| `preprocessing`| Imputation strategies, preprocessor artifact path          |
| `training`     | MLflow experiment name, hyperparameters for all 3 models   |
| `evaluation`   | Champion model name, selection metric (`f1`)               |
| `serving`      | API host/port, SQLite prediction log path                  |
| `drift`        | Drift threshold (default `0.3`), HTML report output path   |
| `mlflow`       | MLflow tracking server URI                                  |
