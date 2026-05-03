# Design Document: MLFlowOps Pipeline

## Overview

MLFlowOps is a production-grade, end-to-end ML pipeline for customer churn prediction. The system
demonstrates MLOps best practices by combining reproducible data versioning (DVC), multi-model
experiment tracking (MLflow), automated best-model selection, real-time inference (FastAPI), data
drift monitoring (Evidently AI), and interactive monitoring interfaces built with React and
Streamlit.

The pipeline follows a linear DAG: raw data → preprocessing → training (3 models in parallel) →
evaluation/selection → serving. Drift monitoring runs as a side-car concern triggered by the API
or on-demand from the dashboard.

### Key Design Decisions

- **Params-first configuration**: `params.yaml` is the single source of truth for every tunable
  value. No magic numbers live in source code.
- **Artifact co-location**: The fitted preprocessor is logged alongside each model artifact in
  MLflow so the serving layer always uses the exact transformer that produced the training data.
- **SQLite for prediction logs**: Lightweight, zero-dependency persistence that satisfies audit
  requirements without introducing an external database service.
- **Synthetic data fallback**: When `data/raw/train.csv` is absent the preprocessor generates a
  synthetic dataset, making the pipeline runnable in CI without real data.

---

## Architecture

```mermaid
graph TD
    subgraph Data Layer
        A[data/raw/train.csv] -->|DVC tracked| B[data_preprocessing.py]
        B -->|produces| C[data/processed/train_processed.csv]
        B -->|produces| D[data/processed/test_processed.csv]
        B -->|serializes| E[preprocessor.pkl artifact]
    end

    subgraph Training Layer
        C --> F[train.py - RandomForest]
        C --> G[train.py - LogisticRegression]
        C --> H[train.py - XGBoost]
        F -->|logs params+metrics+artifacts| I[(MLflow Tracking Server)]
        G -->|logs params+metrics+artifacts| I
        H -->|logs params+metrics+artifacts| I
    end

    subgraph Evaluation Layer
        I --> J[evaluate.py]
        J -->|registers champion| K[(MLflow Model Registry)]
    end

    subgraph Serving Layer
        K -->|loads Production model| L[api/main.py - FastAPI]
        E -->|loads preprocessor| L
        L -->|POST /predict| M[Client]
        L -->|writes| N[(SQLite - prediction_logs.db)]
        L -->|GET /health| M
        L -->|GET /metrics| M
    end

    subgraph Monitoring Layer
        O[drift_monitor.py] -->|compares| P[Batch Dataset]
        O -->|reference| C
        O -->|saves HTML report| Q[reports/drift_report.html]
        O -->|drift_score| L
    end

    subgraph Dashboard Layer
        R[dashboard/app.py - Streamlit] -->|reads| I
        R -->|calls| L
        R -->|embeds| Q
    end
```

### Component Interaction Summary

| Component | Consumes | Produces |
|---|---|---|
| data_preprocessing.py | raw CSV / synthetic data, params.yaml | processed CSVs, preprocessor.pkl |
| train.py | processed train CSV, params.yaml | MLflow runs (params, metrics, artifacts) |
| evaluate.py | MLflow runs | champion model in Model Registry (Production stage) |
| api/main.py | champion model artifact, preprocessor.pkl | HTTP responses, SQLite rows |
| drift_monitor.py | reference dataset, batch dataset | drift_score float, HTML report |
| dashboard/app.py | MLflow API, Serving API, HTML report | Streamlit UI |

---

## Components and Interfaces

### data_preprocessing.py

```python
def load_or_generate_data(params: dict) -> pd.DataFrame:
    """Load CSV from params['data']['raw_path'] or generate synthetic data."""

def preprocess(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.DataFrame, Pipeline]:
    """
    Apply encoding, scaling, imputation, and train/test split.
    Returns (train_df, test_df, fitted_sklearn_pipeline).
    """

def save_artifacts(train_df, test_df, pipeline, params: dict) -> None:
    """Persist processed CSVs and serialized preprocessor to paths in params."""
```

### train.py

```python
def train_model(model_name: str, X_train, y_train, params: dict, experiment_id: str) -> str:
    """
    Train a single model variant, log all params/metrics/artifacts to MLflow.
    Returns the MLflow run_id.
    """

def run_training(params: dict) -> list[str]:
    """Train all three model variants and return their run_ids."""
```

### evaluate.py

```python
def select_champion(run_ids: list[str], params: dict) -> str:
    """
    Compare F1 scores across runs, register the best model in the Model Registry,
    transition it to Production stage. Returns the winning run_id.
    """

def compute_metrics(model, X_test, y_test) -> dict:
    """Return accuracy, precision, recall, f1, roc_auc as a dict."""
```

### api/main.py (FastAPI)

```
POST /predict
  Request:  PredictRequest (Pydantic model with customer feature fields)
  Response: PredictResponse { prediction: int, probability: float, risk_level: str }

GET /health
  Response: { status: str, model_name: str }

GET /metrics
  Response: { accuracy, precision, recall, f1, roc_auc, drift_score }
```

### drift_monitor.py

```python
def compute_drift(reference_df: pd.DataFrame, batch_df: pd.DataFrame, params: dict) -> float:
    """
    Run Evidently AI DataDriftPreset comparison.
    Saves HTML report to params['drift']['report_path'].
    Returns drift_score in [0, 1].
    Raises SchemaError if column sets differ.
    """

def maybe_trigger_retraining(drift_score: float, params: dict) -> None:
    """Log WARNING and invoke retraining pipeline if drift_score > params['drift']['threshold']."""
```

### dashboard/app.py (Streamlit)

Four tabs rendered via `st.tabs(["Model Performance", "Experiment Comparison", "Drift Report", "Live Prediction"])`.

Each tab calls either the MLflow tracking client or the Serving API over HTTP.

---

## Data Models

### params.yaml structure

```yaml
data:
  raw_path: data/raw/train.csv
  processed_dir: data/processed/
  test_size: 0.2
  random_state: 42
  synthetic:
    n_samples: 5000
    n_features: 20
    n_informative: 10

preprocessing:
  numeric_impute_strategy: median
  categorical_impute_strategy: most_frequent
  preprocessor_path: models/preprocessor.pkl

training:
  experiment_name: churn_prediction
  models:
    random_forest:
      n_estimators: 100
      max_depth: 10
    logistic_regression:
      C: 1.0
      max_iter: 1000
    xgboost:
      n_estimators: 100
      learning_rate: 0.1
      max_depth: 6

evaluation:
  champion_model_name: churn_champion
  metric: f1

serving:
  host: 0.0.0.0
  port: 8000
  db_path: data/prediction_logs.db

drift:
  threshold: 0.3
  report_path: reports/drift_report.html

mlflow:
  tracking_uri: http://127.0.0.1:5000
```

### Pydantic Models (api/main.py)

```python
class PredictRequest(BaseModel):
    # Fields derived from the churn dataset feature set
    # e.g. tenure: float, monthly_charges: float, contract: str, ...
    # Exact fields determined by the preprocessor's feature names

class PredictResponse(BaseModel):
    prediction: int          # 0 or 1
    probability: float       # [0.0, 1.0]
    risk_level: str          # "High" | "Medium" | "Low"

class HealthResponse(BaseModel):
    status: str
    model_name: str

class MetricsResponse(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    drift_score: Optional[float]
```

### SQLite Schema (prediction_logs)

```sql
CREATE TABLE IF NOT EXISTS prediction_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    features    TEXT NOT NULL,      -- JSON-serialized input dict
    prediction  INTEGER NOT NULL,   -- 0 or 1
    probability REAL NOT NULL,      -- [0.0, 1.0]
    risk_level  TEXT NOT NULL,      -- High / Medium / Low
    timestamp   TEXT NOT NULL       -- ISO-8601 UTC
);
```

### DVC Pipeline (dvc.yaml)

```yaml
stages:
  preprocess:
    cmd: python src/data_preprocessing.py
    deps: [data/raw/train.csv, src/data_preprocessing.py, params.yaml]
    outs: [data/processed/]
    params: [data, preprocessing]

  train:
    cmd: python src/train.py
    deps: [data/processed/, src/train.py, params.yaml]
    params: [training]

  evaluate:
    cmd: python src/evaluate.py
    deps: [src/evaluate.py, params.yaml]
    params: [evaluation]
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a
system — essentially, a formal statement about what the system should do. Properties serve as the
bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Preprocessing preserves row count across train/test split

*For any* input dataframe of size N and split ratio r sourced from params, after preprocessing the
sum of rows in the train split and the test split SHALL equal N.

**Validates: Requirements 1.4, 2.4**

---

### Property 2: Preprocessing output is null-free

*For any* input dataframe that contains null values in numeric or categorical columns, after the
preprocessor pipeline is applied, the resulting feature matrix SHALL contain no null or NaN values.

**Validates: Requirements 2.3**

---

### Property 3: Preprocessing applies encoding and scaling

*For any* input dataframe with at least one categorical column and at least one numeric column,
after the preprocessor pipeline is applied: (a) no original categorical column names appear in the
output, and (b) the numeric columns in the output have mean approximately 0 and standard deviation
approximately 1.

**Validates: Requirements 2.1, 2.2**

---

### Property 4: Preprocessor serialization round-trip

*For any* fitted preprocessor pipeline, serializing it to disk and deserializing it SHALL produce
a pipeline that generates identical output when applied to the same input dataframe.

**Validates: Requirements 2.5**

---

### Property 5: MLflow run completeness

*For any* model variant trained via `train_model()`, the resulting MLflow run SHALL contain: (a)
all hyperparameter keys defined in params.yaml for that model type, (b) all five metric keys
(accuracy, precision, recall, f1, roc_auc), and (c) both the model artifact and the preprocessor
artifact.

**Validates: Requirements 3.2, 3.3, 3.4**

---

### Property 6: Champion selection maximizes F1

*For any* collection of MLflow runs with distinct F1 scores, `select_champion()` SHALL return the
run whose logged F1 metric is strictly greater than all other runs' F1 metrics.

**Validates: Requirements 4.1**

---

### Property 7: Champion tie-breaking by earliest start time

*For any* collection of MLflow runs where two or more runs share the maximum F1 score,
`select_champion()` SHALL return the run with the smallest `start_time` value among those tied runs.

**Validates: Requirements 4.3**

---

### Property 8: risk_level assignment is deterministic and exhaustive

*For any* probability value p in [0.0, 1.0], the risk level assignment SHALL satisfy exactly one
of: p >= 0.7 → "High", 0.4 <= p < 0.7 → "Medium", p < 0.4 → "Low". No probability value shall
produce a result outside these three categories.

**Validates: Requirements 5.3**

---

### Property 9: Invalid prediction requests return HTTP 422

*For any* request body sent to `POST /predict` that is missing required fields or contains
fields of the wrong type, the Serving_API SHALL return HTTP status 422.

**Validates: Requirements 5.8**

---

### Property 10: Prediction persistence round-trip

*For any* valid prediction request, after the Serving_API processes it, a row SHALL exist in the
`prediction_logs` table whose `features` column, when JSON-deserialized, produces a dictionary
equivalent to the original input features dict.

**Validates: Requirements 5.6, 10.1, 10.2**

---

### Property 11: Drift score is bounded in [0, 1]

*For any* batch dataset whose schema matches the reference dataset, `compute_drift()` SHALL return
a float value d such that 0.0 <= d <= 1.0.

**Validates: Requirements 6.1**

---

### Property 12: Retraining is triggered if and only if drift exceeds threshold

*For any* drift score d and threshold t sourced from params, `maybe_trigger_retraining()` SHALL
invoke the retraining pipeline if and only if d > t.

**Validates: Requirements 6.2**

---

## Error Handling

| Scenario | Component | Behavior |
|---|---|---|
| `data/raw/train.csv` not found | data_preprocessing.py | Generate synthetic dataset via `make_classification`; log INFO |
| Null values in input data | data_preprocessing.py | Impute using strategy from params; never raise on nulls |
| Champion model artifact missing at API startup | api/main.py | Log CRITICAL; return HTTP 503 for all `/predict` requests |
| Invalid `/predict` request body | api/main.py | FastAPI Pydantic validation returns HTTP 422 automatically |
| Batch dataset schema mismatch | drift_monitor.py | Log ERROR; raise `SchemaError`; return without drift score |
| Serving API unreachable from dashboard | dashboard/app.py | Catch `requests.ConnectionError`; display user-visible error message |
| MLflow tracking server unreachable during training | train.py | Log ERROR; re-raise so DVC stage fails with non-zero exit code |
| SQLite write failure | api/main.py | Log ERROR; do not fail the prediction response (best-effort logging) |

All components use Python's `logging` module with structured messages. Log levels follow the
convention: DEBUG for verbose internals, INFO for normal operational events, WARNING for
recoverable anomalies (e.g., drift threshold exceeded), ERROR for handled failures, CRITICAL for
unrecoverable startup failures.

---

## Testing Strategy

### Dual Testing Approach

Both unit tests and property-based tests are required. They are complementary:
- Unit tests catch concrete bugs at specific inputs and integration points.
- Property-based tests verify universal correctness across the full input space.

### Unit Tests

Focus areas:
- `load_or_generate_data`: example tests for CSV-present and CSV-absent cases.
- `select_champion`: example with three runs having known F1 scores.
- `compute_drift`: example with identical reference and batch (expect score near 0).
- `POST /predict` with a valid payload (integration test against a test FastAPI client).
- `GET /health` and `GET /metrics` endpoint responses.
- Dashboard `call_predict_api()` helper: mock HTTP call, verify result parsing.
- SQLite schema initialization: verify table exists after `init_db()`.
- Model load failure: verify HTTP 503 is returned when model path is invalid.

### Property-Based Tests

Use **Hypothesis** (Python) as the property-based testing library.

Each property test MUST run a minimum of **100 iterations** (configured via
`@settings(max_examples=100)`).

Each test MUST include a comment tag in the format:
`# Feature: mlflowops-pipeline, Property N: <property_text>`

| Property | Test Description | Hypothesis Strategy |
|---|---|---|
| Property 1 | Split row count invariant | `st.integers(min_value=50, max_value=5000)` for N, `st.floats(0.1, 0.4)` for ratio |
| Property 2 | Null-free output | `st.dataframes` with random null injection |
| Property 3 | Encoding and scaling applied | `st.dataframes` with mixed column types |
| Property 4 | Preprocessor serialization round-trip | `st.dataframes` matching training schema |
| Property 5 | MLflow run completeness | `st.sampled_from(["random_forest", "logistic_regression", "xgboost"])` |
| Property 6 | Champion maximizes F1 | `st.lists(st.floats(0.0, 1.0), min_size=3)` for F1 scores |
| Property 7 | Tie-breaking by start time | `st.lists` with duplicate max F1 values |
| Property 8 | risk_level exhaustive assignment | `st.floats(0.0, 1.0)` for probability |
| Property 9 | Invalid requests return 422 | `st.fixed_dictionaries` with wrong types / missing keys |
| Property 10 | Prediction persistence round-trip | `st.fixed_dictionaries` matching PredictRequest schema |
| Property 11 | Drift score bounded [0, 1] | `st.dataframes` matching reference schema |
| Property 12 | Retraining triggered iff drift > threshold | `st.floats(0.0, 1.0)` for score, `st.floats(0.0, 1.0)` for threshold |

### Test File Layout

```
tests/
├── unit/
│   ├── test_preprocessing.py
│   ├── test_train.py
│   ├── test_evaluate.py
│   ├── test_api.py
│   ├── test_drift_monitor.py
│   └── test_dashboard.py
└── property/
    ├── test_prop_preprocessing.py
    ├── test_prop_evaluate.py
    ├── test_prop_api.py
    └── test_prop_drift.py
```
