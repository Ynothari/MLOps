# Implementation Plan: MLFlowOps Pipeline

## Overview

Implement the end-to-end MLOps pipeline in Python 3.11, building incrementally from project
scaffolding through data preprocessing, model training, evaluation, serving, drift monitoring,
and dashboard experiences.

## Tasks

- [x] 1. Scaffold project structure and configuration
  - Create directory layout: `src/`, `api/`, `dashboard/`, `data/raw/`, `data/processed/`,
    `models/`, `reports/`
  - Write `params.yaml` with all configurable values (paths, hyperparameters, thresholds,
    dataset params) as the single source of truth
  - Write `requirements.txt` with all Python dependencies pinned to exact versions
    (mlflow, fastapi, uvicorn, evidently, streamlit, dvc, scikit-learn, xgboost, pydantic,
    pandas, numpy, joblib)
  - _Requirements: 1.5, 2.3, 3.6, 8.6, 9.3_

- [x] 2. Implement data preprocessing (`src/data_preprocessing.py`)
  - [x] 2.1 Implement `load_or_generate_data(params)` — load CSV from `params['data']['raw_path']`
    or fall back to `sklearn.datasets.make_classification` using synthetic params from Params_File
    - _Requirements: 1.1, 1.2, 1.5_
  - [x] 2.2 Implement `preprocess(df, params)` — build sklearn `Pipeline` with
    `SimpleImputer` → `OneHotEncoder` (categoricals) + `StandardScaler` (numerics) →
    train/test split using ratio from Params_File; emit INFO logs for each step
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.6_
  - [x] 2.3 Implement `save_artifacts(train_df, test_df, pipeline, params)` — persist processed
    CSVs to `data/processed/` and serialize fitted preprocessor to `models/preprocessor.pkl`
    - _Requirements: 1.4, 2.5_
  - [ ]* 2.4 Write property test for `preprocess` — no data leakage between train and test splits
    - **Property 1: Train/test split ratio is preserved within ±1 row tolerance for any input size**
    - **Validates: Requirements 2.4**
  - [ ]* 2.5 Write property test for `preprocess` — preprocessor round-trip consistency
    - **Property 2: Applying the fitted pipeline to training data produces no NaN values in output**
    - **Validates: Requirements 2.1, 2.2, 2.3**

- [x] 3. Write `dvc.yaml` pipeline definition
  - Define `preprocess`, `train`, and `evaluate` stages with correct `cmd`, `deps`, `outs`,
    and `params` keys referencing `params.yaml` sections
  - _Requirements: 1.3, 1.4_

- [x] 4. Implement model training (`src/train.py`)
  - [x] 4.1 Implement `train_model(model_name, X_train, y_train, params, experiment_id)` —
    instantiate the correct estimator (RandomForest / LogisticRegression / XGBoost) from
    Params_File hyperparameters, fit it, log params + metrics + model artifact +
    preprocessor artifact to MLflow; emit INFO logs; return `run_id`
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6_
  - [x] 4.2 Implement `run_training(params)` — set MLflow experiment, call `train_model` for
    all three variants, return list of `run_id`s
    - _Requirements: 3.1_
  - [ ]* 4.3 Write unit tests for `train_model` — verify MLflow run contains expected params
    and metrics keys for each model variant (mock MLflow client)
    - _Requirements: 3.2, 3.3_

- [x] 5. Implement champion model evaluation (`src/evaluate.py`)
  - [x] 5.1 Implement `compute_metrics(model, X_test, y_test)` — return dict with accuracy,
    precision, recall, f1, roc_auc
    - _Requirements: 3.3_
  - [x] 5.2 Implement `select_champion(run_ids, params)` — fetch F1 scores from MLflow runs,
    select highest (tie-break: earliest start time), register in Model Registry under name
    from Params_File, transition to "Production" stage, log champion info at INFO level
    - _Requirements: 4.1, 4.2, 4.3, 4.4_
  - [ ]* 5.3 Write property test for `select_champion` — tie-breaking is deterministic
    - **Property 3: When multiple runs share the highest F1, the one with the lowest start time is always selected**
    - **Validates: Requirements 4.3**

- [x] 6. Checkpoint — ensure DVC pipeline runs end-to-end
  - Ensure all tests pass, ask the user if questions arise.

- [x] 7. Implement Serving API (`api/main.py`)
  - [x] 7.1 Define Pydantic models: `PredictRequest`, `PredictResponse`, `HealthResponse`,
    `MetricsResponse` (with `Optional[float] drift_score`)
    - _Requirements: 5.1, 5.2_
  - [x] 7.2 Implement startup logic — load champion model from MLflow Model Registry
    (Production stage) and fitted preprocessor artifact; log CRITICAL and set a flag if
    loading fails; initialize SQLite `prediction_logs` table if absent
    - _Requirements: 5.7, 5.9, 10.3_
  - [x] 7.3 Implement `POST /predict` — validate request (HTTP 422 on schema failure),
    apply preprocessor, run inference, derive `risk_level` from probability thresholds,
    persist to SQLite, return `PredictResponse`; emit INFO per request, ERROR on exception;
    return HTTP 503 if model unavailable
    - _Requirements: 5.1, 5.2, 5.3, 5.6, 5.7, 5.8, 5.9, 5.10_
  - [x] 7.4 Implement `GET /health` — return `HealthResponse` with status and loaded model name
    - _Requirements: 5.4_
  - [x] 7.5 Implement `GET /metrics` — return champion model metrics dict plus latest
    `drift_score` (None if not yet computed)
    - _Requirements: 5.5, 6.4_
  - [ ]* 7.6 Write property test for risk_level assignment
    - **Property 4: For any probability p in [0,1], risk_level is exactly "High" iff p>=0.7, "Medium" iff 0.4<=p<0.7, "Low" iff p<0.4**
    - **Validates: Requirements 5.3**
  - [ ]* 7.7 Write property test for prediction log round-trip
    - **Property 5: Deserializing the JSON-serialized features column always produces a dict equal to the original input dict**
    - **Validates: Requirements 10.1, 10.2**

- [x] 8. Implement drift monitoring (`src/drift_monitor.py`)
  - [x] 8.1 Implement `compute_drift(reference_df, batch_df, params)` — validate schemas match
    (log ERROR and raise `SchemaError` if not), run Evidently AI `DataDriftPreset`, save HTML
    report to path from Params_File, emit INFO at start/end, return `drift_score` float
    - _Requirements: 6.1, 6.3, 6.4, 6.5, 6.6_
  - [x] 8.2 Implement `maybe_trigger_retraining(drift_score, params)` — log WARNING with score
    and invoke DVC repro if `drift_score > params['drift']['threshold']`
    - _Requirements: 6.2_
  - [ ]* 8.3 Write property test for `compute_drift` — drift score is always in [0, 1]
    - **Property 6: For any valid reference and batch DataFrames with matching schemas, drift_score is in [0.0, 1.0]**
    - **Validates: Requirements 6.1_

- [x] 9. Implement Streamlit dashboard (`dashboard/app.py`)
  - [x] 9.1 Set up four-tab layout with `st.tabs` and shared MLflow client + API base URL config
    - _Requirements: 7.1_
  - [x] 9.2 Implement "Model Performance" tab — fetch metrics from `GET /metrics`, render
    metric cards (accuracy, precision, recall, F1, ROC-AUC), ROC curve plot, and confusion matrix
    - _Requirements: 7.2, 7.3_
  - [x] 9.3 Implement "Experiment Comparison" tab — query MLflow tracking client for all runs
    in the experiment, display as a sortable table with run name, model type, and all metrics
    - _Requirements: 7.4_
  - [x] 9.4 Implement "Drift Report" tab — embed the Evidently HTML report file using
    `st.components.v1.html` or equivalent
    - _Requirements: 7.5_
  - [x] 9.5 Implement "Live Prediction" tab — render input form for all feature fields, call
    `POST /predict` on submit, display `prediction`, `probability`, and `risk_level`; show
    user-visible error message if API is unreachable (no crash)
    - _Requirements: 7.6, 7.7, 7.8_

- [x] 10. Checkpoint — ensure API and dashboard work together
  - Ensure all tests pass, ask the user if questions arise.

- [x] 11. Add docstrings and structured logging
  - Add docstrings (purpose, params, returns) to every public function and class across
    `src/data_preprocessing.py`, `src/train.py`, `src/evaluate.py`, `src/drift_monitor.py`,
    `api/main.py`, `dashboard/app.py`
  - Replace any bare `print` statements with `logging` calls at appropriate levels
  - _Requirements: 9.1, 9.2_

- [x] 12. Local runtime setup
  - Document and support local startup for MLflow, FastAPI, the React frontend, and Streamlit
  - Ensure runtime configuration works without container-specific paths
  - _Requirements: 8.1, 8.2, 8.3, 8.4_

- [x] 13. Write README.md
  - Include ASCII architecture diagram, setup and run instructions, API endpoint documentation,
    and placeholder sections for MLflow UI screenshots
  - _Requirements: 9.4_

- [x] 14. Final checkpoint — full pipeline validation
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- All configurable values must come from `params.yaml` — no hardcoded numbers in source
- Property tests should use `hypothesis` library
- Each task references specific requirements for traceability
