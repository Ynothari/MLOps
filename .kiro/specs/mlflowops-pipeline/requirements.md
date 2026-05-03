# Requirements Document

## Introduction

MLFlowOps is a production-grade, end-to-end ML pipeline for customer churn prediction. It demonstrates
MLOps best practices including reproducible data versioning with DVC, multi-model experiment tracking
with MLflow, automated best-model selection, real-time inference via FastAPI, data drift monitoring
with Evidently AI, an interactive Streamlit dashboard, and a React monitoring UI. The system
targets Python 3.11 for backend services and Node.js for the frontend.

## Glossary

- **Pipeline**: The full sequence of steps from raw data ingestion through model serving.
- **Preprocessor**: The component responsible for encoding, scaling, and null-handling of raw tabular data.
- **Trainer**: The component that trains ML models and logs experiments to MLflow.
- **Evaluator**: The component that computes classification metrics for a trained model.
- **Model_Registry**: The MLflow model registry that stores versioned, named model artifacts.
- **Serving_API**: The FastAPI application that exposes prediction and monitoring endpoints.
- **Drift_Monitor**: The component that computes data drift scores using Evidently AI.
- **Dashboard**: The Streamlit multi-tab web application for visualization and live prediction.
- **DVC**: Data Version Control tool used to version datasets and pipeline stages.
- **MLflow**: Open-source platform for experiment tracking, model registry, and artifact storage.
- **Evidently_AI**: Open-source library for ML model and data monitoring.
- **Reference_Dataset**: The training dataset used as the baseline for drift comparison.
- **Batch_Dataset**: A new dataset submitted for drift comparison against the Reference_Dataset.
- **Drift_Score**: A numeric value in [0, 1] produced by Evidently_AI representing the degree of data drift.
- **Risk_Level**: A categorical label (High, Medium, Low) derived from the churn probability returned by the Serving_API.
- **Params_File**: The `params.yaml` file that is the single source of truth for all hyperparameters.
- **Prediction_Log**: The SQLite database table that records every inference request and its result.

---

## Requirements

### Requirement 1: Data Ingestion and Versioning

**User Story:** As a data scientist, I want raw data to be loaded and versioned with DVC, so that every
pipeline run is reproducible and traceable to a specific dataset version.

#### Acceptance Criteria

1. WHEN the data pipeline stage is executed, THE Preprocessor SHALL load the Telco Churn CSV from
   `data/raw/train.csv` if the file exists.
2. IF `data/raw/train.csv` is not found, THEN THE Preprocessor SHALL generate a synthetic classification
   dataset using `sklearn.datasets.make_classification` with parameters sourced from the Params_File.
3. THE Pipeline SHALL track all files under `data/` using DVC with a local remote configured in `dvc.yaml`.
4. WHEN a DVC pipeline stage completes, THE Pipeline SHALL produce a `data/processed/` directory
   containing the preprocessed train and test splits as separate CSV files.
5. THE Preprocessor SHALL read all pipeline stage parameters exclusively from the Params_File,
   with no hardcoded values in source code.

---

### Requirement 2: Data Preprocessing

**User Story:** As a data scientist, I want raw data to be cleaned and transformed consistently, so that
models receive well-formed feature matrices.

#### Acceptance Criteria

1. WHEN raw tabular data contains categorical columns, THE Preprocessor SHALL apply one-hot encoding
   to those columns.
2. WHEN raw tabular data contains numeric columns, THE Preprocessor SHALL apply standard scaling
   to those columns.
3. IF a column contains null values, THEN THE Preprocessor SHALL impute missing values using the
   strategy specified in the Params_File (e.g., median for numerics, most-frequent for categoricals).
4. THE Preprocessor SHALL split the dataset into train and test sets using the ratio defined in the
   Params_File.
5. THE Preprocessor SHALL persist the fitted preprocessing transformers as serialized artifacts so
   that the Serving_API applies identical transformations at inference time.
6. THE Preprocessor SHALL emit structured log messages at INFO level for each major transformation step.

---

### Requirement 3: Multi-Model Experiment Tracking

**User Story:** As a data scientist, I want three model variants trained and tracked in MLflow, so that
I can compare experiments and audit every run.

#### Acceptance Criteria

1. WHEN the training stage is executed, THE Trainer SHALL train a RandomForest model, a
   LogisticRegression model, and an XGBoost model in the same MLflow experiment.
2. FOR EACH model trained, THE Trainer SHALL log all hyperparameters sourced from the Params_File
   as MLflow run parameters.
3. FOR EACH model trained, THE Trainer SHALL log accuracy, precision, recall, F1 score, and ROC-AUC
   as MLflow run metrics.
4. FOR EACH model trained, THE Trainer SHALL log the serialized model file and the fitted
   Preprocessor artifact to the MLflow run.
5. THE Trainer SHALL emit structured log messages at INFO level for each training and logging step.
6. THE Trainer SHALL read all hyperparameter values exclusively from the Params_File.

---

### Requirement 4: Automated Best-Model Selection

**User Story:** As an ML engineer, I want the best model to be automatically selected and registered,
so that the Serving_API always uses the highest-performing model without manual intervention.

#### Acceptance Criteria

1. WHEN all three models have been trained, THE Evaluator SHALL compare their F1 scores and select
   the model with the highest F1 score as the champion model.
2. WHEN a champion model is identified, THE Evaluator SHALL register it in the Model_Registry under
   a name defined in the Params_File and transition it to the "Production" stage.
3. IF two or more models share the highest F1 score, THEN THE Evaluator SHALL select the model that
   was registered first (lowest MLflow run start time).
4. THE Evaluator SHALL log the selected champion model name, run ID, and F1 score at INFO level.

---

### Requirement 5: Model Serving API

**User Story:** As a software engineer, I want a FastAPI service that serves predictions, so that
downstream applications can consume churn predictions over HTTP.

#### Acceptance Criteria

1. THE Serving_API SHALL expose a `POST /predict` endpoint that accepts a JSON body containing
   customer feature fields.
2. WHEN a valid prediction request is received, THE Serving_API SHALL return a JSON response
   containing `prediction` (0 or 1), `probability` (float in [0, 1]), and `risk_level`
   (one of "High", "Medium", "Low").
3. THE Serving_API SHALL assign `risk_level` as "High" when `probability` >= 0.7, "Medium" when
   `probability` >= 0.4 and < 0.7, and "Low" when `probability` < 0.4.
4. THE Serving_API SHALL expose a `GET /health` endpoint that returns HTTP 200 with a JSON body
   indicating service status and the name of the currently loaded model.
5. THE Serving_API SHALL expose a `GET /metrics` endpoint that returns the champion model's
   accuracy, precision, recall, F1 score, and ROC-AUC as a JSON object.
6. WHEN a prediction is served, THE Serving_API SHALL persist the input features, prediction,
   probability, risk_level, and timestamp to the Prediction_Log (SQLite).
7. IF the champion model artifact cannot be loaded at startup, THEN THE Serving_API SHALL log
   the error at CRITICAL level and return HTTP 503 for all `/predict` requests until the model
   is available.
8. IF a `/predict` request body fails schema validation, THEN THE Serving_API SHALL return
   HTTP 422 with a descriptive error message.
9. THE Serving_API SHALL apply the same fitted Preprocessor artifact used during training to
   every inference request.
10. THE Serving_API SHALL emit structured log messages at INFO level for each request received
    and at ERROR level for any exception during prediction.

---

### Requirement 6: Data Drift Monitoring

**User Story:** As an ML engineer, I want automated data drift detection, so that model degradation
is caught early and retraining is triggered when necessary.

#### Acceptance Criteria

1. WHEN the Drift_Monitor is invoked with a Batch_Dataset, THE Drift_Monitor SHALL compute a
   Drift_Score by comparing the Batch_Dataset against the Reference_Dataset using Evidently_AI.
2. WHEN the Drift_Score exceeds 0.3, THE Drift_Monitor SHALL trigger the retraining pipeline
   and log a WARNING message including the computed Drift_Score.
3. WHEN a drift analysis completes, THE Drift_Monitor SHALL save the Evidently_AI HTML report
   to a path defined in the Params_File.
4. THE Drift_Monitor SHALL return the Drift_Score as a numeric value so that the Serving_API
   `/metrics` endpoint can expose it.
5. IF the Batch_Dataset schema does not match the Reference_Dataset schema, THEN THE Drift_Monitor
   SHALL log an ERROR and return without computing a Drift_Score.
6. THE Drift_Monitor SHALL emit structured log messages at INFO level at the start and end of
   each drift analysis run.

---

### Requirement 7: Streamlit Dashboard

**User Story:** As a stakeholder, I want a multi-tab web dashboard, so that I can monitor model
performance, compare experiments, inspect drift reports, and run live predictions interactively.

#### Acceptance Criteria

1. THE Dashboard SHALL render four tabs: "Model Performance", "Experiment Comparison",
   "Drift Report", and "Live Prediction".
2. WHILE the "Model Performance" tab is active, THE Dashboard SHALL display metric cards for
   accuracy, precision, recall, F1 score, and ROC-AUC of the champion model.
3. WHILE the "Model Performance" tab is active, THE Dashboard SHALL render a ROC curve plot
   and a confusion matrix for the champion model.
4. WHILE the "Experiment Comparison" tab is active, THE Dashboard SHALL display a table of
   all MLflow runs in the experiment, including run name, model type, and all logged metrics.
5. WHILE the "Drift Report" tab is active, THE Dashboard SHALL embed the most recent
   Evidently_AI HTML report using an iframe or equivalent Streamlit component.
6. WHILE the "Live Prediction" tab is active, THE Dashboard SHALL render an input form
   with fields corresponding to the model's expected feature set.
7. WHEN a user submits the Live Prediction form, THE Dashboard SHALL call the Serving_API
   `POST /predict` endpoint and display the returned `prediction`, `probability`, and
   `risk_level` to the user.
8. IF the Serving_API is unreachable when the Live Prediction form is submitted, THEN THE
   Dashboard SHALL display a user-visible error message without crashing.

---

### Requirement 8: Local Runtime Setup

**User Story:** As a developer, I want the system to run directly on my machine without Docker, so
that setup stays simple and easy to debug.

#### Acceptance Criteria

1. THE Pipeline SHALL run locally using Python scripts for MLflow, the FastAPI API, and the
   Streamlit dashboard.
2. THE frontend SHALL run locally via Vite and proxy API requests to the FastAPI service.
3. THE project SHALL document the local startup order for MLflow, preprocessing/training,
   FastAPI, frontend, and Streamlit.
4. THE Pipeline SHALL provide a single `requirements.txt` with all Python dependencies pinned
   to exact versions.

---

### Requirement 9: Code Quality and Observability

**User Story:** As a software engineer, I want consistent code quality standards enforced across
the codebase, so that the project is maintainable and debuggable in production.

#### Acceptance Criteria

1. THE Pipeline SHALL include a docstring on every public function and class describing its
   purpose, parameters, and return values.
2. THE Pipeline SHALL use Python's `logging` module throughout all source files, with no
   bare `print` statements used for operational output.
3. THE Params_File SHALL be the single source of truth for all configurable values including
   hyperparameters, file paths, thresholds, and dataset parameters, with no hardcoded
   equivalents in source code.
4. THE Pipeline SHALL include a `README.md` containing an ASCII architecture diagram, setup
   and run instructions, placeholder sections for MLflow UI screenshots, and full documentation
   of all API endpoints.

---

### Requirement 10: Prediction Logging Round-Trip

**User Story:** As an ML engineer, I want every prediction persisted and retrievable, so that I
can audit model decisions and build monitoring dashboards over historical predictions.

#### Acceptance Criteria

1. WHEN a prediction is written to the Prediction_Log, THE Serving_API SHALL store the input
   features as a JSON-serialized string, the integer prediction, the float probability,
   the risk_level string, and the UTC timestamp.
2. FOR ALL records written to the Prediction_Log, reading the stored JSON-serialized features
   back and deserializing them SHALL produce a dictionary equivalent to the original input
   (round-trip property).
3. THE Serving_API SHALL initialize the Prediction_Log SQLite schema on startup if the table
   does not already exist.
