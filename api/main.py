"""
api/main.py — FastAPI serving layer for the MLFlowOps churn prediction pipeline.

Exposes three endpoints:
  - POST /predict  : run inference on a single customer record
  - GET  /health   : liveness check with loaded model name
  - GET  /metrics  : champion model metrics + latest drift score

All configuration is sourced from params.yaml (no hardcoded values).
"""

from __future__ import annotations

import io
import json
import logging
import os
import sqlite3
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import load_params  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level globals (mutated at startup)
# ---------------------------------------------------------------------------

model = None                        # mlflow.pyfunc loaded model
preprocessor = None                 # fitted sklearn Pipeline
model_loaded: bool = False
model_name_loaded: str = ""
model_version_loaded: str = ""
drift_score_cache: Optional[float] = None  # updated by drift monitor
runtime_params: dict[str, Any] = {}

# ---------------------------------------------------------------------------
# Task 7.1 — Pydantic models
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """Input schema for POST /predict.

    Contains the 20 synthetic dataset features (feature_0 … feature_19).
    FastAPI/Pydantic returns HTTP 422 automatically when validation fails.
    """

    feature_0: float
    feature_1: float
    feature_2: float
    feature_3: float
    feature_4: float
    feature_5: float
    feature_6: float
    feature_7: float
    feature_8: float
    feature_9: float
    feature_10: float
    feature_11: float
    feature_12: float
    feature_13: float
    feature_14: float
    feature_15: float
    feature_16: float
    feature_17: float
    feature_18: float
    feature_19: float


class PredictResponse(BaseModel):
    """Output schema for POST /predict."""

    prediction: int          # 0 or 1
    probability: float       # [0.0, 1.0]
    risk_level: str          # "High" | "Medium" | "Low"


class HealthResponse(BaseModel):
    """Output schema for GET /health."""

    status: str
    model_name: str


class MetricsResponse(BaseModel):
    """Output schema for GET /metrics."""

    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc: Optional[float] = None
    drift_score: Optional[float] = None


class DriftCheckResponse(BaseModel):
    """Output schema for POST /drift-check."""

    drift_detected: bool
    drift_score: float
    drifted_features: list
    report_path: str
    retraining_triggered: bool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _derive_risk_level(probability: float) -> str:
    """Derive risk level from churn probability.

    Args:
        probability: Float in [0.0, 1.0].

    Returns:
        "High" if probability >= 0.7, "Medium" if 0.4 <= probability < 0.7,
        "Low" if probability < 0.4.
    """
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


def _prediction_probability(estimator: Any, transformed: Any) -> tuple[int, float]:
    if hasattr(estimator, "predict_proba"):
        proba_arr = estimator.predict_proba(transformed)
        probability = float(proba_arr[0][1])
        prediction = int(np.argmax(proba_arr[0]))
        return prediction, probability

    prediction_raw = estimator.predict(transformed)
    prediction = int(prediction_raw[0])
    return prediction, 1.0 if prediction == 1 else 0.0


def _latest_model_version(client: MlflowClient, model_name: str):
    versions = client.get_latest_versions(model_name, stages=["Production"])
    if not versions:
        raise RuntimeError(f"No Production version found for model '{model_name}'")
    return versions[0]


def _load_registered_estimator(client: MlflowClient, model_name: str):
    version = _latest_model_version(client, model_name)
    run = client.get_run(version.run_id)
    model_variant = run.data.tags.get("model_variant") or run.data.params.get("model_name")
    source = version.source

    if model_variant == "xgboost":
        estimator = mlflow.xgboost.load_model(source)
    else:
        estimator = mlflow.sklearn.load_model(source)

    return estimator, version


def _init_db(db_path: str) -> None:
    """Initialize the SQLite prediction_logs table if it does not exist.

    Args:
        db_path: Filesystem path to the SQLite database file.
    """
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                features    TEXT    NOT NULL,
                prediction  INTEGER NOT NULL,
                probability REAL    NOT NULL,
                risk_level  TEXT    NOT NULL,
                timestamp   TEXT    NOT NULL
            )
            """
        )
        conn.commit()
        logger.info("SQLite prediction_logs table initialized at %s", db_path)
    finally:
        conn.close()


def _log_prediction(
    db_path: str,
    features: dict,
    prediction: int,
    probability: float,
    risk_level: str,
) -> None:
    """Persist a prediction record to SQLite (best-effort; errors are logged, not raised).

    Args:
        db_path:     Path to the SQLite database.
        features:    Original input feature dict.
        prediction:  Integer prediction (0 or 1).
        probability: Churn probability float.
        risk_level:  Derived risk level string.
    """
    try:
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                """
                INSERT INTO prediction_logs
                    (features, prediction, probability, risk_level, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    json.dumps(features),
                    prediction,
                    probability,
                    risk_level,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        logger.error("SQLite write failure (prediction not persisted): %s", exc)


# ---------------------------------------------------------------------------
# Task 7.2 — Startup / lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager — runs startup logic before yield."""
    global model, preprocessor, model_loaded, model_name_loaded, model_version_loaded, runtime_params

    params = load_params()
    runtime_params = params
    tracking_uri = params["mlflow"]["tracking_uri"]
    champion_model_name = params["evaluation"]["champion_model_name"]
    preprocessor_path = params["preprocessing"]["preprocessor_path"]
    db_path = params["serving"]["db_path"]

    # --- Load champion model from MLflow Model Registry (Production stage) ---
    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()
        model, version = _load_registered_estimator(client, champion_model_name)
        model_name_loaded = champion_model_name
        model_version_loaded = str(version.version)
        logger.info("Champion model loaded successfully: %s", champion_model_name)
    except Exception as exc:  # noqa: BLE001
        logger.critical(
            "CRITICAL: Failed to load champion model '%s' from MLflow: %s",
            champion_model_name,
            exc,
        )
        model = None
        model_loaded = False
        model_name_loaded = ""
        model_version_loaded = ""

    # --- Load fitted preprocessor artifact ---
    if model is not None:
        try:
            logger.info("Loading preprocessor from %s", preprocessor_path)
            preprocessor = joblib.load(preprocessor_path)
            model_loaded = True
            logger.info("Preprocessor loaded successfully.")
        except Exception as exc:  # noqa: BLE001
            logger.critical(
                "CRITICAL: Failed to load preprocessor from '%s': %s",
                preprocessor_path,
                exc,
            )
            preprocessor = None
            model_loaded = False

    # --- Initialize SQLite schema ---
    _init_db(db_path)

    yield  # application runs here

    logger.info("API shutting down.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="MLFlowOps Serving API",
    description="Real-time churn prediction endpoint backed by the MLflow champion model.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Task 7.3 — POST /predict
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Run inference on a single customer record.

    Validates the request body (HTTP 422 on schema failure via Pydantic),
    applies the fitted preprocessor, runs the champion model, derives
    risk_level from probability thresholds, persists the result to SQLite,
    and returns a PredictResponse.

    Args:
        request: Validated PredictRequest containing feature_0 … feature_19.

    Returns:
        PredictResponse with prediction, probability, and risk_level.

    Raises:
        HTTPException 503: If the model or preprocessor failed to load at startup.
        HTTPException 500: On any unexpected inference error.
    """
    logger.info("POST /predict received")

    if not model_loaded or model is None or preprocessor is None:
        logger.error("POST /predict called but model is not available (model_loaded=%s)", model_loaded)
        raise HTTPException(
            status_code=503,
            detail="Model is not available. Check startup logs for details.",
        )

    db_path = runtime_params["serving"]["db_path"]

    try:
        features_dict = request.model_dump()

        input_df = pd.DataFrame([features_dict])

        # Apply the same preprocessor used during training
        transformed = preprocessor.transform(input_df)

        prediction, probability = _prediction_probability(model, transformed)

        risk_level = _derive_risk_level(probability)

        logger.info(
            "Prediction complete — prediction=%d, probability=%.4f, risk_level=%s",
            prediction,
            probability,
            risk_level,
        )

        _log_prediction(db_path, features_dict, prediction, probability, risk_level)

        return PredictResponse(
            prediction=prediction,
            probability=probability,
            risk_level=risk_level,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error during prediction: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Task 7.4 — GET /health
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service liveness status and the name of the currently loaded model.

    Returns:
        HealthResponse with status "ok" (model loaded) or "degraded" (model unavailable).
    """
    status = "ok" if model_loaded else "degraded"
    logger.info("GET /health — status=%s, model_name=%s", status, model_name_loaded)
    return HealthResponse(status=status, model_name=model_name_loaded)


# ---------------------------------------------------------------------------
# Task 7.5 — GET /metrics
# ---------------------------------------------------------------------------

@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    """Return champion model metrics and the latest drift score.

    Fetches accuracy, precision, recall, f1, and roc_auc from the MLflow run
    associated with the Production model version. Returns drift_score from the
    module-level cache (None if drift has not yet been computed).

    Returns:
        MetricsResponse with model metrics and optional drift_score.
    """
    logger.info("GET /metrics called")

    tracking_uri = runtime_params["mlflow"]["tracking_uri"]
    champion_model_name = runtime_params["evaluation"]["champion_model_name"]

    run_metrics: dict = {}

    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()

        # Find the Production version of the champion model
        version = _latest_model_version(client, champion_model_name)
        if version:
            run_id = version.run_id
            run = client.get_run(run_id)
            run_metrics = {
                k: v
                for k, v in run.data.metrics.items()
                if k in {"accuracy", "precision", "recall", "f1", "roc_auc"}
            }
            logger.info("Fetched metrics for champion model run_id=%s: %s", run_id, run_metrics)
        else:
            logger.warning("No Production version found for model '%s'", champion_model_name)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to fetch champion model metrics from MLflow: %s", exc)

    return MetricsResponse(
        accuracy=run_metrics.get("accuracy"),
        precision=run_metrics.get("precision"),
        recall=run_metrics.get("recall"),
        f1=run_metrics.get("f1"),
        roc_auc=run_metrics.get("roc_auc"),
        drift_score=drift_score_cache,
    )


# ---------------------------------------------------------------------------
# GET /runs  — list all MLflow runs for the experiment
# ---------------------------------------------------------------------------

@app.get("/runs")
def runs() -> list:
    """Return all MLflow runs for the configured experiment.

    Returns:
        List of run dicts with run_id, run_name, status, start_time,
        metrics, params, and tags.
    """
    logger.info("GET /runs called")
    tracking_uri = runtime_params["mlflow"]["tracking_uri"]
    experiment_name = runtime_params["training"]["experiment_name"]

    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            return []
        all_runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
        )
        return [
            {
                "run_id":    r.info.run_id,
                "run_name":  r.info.run_name or r.data.tags.get("mlflow.runName", ""),
                "status":    r.info.status,
                "start_time": r.info.start_time,
                "metrics":   dict(r.data.metrics),
                "params":    dict(r.data.params),
                "tags":      {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
            }
            for r in all_runs
        ]
    except Exception as exc:
        logger.error("Failed to fetch runs: %s", exc)
        return []


# ---------------------------------------------------------------------------
# GET /prediction-logs  — recent prediction history
# ---------------------------------------------------------------------------

@app.get("/prediction-logs")
def prediction_logs(limit: int = 50) -> list:
    """Return the most recent prediction log entries from SQLite."""
    db_path = runtime_params["serving"]["db_path"]
    try:
        conn = sqlite3.connect(db_path)
        rows = conn.execute(
            "SELECT id, features, prediction, probability, risk_level, timestamp "
            "FROM prediction_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        return [
            {"id": r[0], "features": json.loads(r[1]), "prediction": r[2],
             "probability": r[3], "risk_level": r[4], "timestamp": r[5]}
            for r in rows
        ]
    except Exception as exc:
        logger.error("Failed to fetch prediction logs: %s", exc)
        return []


# ---------------------------------------------------------------------------
# GET /model-info  — champion model registry info
# ---------------------------------------------------------------------------

@app.get("/model-info")
def model_info() -> dict:
    """Return champion model registry metadata."""
    tracking_uri = runtime_params["mlflow"]["tracking_uri"]
    champion_model_name = runtime_params["evaluation"]["champion_model_name"]
    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()
        version = _latest_model_version(client, champion_model_name)
        if not version:
            return {}
        run = client.get_run(version.run_id)
        return {
            "name": version.name,
            "version": version.version,
            "stage": version.current_stage,
            "run_id": version.run_id,
            "run_name": run.info.run_name or "",
            "created_at": version.creation_timestamp,
            "updated_at": version.last_updated_timestamp,
            "params": dict(run.data.params),
            "metrics": dict(run.data.metrics),
        }
    except Exception as exc:
        logger.error("Failed to fetch model info: %s", exc)
        return {}


# ---------------------------------------------------------------------------
# GET /stats  — aggregate prediction statistics
# ---------------------------------------------------------------------------

@app.get("/stats")
def stats() -> dict:
    """Return aggregate stats from the prediction log."""
    db_path = runtime_params["serving"]["db_path"]
    try:
        conn = sqlite3.connect(db_path)
        total = conn.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0]
        churns = conn.execute("SELECT COUNT(*) FROM prediction_logs WHERE prediction=1").fetchone()[0]
        by_risk = conn.execute(
            "SELECT risk_level, COUNT(*) FROM prediction_logs GROUP BY risk_level"
        ).fetchall()
        avg_prob = conn.execute("SELECT AVG(probability) FROM prediction_logs").fetchone()[0]
        conn.close()
        return {
            "total_predictions": total,
            "churn_count": churns,
            "retain_count": total - churns,
            "churn_rate": round(churns / total, 4) if total else 0,
            "avg_probability": round(avg_prob or 0, 4),
            "by_risk": {r[0]: r[1] for r in by_risk},
        }
    except Exception as exc:
        logger.error("Failed to fetch stats: %s", exc)
        return {}


# ---------------------------------------------------------------------------
# POST /drift-check
# ---------------------------------------------------------------------------

@app.post("/drift-check", response_model=DriftCheckResponse)
async def drift_check(file: UploadFile = File(...)) -> DriftCheckResponse:
    """Run a drift check by comparing an uploaded CSV batch against the reference dataset.

    Accepts a multipart CSV upload, loads the reference training data, runs
    DataDrift + TargetDrift analysis via Evidently AI, and optionally triggers
    retraining when drift exceeds the configured threshold.

    Args:
        file: Uploaded CSV file containing the batch dataset to compare.

    Returns:
        DriftCheckResponse with drift_detected, drift_score, drifted_features,
        report_path, and retraining_triggered.

    Raises:
        HTTPException 400: If the uploaded file is not valid CSV.
        HTTPException 500: On any unexpected error during drift analysis.
    """
    logger.info("POST /drift-check received — filename=%s", file.filename)

    # Lazy import to avoid circular dependency at module load time
    _src = os.path.join(os.path.dirname(__file__), "..", "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)
    from drift_monitor import check_drift_from_dataframes, SchemaError  # noqa: PLC0415

    params = runtime_params
    ref_path = os.path.join(params["data"]["processed_dir"], "train_processed.csv")

    # --- Load reference dataset ---
    if not os.path.exists(ref_path):
        raise HTTPException(
            status_code=500,
            detail=f"Reference dataset not found at '{ref_path}'. Run the preprocessing stage first.",
        )

    try:
        reference_df = pd.read_csv(ref_path)
    except Exception as exc:
        logger.error("Failed to load reference dataset: %s", exc)
        raise HTTPException(status_code=500, detail=f"Could not load reference dataset: {exc}") from exc

    # --- Parse uploaded CSV ---
    try:
        contents = await file.read()
        batch_df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as exc:
        logger.error("Failed to parse uploaded CSV: %s", exc)
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    logger.info(
        "Batch CSV parsed — rows=%d, cols=%d", len(batch_df), len(batch_df.columns)
    )

    # --- Run drift check ---
    try:
        summary = check_drift_from_dataframes(
            reference_df=reference_df,
            batch_df=batch_df,
            params=params,
            target_col="target",
            trigger_retraining=True,
        )
    except SchemaError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Drift check failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Drift check failed: {exc}") from exc

    # Update the module-level drift score cache so /metrics reflects it
    global drift_score_cache
    drift_score_cache = summary["drift_score"]

    logger.info(
        "Drift check complete — score=%.4f, detected=%s, retraining=%s",
        summary["drift_score"],
        summary["drift_detected"],
        summary["retraining_triggered"],
    )

    return DriftCheckResponse(**summary)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    _params = load_params()
    uvicorn.run(
        "main:app",
        host=_params["serving"]["host"],
        port=_params["serving"]["port"],
        reload=False,
    )
