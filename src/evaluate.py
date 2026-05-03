"""
evaluate.py — Champion model selection and metric computation.

Implements the evaluation pipeline for the MLFlowOps churn prediction system:
  - compute_metrics: compute classification metrics for a trained model on a test set
  - select_champion: compare F1 scores across MLflow runs, register the best model,
                     and transition it to the Production stage in the Model Registry
"""

import logging
from pathlib import Path
import json

import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import load_params

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# ---------------------------------------------------------------------------
# Task 5.1 — compute_metrics
# ---------------------------------------------------------------------------

def compute_metrics(model, X_test, y_test) -> dict:
    """Compute classification metrics for a trained model on a test set.

    Args:
        model:   A fitted scikit-learn compatible estimator with predict() and
                 predict_proba() methods.
        X_test:  Test feature matrix.
        y_test:  True test labels.

    Returns:
        A dict with keys: accuracy, precision, recall, f1, roc_auc.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    return metrics


# ---------------------------------------------------------------------------
# Task 5.2 — select_champion
# ---------------------------------------------------------------------------

def select_champion(run_ids: list[str], params: dict) -> str:
    """Compare F1 scores across MLflow runs, register the best model in the
    Model Registry, and transition it to the Production stage.

    Tie-breaking rule: when two or more runs share the highest F1 score, the
    run with the smallest start_time (earliest) is selected.

    Args:
        run_ids: List of MLflow run_id strings to compare.
        params:  Full params dict loaded from params.yaml.

    Returns:
        The winning run_id string.
    """
    tracking_uri = params["mlflow"]["tracking_uri"]
    model_name = params["evaluation"]["champion_model_name"]

    logger.info("Setting MLflow tracking URI: %s", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()

    if not run_ids:
        raise ValueError("No run IDs provided for champion selection.")

    # Collect (f1, start_time, run_id) for each run
    run_scores = []
    for run_id in run_ids:
        run = client.get_run(run_id)
        f1 = run.data.metrics["f1"]
        start_time = run.info.start_time  # milliseconds epoch
        run_scores.append((f1, start_time, run_id))
        logger.info("Run %s — f1=%.4f, start_time=%d", run_id, f1, start_time)

    # Sort: highest f1 first, then earliest start_time for ties
    run_scores.sort(key=lambda x: (-x[0], x[1]))
    best_f1, best_start_time, best_run_id = run_scores[0]

    logger.info(
        "Champion selected — run_id=%s, f1=%.4f, start_time=%d",
        best_run_id, best_f1, best_start_time,
    )

    # Build the model artifact source URI
    model_source = f"runs:/{best_run_id}/model"

    # Register the model — create the registered model if it doesn't exist yet
    try:
        client.create_registered_model(model_name)
        logger.info("Created new registered model: %s", model_name)
    except mlflow.exceptions.MlflowException as exc:
        # Model already exists — that's fine
        logger.info("Registered model '%s' already exists: %s", model_name, exc)

    # Create a new model version from the winning run
    model_version = client.create_model_version(
        name=model_name,
        source=model_source,
        run_id=best_run_id,
    )
    version_number = model_version.version
    logger.info(
        "Created model version %s for '%s' from run_id=%s",
        version_number, model_name, best_run_id,
    )

    # Transition the new version to Production
    client.transition_model_version_stage(
        name=model_name,
        version=version_number,
        stage="Production",
    )
    logger.info(
        "Transitioned '%s' version %s to Production stage.",
        model_name, version_number,
    )

    # Log champion summary at INFO level
    logger.info(
        "Champion model: name=%s, run_id=%s, f1=%.4f",
        model_name, best_run_id, best_f1,
    )

    return best_run_id


def load_run_manifest(params: dict) -> list[str]:
    manifest_path = Path(params["training"]["run_manifest_path"])
    if not manifest_path.exists():
        logger.warning("Run manifest not found at %s", manifest_path)
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_ids = [run_id for run_id in manifest.get("run_ids", []) if run_id]
    logger.info("Loaded %d run_ids from %s", len(run_ids), manifest_path)
    return run_ids


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    params = load_params()
    run_ids = load_run_manifest(params)

    if run_ids:
        logger.info("=== Starting evaluation pipeline ===")
        champion_run_id = select_champion(run_ids, params)
        logger.info("=== Evaluation pipeline complete. Champion run_id: %s ===", champion_run_id)
    else:
        logger.info("No run_ids provided — skipping champion selection.")
