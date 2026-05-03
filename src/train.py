"""
train.py — Multi-model training with MLflow experiment tracking.

Implements the training pipeline for the MLFlowOps churn prediction system:
  - train_model: train a single model variant and log all params/metrics/artifacts to MLflow
  - run_training: orchestrate training of all three model variants
"""

import json
import logging
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from config import load_params

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# ---------------------------------------------------------------------------
# Task 4.1 — train_model
# ---------------------------------------------------------------------------

def train_model(
    model_name: str,
    X_train,
    y_train,
    X_test,
    y_test,
    params: dict,
    experiment_id: str,
) -> str:
    """Train a single model variant and log all params/metrics/artifacts to MLflow.

    Instantiates the correct estimator (RandomForest / LogisticRegression / XGBoost)
    using hyperparameters from params, fits it on the training data, evaluates on the
    test data, and logs everything to the specified MLflow experiment.

    Args:
        model_name:     One of "random_forest", "logistic_regression", "xgboost".
        X_train:        Training feature matrix.
        y_train:        Training labels.
        X_test:         Test feature matrix.
        y_test:         Test labels.
        params:         Full params dict loaded from params.yaml.
        experiment_id:  MLflow experiment ID to log the run under.

    Returns:
        The MLflow run_id string for the completed run.

    Raises:
        ValueError: If model_name is not one of the three supported variants.
    """
    model_params = params["training"]["models"][model_name]
    preprocessor_path = Path(params["preprocessing"]["preprocessor_path"])

    logger.info("Starting training for model: %s", model_name)
    logger.info("Hyperparameters: %s", model_params)

    # Instantiate the correct estimator
    if model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=model_params["n_estimators"],
            max_depth=model_params["max_depth"],
            random_state=params["data"]["random_state"],
        )
    elif model_name == "logistic_regression":
        model = LogisticRegression(
            C=model_params["C"],
            max_iter=model_params["max_iter"],
            random_state=params["data"]["random_state"],
        )
    elif model_name == "xgboost":
        model = XGBClassifier(
            n_estimators=model_params["n_estimators"],
            learning_rate=model_params["learning_rate"],
            max_depth=model_params["max_depth"],
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=params["data"]["random_state"],
        )
    else:
        raise ValueError(
            f"Unsupported model_name '{model_name}'. "
            "Expected one of: random_forest, logistic_regression, xgboost."
        )

    with mlflow.start_run(experiment_id=experiment_id, run_name=model_name) as run:
        run_id = run.info.run_id
        logger.info("MLflow run started: run_id=%s, model=%s", run_id, model_name)
        mlflow.set_tag("model_variant", model_name)

        # Fit the model
        logger.info("Fitting %s on %d training samples.", model_name, len(X_train))
        model.fit(X_train, y_train)
        logger.info("Model fitting complete for %s.", model_name)

        # Log hyperparameters
        logger.info("Logging hyperparameters to MLflow for %s.", model_name)
        mlflow.log_params(model_params)

        # Compute metrics on test set
        logger.info("Computing evaluation metrics for %s.", model_name)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }
        logger.info(
            "Metrics for %s — accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f, roc_auc=%.4f",
            model_name,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["roc_auc"],
        )

        # Log metrics
        mlflow.log_metrics(metrics)
        logger.info("Metrics logged to MLflow for %s.", model_name)

        # Log model artifact
        logger.info("Logging model artifact for %s.", model_name)
        if model_name == "xgboost":
            mlflow.xgboost.log_model(model, artifact_path="model")
        else:
            mlflow.sklearn.log_model(model, artifact_path="model")
        logger.info("Model artifact logged for %s.", model_name)

        # Log preprocessor artifact
        logger.info("Logging preprocessor artifact from %s.", preprocessor_path)
        mlflow.log_artifact(str(preprocessor_path), artifact_path="preprocessor")
        logger.info("Preprocessor artifact logged for %s.", model_name)

        logger.info("MLflow run complete: run_id=%s, model=%s", run_id, model_name)

    return run_id


# ---------------------------------------------------------------------------
# Task 4.2 — run_training
# ---------------------------------------------------------------------------

def _write_run_manifest(run_ids: list[str], params: dict) -> Path:
    manifest_path = Path(params["training"]["run_manifest_path"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"experiment_name": params["training"]["experiment_name"], "run_ids": run_ids}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Run manifest written to %s", manifest_path)
    return manifest_path


def run_training(params: dict) -> list:
    """Train all three model variants and return their MLflow run IDs.

    Sets the MLflow tracking URI and experiment from params, loads the processed
    train/test data from data/processed/, and calls train_model for each of the
    three model variants: random_forest, logistic_regression, xgboost.

    Args:
        params: Full params dict loaded from params.yaml.

    Returns:
        List of MLflow run_id strings, one per model variant, in the order:
        [random_forest_run_id, logistic_regression_run_id, xgboost_run_id].
    """
    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["training"]["experiment_name"]
    processed_dir = Path(params["data"]["processed_dir"])

    logger.info("Setting MLflow tracking URI: %s", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    logger.info("Setting MLflow experiment: %s", experiment_name)
    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id
    logger.info("Using experiment_id: %s", experiment_id)

    # Load processed train and test data
    train_path = processed_dir / "train_processed.csv"
    test_path = processed_dir / "test_processed.csv"

    logger.info("Loading processed training data from %s", train_path)
    train_df = pd.read_csv(train_path)
    logger.info("Loading processed test data from %s", test_path)
    test_df = pd.read_csv(test_path)

    target_col = "target"
    X_train = train_df.drop(columns=[target_col]).values
    y_train = train_df[target_col].values
    X_test = test_df.drop(columns=[target_col]).values
    y_test = test_df[target_col].values

    logger.info(
        "Data loaded — train: %d rows, test: %d rows, features: %d",
        len(X_train), len(X_test), X_train.shape[1],
    )

    model_names = ["random_forest", "logistic_regression", "xgboost"]
    run_ids = []

    for model_name in model_names:
        logger.info("=== Training model: %s ===", model_name)
        run_id = train_model(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            params=params,
            experiment_id=experiment_id,
        )
        run_ids.append(run_id)
        logger.info("Completed training for %s — run_id=%s", model_name, run_id)

    logger.info("All models trained. run_ids: %s", run_ids)
    _write_run_manifest(run_ids, params)
    return run_ids


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("=== Starting training pipeline ===")
    params = load_params()
    run_ids = run_training(params)
    logger.info("=== Training pipeline complete. run_ids: %s ===", run_ids)
