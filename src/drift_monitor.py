"""
drift_monitor.py — Data drift detection using Evidently AI 0.7.x.

Uses the new Snapshot-based API:
  - Report.run() returns a Snapshot
  - Snapshot.dict() gives structured results
  - Snapshot.save_html() saves the HTML report
  - Drift score = share of drifted columns from DriftedColumnsCount metric
"""

from __future__ import annotations

import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from config import load_params

logger = logging.getLogger(__name__)


class SchemaError(Exception):
    """Raised when batch dataset schema does not match the reference schema."""


def run_drift_check(
    reference_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    params: dict,
    target_col: str | None = "target",
) -> dict[str, Any]:
    """Run a full drift check using Evidently AI 0.7.x Snapshot API.

    Args:
        reference_df: Baseline (training) dataset.
        batch_df:     New batch dataset to compare against the reference.
        params:       Full params dict loaded from params.yaml.
        target_col:   Name of the target column to exclude from feature drift.

    Returns:
        dict with keys: drift_detected, drift_score, drifted_features, report_path

    Raises:
        SchemaError: If feature column sets differ between reference and batch.
    """
    logger.info("Starting drift check — reference: %s, batch: %s", reference_df.shape, batch_df.shape)

    # Drop target column for feature-only drift analysis
    ref_feat = reference_df.drop(columns=[target_col], errors="ignore")
    batch_feat = batch_df.drop(columns=[target_col], errors="ignore")

    # Schema validation
    ref_cols   = set(ref_feat.columns)
    batch_cols = set(batch_feat.columns)
    if ref_cols != batch_cols:
        missing = ref_cols - batch_cols
        extra   = batch_cols - ref_cols
        msg = f"Schema mismatch — missing in batch: {missing}, unexpected: {extra}"
        logger.error(msg)
        raise SchemaError(msg)

    # Build and run Evidently report — run() returns a Snapshot in 0.7.x
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_feat, current_data=batch_feat)

    # Save timestamped HTML report
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    reports_dir = Path(params["drift"]["report_path"]).parent
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"drift_report_{ts}.html"
    snapshot.save_html(str(report_path))
    logger.info("Drift HTML report saved to %s", report_path)

    # Parse results from Snapshot.dict()
    result_dict = snapshot.dict()
    metrics_list = result_dict.get("metrics", [])

    drift_score      = 0.0
    drift_detected   = False
    drifted_features: list[str] = []

    for m in metrics_list:
        name  = m.get("metric_name", "")
        value = m.get("value")

        # DriftedColumnsCount gives the overall share
        if "DriftedColumnsCount" in name and isinstance(value, dict):
            drift_score    = float(value.get("share", 0.0))
            drift_detected = drift_score > params["drift"]["threshold"]

        # ValueDrift per column — p-value < 0.05 means drifted
        if "ValueDrift" in name and isinstance(value, (int, float)):
            # Extract column name from metric_name e.g. "ValueDrift(column=feature_0,...)"
            col = _extract_column(name)
            if col and float(value) < 0.05:
                drifted_features.append(col)

    logger.info(
        "Drift check complete — score=%.4f, detected=%s, drifted_features=%d",
        drift_score, drift_detected, len(drifted_features),
    )

    return {
        "drift_detected":   drift_detected,
        "drift_score":      round(drift_score, 6),
        "drifted_features": drifted_features,
        "report_path":      str(report_path),
    }


def _extract_column(metric_name: str) -> str | None:
    """Extract column name from a ValueDrift metric name string."""
    try:
        start = metric_name.index("column=") + len("column=")
        end   = metric_name.index(",", start)
        return metric_name[start:end].strip()
    except (ValueError, IndexError):
        return None


def maybe_trigger_retraining(drift_score: float, params: dict) -> bool:
    """Trigger the full retraining workflow when drift exceeds the threshold.

    Args:
        drift_score: The drift score returned by run_drift_check().
        params:      Full params dict loaded from params.yaml.

    Returns:
        True if retraining was triggered, False otherwise.
    """
    threshold = params["drift"]["threshold"]
    if drift_score <= threshold:
        return False

    logger.warning(
        "Drift score %.4f exceeds threshold %.4f — triggering retraining.",
        drift_score, threshold,
    )

    scripts = [
        Path(__file__).parent / "data_preprocessing.py",
        Path(__file__).parent / "train.py",
        Path(__file__).parent / "evaluate.py",
    ]
    try:
        for script in scripts:
            subprocess.run([sys.executable, str(script)], check=True)
        logger.info("Retraining workflow completed successfully.")
    except subprocess.CalledProcessError as exc:
        logger.error("Retraining workflow failed with return code %d: %s", exc.returncode, exc)
        return False

    return True


def check_drift_from_dataframes(
    reference_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    params: dict,
    target_col: str | None = "target",
    trigger_retraining: bool = True,
) -> dict[str, Any]:
    """Run drift check and optionally trigger retraining.

    Args:
        reference_df:       Baseline dataset.
        batch_df:           Incoming batch dataset.
        params:             Params dict from params.yaml.
        target_col:         Target column name (excluded from drift analysis).
        trigger_retraining: Whether to call maybe_trigger_retraining on high drift.

    Returns:
        Summary dict from run_drift_check, augmented with retraining_triggered (bool).
    """
    summary = run_drift_check(reference_df, batch_df, params, target_col=target_col)

    retrained = False
    if trigger_retraining:
        retrained = maybe_trigger_retraining(summary["drift_score"], params)

    summary["retraining_triggered"] = retrained
    return summary


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    _root = Path(__file__).parent.parent
    _params = load_params()

    _ref   = pd.read_csv(_root / "data/processed/train_processed.csv")
    _batch = pd.read_csv(_root / "data/processed/test_processed.csv")

    _summary = check_drift_from_dataframes(_ref, _batch, _params)
    print(json.dumps(_summary, indent=2))
