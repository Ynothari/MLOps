from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from config import load_params  # noqa: E402
from evaluate import load_run_manifest  # noqa: E402
from drift_monitor import maybe_trigger_retraining  # noqa: E402
from main import _derive_risk_level, _prediction_probability  # noqa: E402


def test_load_params_applies_env_overrides(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
    monkeypatch.setenv("RUN_MANIFEST_PATH", "tmp/run_manifest.json")

    params = load_params()

    assert params["mlflow"]["tracking_uri"] == "http://mlflow-server:5000"
    assert params["training"]["run_manifest_path"].endswith("tmp\\run_manifest.json") or params["training"]["run_manifest_path"].endswith("tmp/run_manifest.json")


def test_load_run_manifest_reads_json(tmp_path):
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({"run_ids": ["run-a", "run-b"]}), encoding="utf-8")

    params = {"training": {"run_manifest_path": str(manifest)}}

    assert load_run_manifest(params) == ["run-a", "run-b"]


def test_prediction_probability_uses_proba_when_available():
    class Estimator:
        def predict_proba(self, transformed):
            assert transformed.shape == (1, 2)
            return np.array([[0.2, 0.8]])

    prediction, probability = _prediction_probability(Estimator(), np.array([[1.0, 2.0]]))

    assert prediction == 1
    assert probability == 0.8


def test_prediction_probability_falls_back_to_binary_prediction():
    class Estimator:
        def predict(self, transformed):
            assert transformed.shape == (1, 2)
            return np.array([0])

    prediction, probability = _prediction_probability(Estimator(), np.array([[1.0, 2.0]]))

    assert prediction == 0
    assert probability == 0.0


def test_risk_level_thresholds():
    assert _derive_risk_level(0.2) == "Low"
    assert _derive_risk_level(0.5) == "Medium"
    assert _derive_risk_level(0.9) == "High"


def test_retraining_workflow_runs_all_scripts(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(cmd, check):
        calls.append(cmd)
        return None

    monkeypatch.setattr("drift_monitor.subprocess.run", fake_run)

    triggered = maybe_trigger_retraining(0.4, {"drift": {"threshold": 0.3}})

    assert triggered is True
    assert [Path(call[1]).name for call in calls] == [
        "data_preprocessing.py",
        "train.py",
        "evaluate.py",
    ]
