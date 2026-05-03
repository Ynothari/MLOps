from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def _env_path(name: str, default: str) -> str:
    value = os.getenv(name, default)
    return str((PROJECT_ROOT / value).resolve()) if not Path(value).is_absolute() else value


def load_params() -> dict[str, Any]:
    with PARAMS_PATH.open("r", encoding="utf-8") as fh:
        params = yaml.safe_load(fh)

    params["mlflow"]["tracking_uri"] = os.getenv(
        "MLFLOW_TRACKING_URI",
        params["mlflow"]["tracking_uri"],
    )
    params["serving"]["db_path"] = _env_path("PREDICTION_DB_PATH", params["serving"]["db_path"])
    params["preprocessing"]["preprocessor_path"] = _env_path(
        "PREPROCESSOR_PATH",
        params["preprocessing"]["preprocessor_path"],
    )
    params["data"]["processed_dir"] = _env_path("PROCESSED_DATA_DIR", params["data"]["processed_dir"])
    params["drift"]["report_path"] = _env_path("DRIFT_REPORT_PATH", params["drift"]["report_path"])
    params["training"]["run_manifest_path"] = _env_path(
        "RUN_MANIFEST_PATH",
        params["training"].get("run_manifest_path", "artifacts/run_manifest.json"),
    )
    return params


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)
