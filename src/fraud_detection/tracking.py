"""Experiment tracking with MLflow.

Every training run is recorded: which model, which settings, which scores,
and the saved model file. Later you can open a dashboard and compare runs
instead of copying numbers from the terminal.
"""

from __future__ import annotations

import mlflow

from fraud_detection.config import PROJECT_ROOT

TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "fraud-detection"


def setup() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)


def log_run(name: str, params: dict, metrics: dict, model_path=None) -> None:
    """Record one model's settings, scores and (optionally) the saved model file."""
    setup()
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if model_path is not None:
            mlflow.log_artifact(str(model_path))
