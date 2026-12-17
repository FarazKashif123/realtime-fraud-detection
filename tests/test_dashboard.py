from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fraud_detection.config import PROJECT_ROOT

APP = Path(__file__).resolve().parents[1] / "src" / "fraud_detection" / "dashboard.py"
NEEDED = [
    PROJECT_ROOT / "models" / "lgbm.joblib",
    PROJECT_ROOT / "data" / "processed" / "test.parquet",
    PROJECT_ROOT / "reports" / "drift_report.json",
]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs trained model and data")
def test_dashboard_runs_without_errors():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].label == "Fraud probability"
