"""Measure how fast the API answers, using real test-set transactions."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fraud_detection.api.app import app
from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES

N_REQUESTS = 1000


def main() -> None:
    test = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "test.parquet")
    rows = test[FEATURES].sample(N_REQUESTS, random_state=42).to_dict(orient="records")
    client = TestClient(app)
    client.post("/predict", json=rows[0])  # warm-up: loads the model once

    times_ms = []
    for row in rows:
        start = time.perf_counter()
        response = client.post("/predict", json=row)
        times_ms.append((time.perf_counter() - start) * 1000)
        response.raise_for_status()

    t = np.array(times_ms)
    print(f"{N_REQUESTS} requests to /predict (in-process, prediction + SHAP reasons)")
    print(
        f"mean {t.mean():.1f} ms | median {np.median(t):.1f} ms | p95 {np.percentile(t, 95):.1f} ms"
    )


if __name__ == "__main__":
    main()
