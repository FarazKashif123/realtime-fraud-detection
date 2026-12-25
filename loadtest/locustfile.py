"""Load test for the fraud scoring API.

Many simulated clients send real test-set transactions to /predict at the same
time, so we can measure throughput (requests per second) and tail latency (p95, p99).

Start the API first, for example with 4 worker processes:
    uvicorn fraud_detection.api.app:app --workers 4
Then, in a second terminal:
    locust -f loadtest/locustfile.py --headless -u 50 -r 10 -t 60s --host http://127.0.0.1:8000 --csv reports/load

-u 50  = 50 simulated clients    -r 10 = add 10 per second    -t 60s = run for 60 seconds
"""

from __future__ import annotations

import random

import pandas as pd
from locust import HttpUser, between, events, task

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.parquet"

# Load 2,000 real transactions once and reuse them as request bodies.
PAYLOADS = (
    pd.read_parquet(TEST_PATH, columns=FEATURES)
    .sample(2000, random_state=42)
    .astype(float)
    .to_dict(orient="records")
)


class CardNetwork(HttpUser):
    """One simulated client that keeps sending transactions."""

    wait_time = between(0.0, 0.05)  # almost no pause: we want to push the API hard

    def on_start(self) -> None:
        # Warm-up request so model loading is not counted as latency.
        self.client.post("/predict", json=PAYLOADS[0], name="warmup")

    @task
    def score_transaction(self) -> None:
        self.client.post("/predict", json=random.choice(PAYLOADS), name="/predict")


@events.quitting.add_listener
def print_summary(environment, **_kwargs) -> None:
    stats = environment.stats.get("/predict", "POST")
    if stats.num_requests:
        print(
            f"\nRESULT: {stats.num_requests} requests, {stats.total_rps:.0f} req/s, "
            f"p50 {stats.get_response_time_percentile(0.50):.0f} ms, "
            f"p95 {stats.get_response_time_percentile(0.95):.0f} ms, "
            f"p99 {stats.get_response_time_percentile(0.99):.0f} ms, "
            f"failures {stats.num_failures}"
        )
