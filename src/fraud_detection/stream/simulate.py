"""Replay test transactions to the live API, one by one, like a card network would.

Start the API first (in another terminal):
    uvicorn fraud_detection.api.app:app
Then run:
    fraud-stream --n 2000

Every transaction is sent in time order. Alerts are printed as they happen and
a summary (frauds caught, false alarms, end-to-end latency) is saved at the end.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import requests

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES, TARGET

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.parquet"
REPORT_PATH = PROJECT_ROOT / "reports" / "stream_results.json"

log = logging.getLogger(__name__)


def summarize(y_true: list[int], y_pred: list[bool], latencies_ms: list[float]) -> dict:
    """Turn the stream's decisions and timings into one summary."""
    y_true_arr = np.asarray(y_true, dtype=bool)
    y_pred_arr = np.asarray(y_pred, dtype=bool)
    lat = np.asarray(latencies_ms, dtype=float)
    return {
        "transactions": int(len(y_true_arr)),
        "frauds_in_stream": int(y_true_arr.sum()),
        "alerts": int(y_pred_arr.sum()),
        "frauds_caught": int((y_true_arr & y_pred_arr).sum()),
        "false_alarms": int((~y_true_arr & y_pred_arr).sum()),
        "frauds_missed": int((y_true_arr & ~y_pred_arr).sum()),
        "latency_mean_ms": round(float(lat.mean()), 1),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 1),
    }


def pick_stream(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """First n transactions in time order, plus every fraud of the test set so the demo has some."""
    df = df.sort_values("Time")
    head = df.iloc[:n]
    frauds = df[df[TARGET] == 1]
    return pd.concat([head, frauds]).drop_duplicates().sort_values("Time")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2000, help="normal transactions to send")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    stream = pick_stream(pd.read_parquet(TEST_PATH), args.n)
    log.info("Streaming %d transactions to %s/predict ...", len(stream), args.url)

    session = requests.Session()  # reuse one connection, like a real client

    # Warm-up: the API loads the model on its first request, which can take a few
    # seconds. Send one request first so that load time is not counted as latency.
    first = {f: float(stream.iloc[0][f]) for f in FEATURES}
    session.post(f"{args.url}/predict", json=first, timeout=120).raise_for_status()

    y_true, y_pred, latencies = [], [], []
    for _, row in stream.iterrows():
        payload = {f: float(row[f]) for f in FEATURES}
        start = time.perf_counter()
        resp = session.post(f"{args.url}/predict", json=payload, timeout=30)
        latencies.append((time.perf_counter() - start) * 1000)
        resp.raise_for_status()
        result = resp.json()

        y_true.append(int(row[TARGET]))
        y_pred.append(result["is_fraud"])
        if result["is_fraud"]:
            truth = "REAL FRAUD" if row[TARGET] == 1 else "false alarm"
            top = result["top_reasons"][0]["feature"]
            log.info(
                "ALERT t=%.0f amount=%.2f score=%.3f (%s, top reason %s)",
                row["Time"],
                row["Amount"],
                result["fraud_probability"],
                truth,
                top,
            )

    summary = summarize(y_true, y_pred, latencies)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
