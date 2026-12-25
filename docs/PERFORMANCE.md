# Performance and load testing

## Setup

- API: `uvicorn fraud_detection.api.app:app --workers 4`, every request returns the score plus the top 3 SHAP reasons.
- Load: Locust (`loadtest/locustfile.py`) replays 2,000 real test-set transactions with almost no pause between requests.
- Machine: Windows laptop. Locust runs on the same machine, so the load generator and the API share the CPU. This is a pessimistic setup.

## Optimisation: one model call per request

Before: every request built a one-row pandas DataFrame, ran `predict_proba`, then ran the trees a second time for SHAP (`pred_contrib=True`).

After: `score_and_explain()` builds a NumPy array and makes a single `booster.predict(..., pred_contrib=True)` call. The SHAP values plus the bias term sum to the raw score (log-odds), so the probability is `sigmoid(sum)`. A unit test checks that it matches `predict_proba` to 1e-9.

## Results (laptop, 60 s per run, 0 failures in every run)

| Run | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|
| 10 clients, before | 129 req/s | 45 ms | 76 ms | 110 ms |
| 10 clients, after | 133 req/s | 38 ms | 78 ms | 120 ms |
| 50 clients, before | 147 req/s | 250 ms | 380 ms | 480 ms |
| 50 clients, after | 117 req/s | 260 ms | 430 ms | 540 ms |

On a Linux machine (2 workers, 10 clients, 20 s) the same change went from 189 to 274 req/s and p99 from 50 ms to 17 ms.

## What this shows

- On the laptop, throughput stays around 120 to 150 req/s whatever the API code does. The bottleneck is the shared CPU (Locust plus 4 workers), not the model.
- At 50 clients the API is saturated, and latency is mostly time spent waiting in the queue (about 50 clients / 130 req/s = 0.4 s).
- The fastest single request dropped from 19 ms to 12 ms, so the per-request work did get cheaper.

## Next steps

- Run Locust on a separate machine to measure the API alone.
- Run the Docker image with CPU limits to get a number that is reproducible per core.
