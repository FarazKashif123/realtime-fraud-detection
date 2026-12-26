![CI](https://github.com/FarazKashif123/realtime-fraud-detection/actions/workflows/ci.yml/badge.svg)

# Real-Time Credit Card Fraud Detection

An end-to-end machine learning system that scores card transactions in real time, explains every decision, and is packaged for deployment.


## Dashboard

![Dashboard](reports/figures/dashboard.png)

## Results (test set: the final, unseen time period)

| What | Result |
|---|---|
| PR-AUC (LightGBM, test) | 0.75 |
| Frauds caught (cost-based threshold) | 38 of 52 (73%) |
| False alarms | 18 out of 42,500 legitimate payments |
| Business cost vs default 0.5 cutoff | EUR 1,630 down to EUR 1,490 |
| API latency (laptop, prediction + SHAP) | 31 ms mean, 64 ms p95 |
| Streaming over HTTP (2,046 transactions) | 28 ms mean, 37 ms p95 |
| Load test, 10 concurrent clients (Locust, laptop) | 133 req/s, p50 38 ms, p99 120 ms, 0 failures |

Accuracy is not used: a model that never flags fraud is 99.8% accurate and useless. PR-AUC and frauds caught vs false alarms are the honest metrics here.

## How it works

1. **Data**: 284,807 European card transactions (492 frauds). Checksum-verified download, pandera schema validation, 1,081 duplicates removed.
2. **Split by time** (70/15/15): train on the past, test on the future, like a real bank.
3. **Models**: baselines (logistic regression, random forest), then LightGBM tuned with Optuna (30 trials).
4. **Experiment tracking**: every run logged in MLflow.
5. **Cost-based threshold**: a missed fraud costs EUR 100 and a false alarm EUR 5, so the cutoff minimizes total cost instead of using 0.5.
6. **Explainability**: SHAP values give the top 3 reasons behind every score.
7. **API**: FastAPI /predict endpoint, containerized with Docker (slim image, non-root user, health check).
8. **Streaming simulation**: replays transactions one by one to the live API and measures latency.
9. **Drift monitoring**: PSI per feature; 5 features shifted strongly between training and test periods, which explains the lower test score and is the trigger for retraining.
10. **Dashboard**: Streamlit app to score transactions and see performance and drift.
11. **Quality**: pytest test suite, ruff, GitHub Actions CI on Python 3.11 and 3.12.
12. **Load testing**: Locust with concurrent clients, plus a one-call SHAP fast path. Details in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Tech stack

Python, pandas, pandera, scikit-learn, LightGBM, Optuna, MLflow, SHAP, FastAPI, Docker, Streamlit, Locust, pytest, GitHub Actions

## Run it

    pip install -e ".[dev]"
    fraud-download; fraud-validate; fraud-split
    fraud-train; fraud-threshold
    uvicorn fraud_detection.api.app:app    # API at http://127.0.0.1:8000/docs
    docker compose up --build              # same API in a container
    streamlit run src/fraud_detection/dashboard.py
    fraud-stream --n 2000; fraud-drift

Optional: `fraud-eda` (charts), `fraud-baseline` (baseline models), `fraud-explain` (SHAP importance), `fraud-benchmark` (in-process API latency).

### Example request

    curl -X POST http://127.0.0.1:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"Time": 1000, "Amount": 50, "V14": -5.0, "V10": -2.0}'

The response has `fraud_probability`, `is_fraud`, the `threshold` used and the `top_reasons` behind the score. `Time` and `Amount` are required, any of V1 to V28 left out counts as 0, and unknown field names return a 422 error.

## Limitations

- Features V1 to V28 are anonymized PCA components, so business meaning is limited.
- Only 52 frauds in the test period, so the metrics have wide uncertainty.
- Two days of data: no seasonality, and real fraud patterns change faster than this.

## Dataset

ULB Machine Learning Group, Credit Card Fraud Detection dataset (2013 European cardholders).


