# Image that serves the fraud model as a web API.
FROM python:3.12-slim

# LightGBM needs the OpenMP library at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install only what the API needs (no MLflow, Optuna or test tools) to keep the image small.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Code, config, trained model and the chosen threshold.
COPY src/ src/
COPY configs/ configs/
COPY models/lgbm.joblib models/lgbm.joblib
COPY reports/threshold_results.json reports/threshold_results.json

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

# Run as a normal user, not root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "fraud_detection.api.app:app", "--host", "0.0.0.0", "--port", "8000"]