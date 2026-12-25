FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY backend/app ./app
COPY backend/sql ./sql
COPY frontend/public/data/scenario_zones.geojson ./seed/scenario_zones.geojson
COPY frontend/public/data/scenario_meta.json ./seed/scenario_meta.json
COPY ml/artifacts ./ml_artifacts

ENV SEED_GEOJSON_PATH=/app/seed/scenario_zones.geojson \
    SEED_META_PATH=/app/seed/scenario_meta.json \
    ML_SCORES_PATH=/app/ml_artifacts/susceptibility_scores.json \
    ML_METRICS_PATH=/app/ml_artifacts/susceptibility_metrics.json \
    BIAS_REPORT_PATH=/app/ml_artifacts/imerg_openmeteo_bias.json \
    DATED_AUDIT_PATH=/app/ml_artifacts/dated_events_audit.json

EXPOSE 8000

CMD ["sh", "-c", "python -m app.seed --skip-if-seeded && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
