# UI image: no model libraries. It renders baked JSON and forwards predictions to the KServe
# endpoints over HTTP, so it stays ~120 MB and cannot disagree with what is deployed.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install fastapi==0.115.0 "uvicorn[standard]==0.30.6"

COPY ui ./ui

EXPOSE 8080
CMD ["python", "-m", "ui.app"]
