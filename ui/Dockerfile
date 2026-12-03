# The UI is a thin FastAPI app: no torch, no lightgbm, no mlflow. It renders the docs pages
# from baked JSON and forwards predictions to the KServe endpoint over HTTP, so the image stays
# ~120 MB instead of the 1.2 GB training image and there is no second copy of the model to drift.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install fastapi==0.165.0 uvicorn==0.54.0 pydantic==2.14.4

COPY ui ./ui

EXPOSE 8080
CMD ["python", "-m", "ui.app"]
