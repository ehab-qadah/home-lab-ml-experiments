# ml-hub: one FastAPI app, no experiment code, no ML libraries. It renders pages from
# experiments/*/ui/site.json and forwards predictions to KServe over HTTP.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp

WORKDIR /app
RUN pip install fastapi==0.115.6 uvicorn==0.34.0

COPY hub/app.py hub/sitecheck.py ./
COPY hub/site.schema.json ./

EXPOSE 8080
CMD ["python", "app.py"]
