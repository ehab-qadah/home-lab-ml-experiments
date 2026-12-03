FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app HOME=/tmp

# libgomp1: lightgbm's shared object links against OpenMP and slim images do not ship it.
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install pandas==3.1.1 numpy==2.5.4 scikit-learn==1.9.1 lightgbm==4.6.0 joblib==1.6.0 \
    scipy==1.18.1 shap==0.48.0 fastapi==0.165.0 uvicorn==0.54.0

COPY serving ./serving

# One serving image, three artifacts baked in. Each InferenceService picks its bundle with the
# BUNDLE env var, so rolling out one model cannot disturb the other two. Publishing to
# s3://models/<slug>/<run_id>/ and fetching at startup is the follow-up (see README known gaps).
COPY models/pd-loan/artifacts/bundle.joblib         /app/models/pd-loan/bundle.joblib
COPY models/credit-score/artifacts/bundle.joblib    /app/models/credit-score/bundle.joblib
COPY models/income-forecast/artifacts/bundle.joblib /app/models/income-forecast/bundle.joblib

EXPOSE 8080
CMD ["python", "-m", "serving.app"]
