# One image for pull / train / serve. The predictor needs the same lightgbm + sklearn build
# that produced the bundle: a version skew between training and serving is a silent scoring
# difference, not an error.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/mpl

# libgomp1: lightgbm's .so links against OpenMP and slim images do not ship it — without it
# the import dies with "libgomp.so.1: cannot open shared object file", which reads like a
# broken wheel rather than a missing OS package.
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8080
# default: train. Serving overrides the command with `python -m src.predictor`.
CMD ["python", "-m", "src.train", "--config", "configs/credit-default.yaml"]
