# Kumo Engine POC — CPU image.
#
# uv rather than pip: the dependency set (torch, torch-geometric, pytorch-lightning, optuna,
# faiss) makes pip backtrack for many minutes and stall on metadata resolution. uv resolves
# the same set in seconds and downloads in parallel.
#
# Expect ~2.5 GB: there is no slim variant with torch inside.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KUMO_ACCELERATOR=cpu

# libgomp1: torch's OpenMP runtime. Without it the import dies with
# "libgomp.so.1: cannot open shared object file" long after the install reports success.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
# unsafe-best-match: torch exists on PyPI *and* on the CPU index, and uv's default
# first-index rule refuses the +cpu local version because PyPI "owns" the name. The
# versions are pinned, so the dependency-confusion risk this flag normally carries is moot.
#
# The cache mount is what makes a requirements change cheap: without it every edit to this
# file re-downloads torch (~180 MB) plus the graph stack from scratch.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --index-strategy unsafe-best-match -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY tests ./tests

# Data and runs are mounted, never baked in (see .gitignore).
ENTRYPOINT ["python", "-m"]
CMD ["src.run_kumo", "--parquet-dir", "data/berka_parquet", "--out", "runs/berka"]
