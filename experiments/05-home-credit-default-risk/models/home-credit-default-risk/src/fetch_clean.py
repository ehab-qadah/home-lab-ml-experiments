"""Fetch the prepared frame from SeaweedFS inside the training pod.

A TrainJob pod starts empty: `/app/datasets/...` on the host is not mounted. `prepare.py` is data
preparation and ran once on the host; the *output* is published to `s3://datasets/home-credit/clean/`
and every training run pulls the same bytes. That is what makes two runs comparable and stops a
retrain from silently using a newer local frame.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import boto3

BUCKET = "datasets"
PREFIX = "home-credit/clean/"
FILES = ("train.parquet", "test.parquet", "profile.json")
DEST = Path(__file__).resolve().parents[3] / "datasets" / "home-credit" / "clean"


def main() -> int:
    endpoint = os.environ.get("MLFLOW_S3_ENDPOINT_URL")
    if not endpoint:
        raise SystemExit("MLFLOW_S3_ENDPOINT_URL is not set; cannot reach SeaweedFS")

    DEST.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", endpoint_url=endpoint)
    for name in FILES:
        target = DEST / name
        if target.exists() and target.stat().st_size > 0:
            print(f"[fetch] present: {name}")
            continue
        s3.download_file(BUCKET, PREFIX + name, str(target))
        print(f"[fetch] {name}  {target.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
