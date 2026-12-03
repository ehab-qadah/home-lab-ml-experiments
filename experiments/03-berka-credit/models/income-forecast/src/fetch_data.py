"""Fetch the cleaned dataset from SeaweedFS into the layout the training code expects (R8).

Training in the cluster cannot read the Unraid host filesystem, so `data_prep` publishes the clean
artefacts to s3://datasets/<key>/clean/ once (R2) and the TrainJob pulls them here before fitting.

  DATA_S3_URI  s3://datasets/berka/clean/      (required)
  MLFLOW_S3_ENDPOINT_URL                       (required — SeaweedFS, not AWS)
  AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY    (injected from the k8s Secret, never baked in)

Idempotent: files already present with the right size are skipped, so a retried job does not
re-download 25 MB.
"""
from __future__ import annotations

import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]          # models/income-forecast
CLEAN = ROOT.parent.parent / "datasets/berka/clean"          # /app/datasets/berka/clean


def main() -> int:
    uri = os.environ.get("DATA_S3_URI")
    if not uri:
        print("[fetch] DATA_S3_URI not set", file=sys.stderr)
        return 2
    bucket, _, prefix = uri.removeprefix("s3://").partition("/")

    try:
        import boto3
        from botocore.client import Config
    except ImportError:
        print("[fetch] boto3 missing from the training image", file=sys.stderr)
        return 2

    client = boto3.client(
        "s3",
        endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL"),
        config=Config(s3={"addressing_style": "path"}),
    )

    CLEAN.mkdir(parents=True, exist_ok=True)
    fetched = skipped = 0
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            name = obj["Key"].rsplit("/", 1)[-1]
            if not name:
                continue
            dest = CLEAN / name
            if dest.exists() and dest.stat().st_size == obj["Size"]:
                skipped += 1
                continue
            client.download_file(bucket, obj["Key"], str(dest))
            fetched += 1
            print(f"[fetch] {obj['Key']} -> {dest} ({obj['Size']} B)")

    print(f"[fetch] done: {fetched} fetched, {skipped} already present, dest={CLEAN}")
    return 0 if (fetched + skipped) else 2


if __name__ == "__main__":
    raise SystemExit(main())