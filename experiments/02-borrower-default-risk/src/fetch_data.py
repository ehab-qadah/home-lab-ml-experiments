"""Fetch the dataset from SeaweedFS into the layout the training code expects (R8).

Training runs in the cluster and cannot read the Unraid host filesystem, so the dataset was
published once to s3://datasets/customer-transactions/raw/ (R2) and is pulled here before fitting.

  DATA_S3_URI  s3://datasets/customer-transactions/raw/   (required)
  MLFLOW_S3_ENDPOINT_URL                  (SeaweedFS, not AWS)
  AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY  (k8s Secret)
"""
from __future__ import annotations

import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent          # experiment root
DEST = ROOT / "datasets" / "customer-transactions"


def main() -> int:
    uri = os.environ.get("DATA_S3_URI")
    if not uri:
        print("[fetch] DATA_S3_URI not set", file=sys.stderr)
        return 2
    bucket, _, prefix = uri.removeprefix("s3://").partition("/")
    import boto3
    from botocore.client import Config

    client = boto3.client("s3", endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL"),
                          config=Config(s3={"addressing_style": "path"}))
    DEST.mkdir(parents=True, exist_ok=True)
    fetched = skipped = 0
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            name = obj["Key"].rsplit("/", 1)[-1]
            if not name:
                continue
            dest = DEST / name
            if dest.exists() and dest.stat().st_size == obj["Size"]:
                skipped += 1
                continue
            client.download_file(bucket, obj["Key"], str(dest))
            fetched += 1
            print(f"[fetch] {{obj['Key']}} -> {{dest}} ({{obj['Size']}} B)")
    print(f"[fetch] done: {{fetched}} fetched, {{skipped}} present, dest={{DEST}}")
    return 0 if (fetched + skipped) else 2


if __name__ == "__main__":
    raise SystemExit(main())
