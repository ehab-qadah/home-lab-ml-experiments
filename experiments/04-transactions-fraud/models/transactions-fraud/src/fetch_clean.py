"""Fetch the cleaned tables from SeaweedFS into /app/datasets (R8 precondition).

The cluster cannot read the Unraid host filesystem. `src.clean` published these artefacts, and this
pulls them into the layout every train.py expects, so a TrainJob is self-contained:

    python -m src.fetch_clean

Idempotent: files already present at the right size are skipped.
"""
from __future__ import annotations

import os
import pathlib
import sys

DEST = pathlib.Path("/app/datasets/transactions-fraud/clean")
BUCKET = "datasets"
PREFIX = "transactions-fraud/clean/"


def main() -> int:
    endpoint = os.environ.get("MLFLOW_S3_ENDPOINT_URL")
    if not endpoint:
        print("[fetch] MLFLOW_S3_ENDPOINT_URL unset", file=sys.stderr)
        return 2
    import boto3
    from botocore.client import Config

    c = boto3.client("s3", endpoint_url=endpoint, config=Config(s3={"addressing_style": "path"}))
    DEST.mkdir(parents=True, exist_ok=True)
    fetched = skipped = 0
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=PREFIX):
        for obj in page.get("Contents", []):
            name = obj["Key"].rsplit("/", 1)[-1]
            if not name:
                continue
            dest = DEST / name
            if dest.exists() and dest.stat().st_size == obj["Size"]:
                skipped += 1
                continue
            c.download_file(BUCKET, obj["Key"], str(dest))
            fetched += 1
            print(f"[fetch] {obj['Key']} -> {dest} ({obj['Size']:,} B)")
    print(f"[fetch] {fetched} fetched, {skipped} present -> {DEST}")
    return 0 if (fetched + skipped) else 2


if __name__ == "__main__":
    raise SystemExit(main())
