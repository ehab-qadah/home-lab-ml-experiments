"""Publish a training bundle to the object store so the predictor can fetch it at startup.

Serving a new model = new S3 URI on the InferenceService, not a rebuilt image. The bundle is
a single joblib plus schema.json, so a version bump is a few hundred KB.
"""
from __future__ import annotations

import os
from pathlib import Path


def _client():
    import boto3

    return boto3.client("s3", endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL") or None)


def upload_dir(local_dir: Path, bucket: str, prefix: str) -> str:
    client = _client()
    n = 0
    for path in sorted(Path(local_dir).rglob("*")):
        if not path.is_file():
            continue
        key = f"{prefix.rstrip('/')}/{path.relative_to(local_dir)}"
        client.upload_file(str(path), bucket, key)
        print(f"[publish] s3://{bucket}/{key}")
        n += 1
    if not n:
        raise SystemExit(f"nothing to publish in {local_dir}")
    return f"s3://{bucket}/{prefix.rstrip('/')}"


def publish_bundle(bundle_dir: Path, cfg: dict, run_id: str, dataset: str) -> str:
    bucket = cfg["serving"].get("s3_bucket", "models")
    return upload_dir(bundle_dir, bucket, f"{dataset}/{run_id}")


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .train import load_config

    ap = argparse.ArgumentParser(description="publish a local bundle directory to S3")
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/credit-default.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    uri = publish_bundle(Path(args.bundle_dir), cfg, args.run_id, args.dataset)
    print(f"[publish] {uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
