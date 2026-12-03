"""Verify a live endpoint against the local bundle.

A smoke test that returns a valid JSON shape proves the plumbing works. This proves the
*model*: the same rows are scored locally from the shipped bundle and remotely from the
deployed endpoint, and the two are required to agree. That catches the failure a label check
cannot — an inverted class order, a preprocessor applied twice, a stale image.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .infer_client import _post, frame_for


def _local_scores(bundle_path: Path, rows: pd.DataFrame) -> np.ndarray:
    bundle = joblib.load(bundle_path)
    frame = rows[list(bundle["input_features"])]
    return bundle["model"].predict_proba(frame)[:, 1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.10.121")
    ap.add_argument("--host-header", default=None)
    ap.add_argument("--dataset", default="customer-transactions")
    ap.add_argument("--name", default="borrower-default-risk", help="InferenceService name")
    ap.add_argument("--bundle", required=True, help="local bundle, e.g. artifacts/<run_id>")
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--drop", nargs="*", default=["Customer_ID"])
    args = ap.parse_args(argv)

    bundle_path = Path(args.bundle) / "model_bundle.joblib"
    if not bundle_path.exists():
        raise SystemExit(f"no bundle at {bundle_path}")

    rows = frame_for(args.dataset, args.rows, args.drop)
    remote: list[float] = []
    for i in range(0, len(rows), args.batch):
        chunk = rows.iloc[i:i + args.batch].to_dict("records")
        payload = {"inputs": [{"name": "rows", "shape": [len(chunk), 1], "datatype": "BYTES",
                               "data": [json.dumps(r, default=str) for r in chunk]}]}
        try:
            out = _post(f"{args.url}/v2/models/{args.name}/infer", payload, args.host_header)
        except urllib.error.HTTPError as exc:
            print(f"HTTP {exc.code}: {exc.read().decode()[:600]}", file=sys.stderr)
            return 1
        remote.extend(json.loads(x)["pd"] for x in out["outputs"][0]["data"])

    remote_arr = np.array(remote)
    local_arr = _local_scores(bundle_path, rows)
    delta = float(np.abs(remote_arr - local_arr).max())

    print(f"rows             : {len(remote_arr)}")
    print(f"max |delta| vs local: {delta:.2e}")
    print(f"pd range remote  : {remote_arr.min():.4f} .. {remote_arr.max():.4f}")
    print(f"decisions accept : {(remote_arr < float(joblib.load(bundle_path)['threshold'])).sum()}"
          f" / {len(remote_arr)}")

    ok = np.allclose(remote_arr, local_arr, atol=1e-5)
    print("VERDICT:", "endpoint matches the bundle" if ok else "MISMATCH — serving != trained")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
