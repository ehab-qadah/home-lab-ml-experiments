"""Verify a live endpoint against the local bundle.

A smoke test that returns well-formed JSON proves the plumbing. This proves the *model*: the
same rows are scored locally from the shipped bundle and remotely from the deployed endpoint,
and the two are required to agree. That catches what a shape check cannot — an inverted class
order, a preprocessor applied twice, a stale image, a mismatched bundle revision.

Works for both tasks: `pd` for binary, `risk_index` + `segment` for segmentation.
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


def _local(bundle: dict, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Local scores from the bundle: (primary metric, segment/cluster label)."""
    if bundle.get("task") == "segmentation":
        from . import segment

        preds = segment.score_rows(bundle, rows)
        return (np.array([p["risk_index"] for p in preds]),
                np.array([p["segment"] for p in preds]))
    frame = rows[list(bundle["input_features"])]
    return bundle["model"].predict_proba(frame)[:, 1], np.zeros(len(frame))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.10.121")
    ap.add_argument("--host-header", default=None)
    ap.add_argument("--dataset", default="customer-transactions")
    ap.add_argument("--name", default="borrower-risk-segments", help="InferenceService name")
    ap.add_argument("--bundle", required=True, help="local bundle, e.g. artifacts/<run_id>")
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--drop", nargs="*", default=["Customer_ID"])
    args = ap.parse_args(argv)

    bundle_path = Path(args.bundle) / "model_bundle.joblib"
    if not bundle_path.exists():
        raise SystemExit(f"no bundle at {bundle_path}")
    bundle = joblib.load(bundle_path)
    task = bundle.get("task", "binary")

    rows = frame_for(args.dataset, args.rows, args.drop)
    remote_scores: list[float] = []
    remote_labels: list[int] = []
    for i in range(0, len(rows), args.batch):
        chunk = rows.iloc[i:i + args.batch].to_dict("records")
        payload = {"inputs": [{"name": "rows", "shape": [len(chunk), 1], "datatype": "BYTES",
                               "data": [json.dumps(r, default=str) for r in chunk]}]}
        try:
            out = _post(f"{args.url}/v2/models/{args.name}/infer", payload, args.host_header)
        except urllib.error.HTTPError as exc:
            print(f"HTTP {exc.code}: {exc.read().decode()[:600]}", file=sys.stderr)
            return 1
        for item in out["outputs"][0]["data"]:
            pred = json.loads(item)
            remote_scores.append(pred["risk_index"] if task == "segmentation" else pred["pd"])
            remote_labels.append(pred.get("segment", -1))

    remote = np.array(remote_scores, dtype=float)
    local, local_labels = _local(bundle, rows)
    delta = float(np.abs(remote - local).max())

    print(f"task             : {task}")
    print(f"rows             : {len(remote)}")
    print(f"max |delta| vs local: {delta:.2e}")
    print(f"remote range     : {remote.min():.4f} .. {remote.max():.4f}")
    if task == "segmentation":
        agree = int((np.array(remote_labels) == local_labels).sum())
        print(f"segment agreement: {agree}/{len(remote)}")
        ok = np.allclose(remote, local, atol=0.05) and agree == len(remote)
    else:
        ok = np.allclose(remote, local, atol=1e-5)

    print("VERDICT:", "endpoint matches the bundle" if ok else "MISMATCH — serving != trained")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
