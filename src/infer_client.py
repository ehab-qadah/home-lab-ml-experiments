"""Call a deployed V2 endpoint with real rows.

    python -m src.infer_client --url http://192.168.10.121 --host-header <hdr> --rows 5
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from .catalog import get
from .clean import clean_transactions

DEFAULT_DATASET = "customer-transactions"


def _post(url: str, payload: dict, host_header: str | None = None) -> dict:
    headers = {"Content-Type": "application/json", "User-Agent": "curl/8.5.0"}
    if host_header:
        headers["Host"] = host_header       # route through Envoy without needing DNS
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def frame_for(dataset: str, rows: int, drop: list[str]) -> pd.DataFrame:
    ds = get(dataset)
    df = pd.read_csv(ds.local_path)
    if ds.key == "customer-transactions":
        df, _ = clean_transactions(df, id_column=ds.id_column or "Customer_ID")
    keep = [c for c in df.columns if c not in drop]
    return df[keep].head(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--host-header", default=None)
    ap.add_argument("--drop", nargs="*", default=["Customer_ID"])
    args = ap.parse_args(argv)

    frame = frame_for(args.dataset, args.rows, args.drop)
    records = frame.to_dict("records")
    payload = {"inputs": [{"name": "rows", "shape": [len(records), 1], "datatype": "BYTES",
                           "data": [json.dumps(r, default=str) for r in records]}]}
    try:
        out = _post(f"{args.url}/v2/models/{args.dataset}/infer", payload, args.host_header)
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode()[:600]}", file=sys.stderr)
        return 1
    for pred in (json.loads(x) for x in out["outputs"][0]["data"]):
        if "pd" in pred:                     # task=binary
            print(f"  pd={pred['pd']:.4f}  decision={pred['decision']:<7} "
                  f"threshold={pred['threshold']:.3f}  reasons={pred.get('reasons', [])[:2]}")
        else:                                 # task=segmentation
            print(f"  segment={pred['segment']}  risk_index={pred['risk_index']:6.2f}  "
                  f"band={pred['risk_band']:<6}  atypical={pred['atypical']}  "
                  f"drivers={[(d['feature'], d['z_vs_segment_centre']) for d in pred['drivers'][:2]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
