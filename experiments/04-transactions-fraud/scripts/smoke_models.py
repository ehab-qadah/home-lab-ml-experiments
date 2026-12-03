"""Smoke every transactions-fraud endpoint with the UI's own default feature rows.

The 5 models share one image and one request contract (`rows` of JSON bytes), so a single client
covers all of them. Values come from ui/data/models.json — the same defaults the page pre-fills —
which means this checks exactly the path a user takes when they open the UI and press predict.

Replaces the scaffold's `06_smoke.sh`, which called `src.infer_client` at a path that does not exist
in this experiment (it lives under models/transactions-fraud/src).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.request

EXP = pathlib.Path(__file__).resolve().parents[1]
GATEWAY = "http://192.168.10.121"


def payload(model: dict) -> dict:
    return {i["name"]: i.get("value", 0) for i in model["inputs"]}


def post(slug: str, features: dict, gateway: str) -> dict:
    body = json.dumps({"inputs": [{"name": "rows", "shape": [1], "datatype": "BYTES",
                                   "data": [json.dumps(features)]}]}).encode()
    req = urllib.request.Request(
        f"{gateway}/v2/models/{slug}/infer", data=body, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "curl/8.5.0",
                 "Host": f"{slug}-ml-serving.kserve.shuqba.co"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(json.loads(resp.read())["outputs"][0]["data"][0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="smoke all five transactions-fraud endpoints")
    ap.add_argument("--gateway", default=GATEWAY)
    args = ap.parse_args(argv)

    doc = json.loads((EXP / "ui" / "data" / "models.json").read_text())
    # models.json is keyed by slug: {"fraud-deep": {...}, ...}
    models = list(doc.values()) if isinstance(doc, dict) else doc
    failures = 0
    for model in models:
        slug = model["slug"]
        try:
            out = post(slug, payload(model), args.gateway)
            keys = ", ".join(list(out)[:4])
            print(f"  {slug:16s} OK   {keys}")
            print(f"  {'':16s}      {json.dumps(out)[:150]}")
        except Exception as exc:  # noqa: BLE001 — one failing model must not hide the others
            failures += 1
            print(f"  {slug:16s} FAIL {type(exc).__name__}: {str(exc)[:180]}")
    print("SMOKE:", "all endpoints answered" if not failures else f"{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
