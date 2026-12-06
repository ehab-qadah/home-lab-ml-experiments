#!/usr/bin/env python3
"""Score every model on every migrated page, using the field defaults in its own spec.

This is the check that matters after a migration: the page can render and still be useless if the
form posts a row the endpoint rejects. It talks to the hub exactly like the browser does.

    python hub/tools/smoke_all.py [base_url]
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://ml-hub:8080").rstrip("/")


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read())


def post(path: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, {"detail": exc.read().decode()[:300]}


def main() -> int:
    index = get("/_healthz")
    print(f"sites={index['sites']} spec_errors={index['errors']}\n")
    failures = 0
    for slug in sorted(s.strip("/") for s in get("/_reload")["sites"]):
        spec = get(f"/{slug}/api/site")
        print(f"{slug}")
        for model in spec["models"]:
            row = {}
            for field in model["fields"]:
                row[field["name"]] = field.get("default")
            status, payload = post(f"/{slug}/api/predict", {"model": model["slug"], "row": row})
            if status == 200:
                interesting = {k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in payload.items() if k != "reasons"}
                print(f"  ok   {model['slug']:<26} {json.dumps(interesting)[:150]}")
            else:
                failures += 1
                detail = payload.get("detail", payload)
                print(f"  FAIL {model['slug']:<26} HTTP {status}: {str(detail)[:180]}")
    print(f"\n{'all models scored' if failures == 0 else f'{failures} model(s) failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
