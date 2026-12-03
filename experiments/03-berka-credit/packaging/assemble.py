"""Assemble one serving bundle per model from the training artifacts.

    python packaging/assemble.py

Each `models/<slug>/artifacts/bundle.joblib` is exactly what the InferenceService mounts, so the
serving container needs no training code, no dataset, and no repo checkout — just the bundle.
"""
from __future__ import annotations

import json
import pathlib

import joblib

EXP = pathlib.Path(__file__).resolve().parent.parent
OUT_NAME = "bundle.joblib"


def pack(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    print(f"[pack] {path}  {path.stat().st_size/1024:.0f} KB  keys={sorted(payload)[:6]}…")


def main() -> int:
    # ---- model 1: forecast
    fc = EXP / "models/income-forecast"
    meta = json.loads((fc / "bundle.json").read_text())
    models, feats = {}, None
    for metric in meta["metrics_named"]:
        art = joblib.load(fc / "artifacts/income-forecast" / f"{metric}.joblib")
        models[metric] = art["model"]
        feats = art["features"]
    pack(fc / "artifacts" / OUT_NAME, {
        "forecast": "multioutput", "models": models, "features": feats,
        "metrics_named": meta["metrics_named"], "horizon_months": meta["horizon_months"],
        "caveat": meta["caveat"], "run_id": meta["run_id"],
    })

    # ---- model 2: probability of default
    pd_dir = EXP / "models/pd-loan"
    pd_meta = json.loads((pd_dir / "bundle.json").read_text())
    pd_art = joblib.load(pd_dir / "artifacts/pd.joblib")
    pack(pd_dir / "artifacts" / OUT_NAME, {
        "model": pd_art["model"], "features": pd_art["features"], "num": pd_art["num"],
        "cat": pd_art["cat"], "threshold": pd_art["threshold"],
        "caveat": pd_meta["caveat"], "run_id": pd_meta["run_id"],
        "metrics": pd_meta["metrics"],
    })

    # ---- model 3: credit score (wraps model 2's calibrated PD)
    sc_dir = EXP / "models/credit-score"
    sc_meta = json.loads((sc_dir / "bundle.json").read_text())
    sc_art = joblib.load(sc_dir / "artifacts/score.joblib")
    pack(sc_dir / "artifacts" / OUT_NAME, {
        "scorer": "pdo", "pd_bundle": sc_art["pd_bundle"],
        "offset": sc_art["offset"], "factor": sc_art["factor"],
        "band_cuts": sc_art["band_cuts"], "bands": sc_art["bands"],
        "pdo": sc_art["pdo"], "caveat": sc_meta["caveat"], "run_id": sc_meta["run_id"],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
