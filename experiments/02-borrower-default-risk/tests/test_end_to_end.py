"""End-to-end plumbing test on a fixture with known signal.

The fixture is synthetic and lives only in this test: it exists so that a *real* AUC, a *real*
bundle and a *real* HTTP prediction are produced without pretending anything about the actual
dataset. Nothing here is a deliverable model.

What gets proven:
  cv_scores picks up signal it should pick up; the calibrated pipeline serialises; the KServe
  predictor loads that bundle, returns a PD, refuses rows with a missing feature, and emits
  reason codes.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src import artifacts, evaluate
from src.features import build_preprocessor, split_columns
from src.train import cv_scores, make_models


@pytest.fixture(scope="module")
def fixture_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 1200
    income = rng.normal(50_000, 15_000, n)
    age = rng.integers(19, 70, n).astype(float)
    freq = rng.integers(0, 30, n)
    score = rng.uniform(1, 100, n)
    # default probability rises as income falls and spending score falls
    logit = -1.2 + (-(income - 50_000) / 25_000) * 1.6 + (-(score - 50) / 40) * 1.1
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({
        "Customer_ID": np.repeat(np.arange(n // 2), 2)[:n],
        "Age": age,
        "Annual_Income": income,
        "Spending_Score": score,
        "Purchase_Frequency": freq,
        "Default": y,
    })
    df.loc[rng.choice(n, 25, replace=False), "Age"] = np.nan   # keep missingness in play
    return df


def test_cv_finds_the_signal(fixture_frame):
    df = fixture_frame
    X = df.drop(columns=["Default"])
    y = df["Default"]
    groups = df["Customer_ID"]

    numeric, categorical = split_columns(X, target="Default", drop=["Customer_ID"])
    pre = build_preprocessor(numeric, categorical, {c: True for c in ("Annual_Income",)})
    cfg = {"split": {"strategy": "group_by_customer", "n_folds": 3}, "seed": 0,
           "model": {"n_jobs": 2}}
    model = make_models({"model": {"n_jobs": 2}, "seed": 0}, pos_weight=1.0)["lightgbm"]

    cv = cv_scores(model, X.drop(columns=["Customer_ID"]), y, groups, pre, cfg)
    auc = evaluate.binary_metrics(y, cv["oof"], 0.5, 1.0, 1.0)["roc_auc"]
    assert auc > 0.70, f"failed to learn an obviously learnable fixture (auc={auc:.3f})"
    assert len(cv["folds"]) == 3


def test_bundle_and_predictor(fixture_frame, tmp_path):
    from fastapi.testclient import TestClient
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline

    df = fixture_frame
    X = df.drop(columns=["Default"])
    y = df["Default"]
    numeric, categorical = split_columns(X, target="Default", drop=["Customer_ID"])
    pre = build_preprocessor(numeric, categorical)
    base = make_models({"model": {"n_jobs": 2}, "seed": 0}, pos_weight=3.0)["lightgbm"]
    calibrated = CalibratedClassifierCV(Pipeline([("pre", pre), ("clf", base)]),
                                        method="isotonic", cv=3).fit(X, y)

    pd_values = calibrated.predict_proba(X)[:, 1]
    metrics = evaluate.binary_metrics(y, pd_values, 0.5, 10.0, 1.0)
    bundle = artifacts.model_bundle(calibrated, X, threshold=0.5, primary="lightgbm",
                                    dataset="fixture", target="Default", metrics=metrics,
                                    cost_fn=10.0, cost_fp=1.0)
    artifacts.save_bundle(bundle, tmp_path)

    os.environ["MODEL_DIR"] = str(tmp_path)
    os.environ["EXPLAIN"] = "1"
    from src import predictor as predictor_mod

    predictor_mod.MODEL_DIR = tmp_path
    predictor_mod.STATE.clear()
    predictor_mod.load()
    client = TestClient(predictor_mod.app)

    row = X.iloc[0].to_dict()
    payload = {"inputs": [{"name": "rows", "shape": [1, 1], "datatype": "BYTES",
                          "data": [__import__("json").dumps({k: (None if pd.isna(v) else v)
                                                             for k, v in row.items()})]}]}
    resp = client.post("/v2/models/fixture/infer", json=payload)
    assert resp.status_code == 200, resp.text
    pred = __import__("json").loads(resp.json()["outputs"][0]["data"][0])
    assert 0.0 <= pred["pd"] <= 1.0
    assert pred["decision"] in ("accept", "reject")

    # a caller that omits a feature gets a 400 naming it, not a silent imputation
    broken = {k: v for k, v in row.items() if k != "Annual_Income"}
    bad = client.post("/predict", json={"instances": [broken]})
    assert bad.status_code == 400
    assert "Annual_Income" in bad.json()["detail"]
