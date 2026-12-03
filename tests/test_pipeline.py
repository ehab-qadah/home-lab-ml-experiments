"""Plumbing tests — these must pass before any model result is believed.

They deliberately do not touch the real dataset's label question: what is tested here is that
the cleaning rules do what they claim, that a model refuses to train without a target, and
that the cost-based threshold and metrics behave on a case with a known answer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import catalog, evaluate
from src.clean import clean_transactions
from src.features import build_preprocessor, split_columns


@pytest.fixture()
def raw() -> pd.DataFrame:
    return pd.DataFrame({
        "Customer_ID": [1, 1, 2, 3, 4, 5, 6],
        "Age": [30, 30, 0, 11, 45, 200, np.nan],
        "Annual_Income": [50000.0, 50000.0, 40000.0, -100.0, 60000.0, 70000.0, 80000.0],
        "Spending_Score": [50.0, 50.0, 60.0, 70.0, 80.0, 20.0, 30.0],
        "Purchase_Frequency": [5, 5, -1, 7, 9, 3, 2],
        "Transaction_Amount": [100.0, 100.0, -50.0, 20.0, 30.0, 40.0, 50.0],
    })


def test_cleaning_rules(raw):
    out, report = clean_transactions(raw, id_column="Customer_ID", dedupe="aggregate")

    # one row per customer
    assert out["Customer_ID"].is_unique
    assert len(out) == raw["Customer_ID"].nunique()

    # impossible ages become missing, not zero
    assert out["Age"].isna().sum() >= 2          # age 0 and 200
    assert not (out["Age"].dropna() < 18).any()
    assert not (out["Age"].dropna() > 100).any()

    # negative money becomes missing
    assert not (out["Annual_Income"].dropna() < 0).any()
    assert not (out["Transaction_Amount"].dropna() < 0).any()

    # counts cannot be negative
    assert (out["Purchase_Frequency"] >= 0).all()

    # every change is accounted for in the report
    assert report.actions["Age outside [18,100] -> NaN"] >= 2
    assert report.actions["Annual_Income negative -> NaN"] == 1
    assert report.actions["Transaction_Amount negative -> NaN"] == 1
    assert report.rows_out == len(out)


def test_dedupe_drop_keeps_first(raw):
    out, _ = clean_transactions(raw, dedupe="drop")
    assert out["Customer_ID"].is_unique
    assert len(out) == raw["Customer_ID"].nunique()


def test_dataset_without_target_refuses_to_train():
    ds = catalog.get("customer-transactions")
    assert ds.target is None
    with pytest.raises(catalog.MissingTargetError):
        ds.require_target()
    assert "customer-transactions" not in catalog.trainable()


def test_threshold_minimises_cost_on_known_case():
    # two clearly separated groups: perfect ranking, so the cheapest threshold is a gap value
    y = np.array([0] * 50 + [1] * 50)
    score = np.array([0.05] * 50 + [0.95] * 50)
    thr, cost = evaluate.best_threshold_by_cost(y, score, cost_fn=10.0, cost_fp=1.0)
    assert 0.05 < thr <= 0.95
    assert cost == pytest.approx(0.0)


def test_metrics_flag_a_random_scorer():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    score = rng.random(4000)
    m = evaluate.binary_metrics(y, score, 0.5, 10.0, 1.0)
    assert 0.44 < m["roc_auc"] < 0.56, m["roc_auc"]
    # A random scorer is *worse* than always saying 0.5: E[(p-y)^2] = E[p^2] - E[p] + P(y=1)
    # = 1/3 - 1/2 + 1/2 ≈ 0.333, while the constant 0.5 predictor scores 0.25.
    assert 0.30 < m["brier"] < 0.36, m["brier"]


def test_preprocessor_roundtrip_handles_missing_and_unseen():
    df = pd.DataFrame({"age": [30.0, np.nan, 45.0], "job": ["a", "b", "c"]})
    numeric, categorical = split_columns(df, target="y", drop=[])
    pre = build_preprocessor(numeric, categorical)
    Xt = pre.fit_transform(df)
    assert Xt.shape[0] == 3
    assert np.isfinite(Xt).all()
    unseen = pre.transform(pd.DataFrame({"age": [22.0], "job": ["never-seen"]}))
    assert unseen.shape[0] == 1


def test_lift_and_calibration_shape():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.3).astype(int)
    score = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    lift = evaluate.lift_table(y, score, n_bins=5)
    assert len(lift["deciles"]) == 5
    assert lift["deciles"][0]["default_rate"] >= lift["deciles"][-1]["default_rate"]
    cal = evaluate.calibration_points(y, score, n_bins=5)
    assert len(cal["mean_predicted"]) == len(cal["fraction_positive"])
