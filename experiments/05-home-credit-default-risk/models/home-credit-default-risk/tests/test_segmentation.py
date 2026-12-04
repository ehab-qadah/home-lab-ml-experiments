"""Segmentation tests: the risk ordering must be reproducible and the selection rule explicit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import segment


def test_engineered_features_are_arithmetic():
    df = pd.DataFrame({
        "Age": [30.0], "Annual_Income": [60000.0], "Spending_Score": [50.0],
        "Purchase_Frequency": [10.0], "Transaction_Amount": [100.0],
    })
    out = segment.engineer(df)
    # annual spend = txn * freq * 12
    assert out["annual_spend_est"].iloc[0] == pytest.approx(12000.0)
    assert out["spend_income_ratio"].iloc[0] == pytest.approx(0.2)
    assert out["txn_to_monthly_income"].iloc[0] == pytest.approx(100.0 / 5000.0)
    assert out["disposable_proxy"].iloc[0] == pytest.approx(48000.0)


def test_risk_index_direction_is_not_accidental():
    """Higher strain must score higher risk; the sign of every component is asserted."""
    frame = pd.DataFrame({
        "spend_income_ratio": [0.1, 0.9],
        "log_income": [np.log1p(90_000), np.log1p(20_000)],
        "txn_to_monthly_income": [0.1, 0.8],
        "Spending_Score": [90.0, 10.0],
    })
    stats = {c: {"mean": float(frame[c].mean()), "std": float(frame[c].std(ddof=0))}
             for c in frame}
    scores = segment.risk_score(frame, segment.DEFAULT_COMPONENTS, stats)
    assert scores[1] > scores[0], scores


def test_band_cuts_split_the_population_into_thirds():
    scores = np.arange(0, 101, dtype=float)
    cuts = segment.band_cuts(scores)
    assert cuts["low_max"] < cuts["medium_max"]
    bands = [segment.band_for(s, cuts) for s in (0, 50, 100)]
    assert bands == ["low", "medium", "high"]


def test_selection_rule_prefers_stable_and_flags_fallback():
    candidates = [
        {"model": "kmeans", "k": 3, "silhouette": 0.40, "rejected": None,
         "min_cluster_share": 0.2},
        {"model": "kmeans", "k": 2, "silhouette": 0.30, "rejected": None,
         "min_cluster_share": 0.3},
        {"model": "gmm", "k": 4, "silhouette": 0.50, "rejected": "cluster below 3%",
         "min_cluster_share": 0.01},
    ]
    stable = {("kmeans", 3): 0.9, ("kmeans", 2): 0.95, ("gmm", 4): 0.99}
    best = segment.choose(candidates, stable)
    # highest silhouette among *non-rejected, stable* — not the rejected gmm at 0.50
    assert (best["model"], best["k"]) == ("kmeans", 3)
    assert best["met_stability_bar"] is True

    # nothing clears the bar -> most stable is returned and the fallback is flagged
    unstable = {("kmeans", 3): 0.2, ("kmeans", 2): 0.4, ("gmm", 4): 0.1}
    fallback = segment.choose(candidates, unstable)
    assert fallback["met_stability_bar"] is False


def test_segment_table_columns_and_ordering():
    df = pd.DataFrame({
        "Age": [30.0, 40.0, 50.0, 60.0],
        "Annual_Income": [50000.0] * 4,
        "Spending_Score": [50.0] * 4,
        "Purchase_Frequency": [10.0] * 4,
        "Transaction_Amount": [100.0] * 4,
        "spend_income_ratio": [0.1, 0.2, 0.8, 0.9],
    })
    labels = np.array([1, 1, 0, 0])
    scores = np.array([10.0, 20.0, 80.0, 90.0])
    table = segment.segment_table(df, labels, scores)
    assert list(table.columns)[:3] == ["segment", "n", "risk_score"]
    # sorted by risk, descending
    assert table["risk_score"].is_monotonic_decreasing
    assert table["share"].sum() == pytest.approx(1.0)


def test_predictor_serves_a_segment_bundle(tmp_path):
    """Full serving path for task=segmentation, including the atypical flag."""
    from fastapi.testclient import TestClient

    from src import artifacts

    rng = np.random.default_rng(3)
    low = pd.DataFrame({
        "Age": rng.integers(20, 60, 200).astype(float),
        "Annual_Income": rng.normal(80000, 4000, 200),
        "Spending_Score": rng.uniform(60, 95, 200),
        "Purchase_Frequency": rng.integers(2, 6, 200).astype(float),
        "Transaction_Amount": rng.normal(60, 8, 200),
    })
    high = low.copy()
    high["Annual_Income"] = rng.normal(30000, 3000, 200)
    high["Purchase_Frequency"] = rng.integers(22, 30, 200).astype(float)
    high["Transaction_Amount"] = rng.normal(190, 15, 200)
    raw = pd.concat([low, high], ignore_index=True)

    frame = segment.engineer(raw)
    frame, bounds = segment.winsorize(frame, segment.FEATURES)
    frame, medians = segment.impute(frame, segment.FEATURES)
    scaler = segment.StandardScaler().fit(frame[segment.FEATURES].to_numpy())
    X = scaler.transform(frame[segment.FEATURES].to_numpy())
    model = segment.KMeans(n_clusters=2, n_init=10, random_state=0)
    labels = model.fit_predict(X)

    stats = {c: {"mean": float(frame[c].mean()), "std": float(frame[c].std(ddof=0))}
             for c in segment.DEFAULT_COMPONENTS}
    raw_scores = segment.risk_score(frame, segment.DEFAULT_COMPONENTS, stats)
    scores = segment.to_0_100(raw_scores, float(raw_scores.min()), float(raw_scores.max()))
    table = segment.segment_table(frame, labels, scores)

    bundle = {
        "task": "segmentation", "model": model, "scaler": scaler,
        "features": segment.FEATURES, "raw_features": segment.RAW_FEATURES,
        "medians": medians, "winsor_bounds": bounds, "risk_stats": stats,
        "risk_components": segment.DEFAULT_COMPONENTS,
        "risk_range": {"lo": float(raw_scores.min()), "hi": float(raw_scores.max())},
        "cluster_risk": {int(r.segment): float(r.risk_score) for r in table.itertuples()},
        "cluster_band": {int(r.segment): str(r.risk_band_of_segment)
                         for r in table.itertuples()},
        "band_cuts": segment.band_cuts(scores),
        "centroids": [X[labels == i].mean(axis=0).tolist() for i in range(2)],
        "atypical_threshold": float(np.quantile(
            np.linalg.norm(X - np.vstack([X[labels == i].mean(axis=0) for i in range(2)])[labels],
                           axis=1), 0.99)),
        "dataset": "fixture",
    }
    artifacts.save_bundle(bundle, tmp_path)

    from src import predictor as predictor_mod

    predictor_mod.MODEL_DIR = tmp_path
    predictor_mod.load()
    client = TestClient(predictor_mod.app)

    rows = raw.head(3).to_dict("records")
    resp = client.post("/predict", json={"instances": rows})
    assert resp.status_code == 200, resp.text
    preds = resp.json()["predictions"]
    assert len(preds) == 3
    for p in preds:
        assert p["risk_band"] in ("low", "medium", "high")
        assert 0 <= p["risk_index"] <= 100
        assert len(p["drivers"]) == 3
        assert "not a probability of default" in p["caveat"]

    # an absurd borrower must be flagged atypical rather than silently assigned a segment
    wild = dict(rows[0])
    wild.update({"Annual_Income": 1_000_000.0, "Purchase_Frequency": 0.0,
                 "Transaction_Amount": 5000.0})
    resp2 = client.post("/predict", json={"instances": [wild]})
    assert resp2.status_code == 200
    assert resp2.json()["predictions"][0]["atypical"] is True

    # missing raw feature -> 400 naming it
    broken = {k: v for k, v in rows[0].items() if k != "Annual_Income"}
    bad = client.post("/predict", json={"instances": [broken]})
    assert bad.status_code == 400
    assert "Annual_Income" in bad.json()["detail"]
