"""Unsupervised risk segmentation for borrowers — no label, so no peeking at "default".

Why this file exists at all: the requested dataset has no outcome column (`docs/01-dataset-profile.md`)
and its columns are independent, so a supervised default classifier cannot be honest. What *can* be
built without a label is a segmentation plus an explicitly-stated risk ordering.

The honesty boundary is sharp and it is enforced here:

* The **segments** are discovered (KMeans / Gaussian mixture / Ward), scored by silhouette and
  bootstrap stability.
* The **risk order** is NOT discovered. It is a weighted composite of named strain indicators,
  with the weights written in the config file and reported in the artifact. It is a documented
  judgement, not an estimated probability of default. Nothing in this module claims a PD.

If the population turns out not to decompose (low silhouette), that is reported as a finding
rather than hidden by tuning k until a pretty number appears.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------- features
RAW_FEATURES = ["Age", "Annual_Income", "Spending_Score", "Purchase_Frequency",
                "Transaction_Amount"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Borrower-level strain features, built only from what the file actually contains.

    Assumption stated out loud: `Purchase_Frequency` is treated as purchases per month, so
    annual spend ≈ Transaction_Amount × Purchase_Frequency × 12. The source has no data
    dictionary; if that assumption is wrong every ratio scales uniformly and the segmentation
    ordering is unchanged, but the absolute ratio values are not meaningful.
    """
    out = df.copy()
    income = out["Annual_Income"].astype(float)
    txn = out["Transaction_Amount"].astype(float)
    freq = out["Purchase_Frequency"].astype(float)

    annual_spend = txn * freq * 12.0
    out["annual_spend_est"] = annual_spend
    out["spend_income_ratio"] = annual_spend / income.replace(0, np.nan)
    out["txn_to_monthly_income"] = txn / (income / 12.0).replace(0, np.nan)
    out["disposable_proxy"] = income - annual_spend
    out["log_income"] = np.log1p(income.clip(lower=0))
    return out


FEATURES = RAW_FEATURES + ["spend_income_ratio", "txn_to_monthly_income",
                           "disposable_proxy", "log_income"]

# ----------------------------------------------------------------------------- risk index
# Component -> (column, direction, weight). "direction=+1" means a *higher* value is riskier.
DEFAULT_COMPONENTS = {
    "spend_income_ratio":   {"direction": +1, "weight": 0.40},
    "log_income":           {"direction": -1, "weight": 0.25},
    "txn_to_monthly_income": {"direction": +1, "weight": 0.20},
    "Spending_Score":       {"direction": -1, "weight": 0.15},
}


def winsorize(df: pd.DataFrame, cols: list[str], lower: float = 0.01,
              upper: float = 0.99) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    bounds = {}
    for col in cols:
        lo, hi = out[col].quantile(lower), out[col].quantile(upper)
        bounds[col] = {"lower": float(lo), "upper": float(hi)}
        out[col] = out[col].clip(lo, hi)
    return out, bounds


def impute(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict]:
    """Median impute — but record the medians, because the predictor must reuse them."""
    out = frame.copy()
    medians = {}
    for col in features:
        med = float(out[col].median())
        medians[col] = med
        out[col] = out[col].fillna(med)
    return out, medians


def risk_score(frame: pd.DataFrame, components: dict, stats: dict | None = None) -> np.ndarray:
    """Weighted composite, standardised to 0-100 across the reference population."""
    stats = stats or {}
    total = np.zeros(len(frame))
    for col, spec in components.items():
        values = frame[col].astype(float)
        mean = float(stats.get(col, {}).get("mean", values.mean()))
        std = float(stats.get(col, {}).get("std", values.std(ddof=0))) or 1.0
        total += spec["weight"] * spec["direction"] * (values - mean) / std
    return total


def to_0_100(scores: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = (hi - lo) or 1.0
    return np.clip((scores - lo) / span * 100.0, 0, 100)


# ----------------------------------------------------------------------------- clustering
def candidate_models(k: int, seed: int) -> dict:
    return {
        "kmeans": KMeans(n_clusters=k, n_init=10, random_state=seed),
        "gmm": GaussianMixture(n_components=k, covariance_type="full", random_state=seed,
                               n_init=3),
        "ward": AgglomerativeClustering(n_clusters=k, linkage="ward"),
    }


def sweep(X: np.ndarray, seed: int, k_range=range(2, 9), min_share: float = 0.03) -> list[dict]:
    """Score every (model, k) candidate. Rejects degenerate k by cluster share."""
    rows = []
    for k in k_range:
        for name, model in candidate_models(k, seed).items():
            labels = fit_labels(model, X)
            n_unique = len(np.unique(labels))
            shares = np.bincount(labels) / len(labels)
            row = {
                "model": name, "k": k, "n_clusters_found": int(n_unique),
                "min_cluster_share": float(shares.min()),
            }
            if n_unique < 2:
                row.update(silhouette=np.nan, calinski=np.nan, davies=np.nan, rejected="<2 clusters")
            else:
                row.update(
                    silhouette=float(silhouette_score(X, labels)),
                    calinski=float(calinski_harabasz_score(X, labels)),
                    davies=float(davies_bouldin_score(X, labels)),
                    rejected=None if row["min_cluster_share"] >= min_share
                    else f"cluster below {min_share:.0%}",
                )
            rows.append(row)
    return rows


def fit_labels(model, X: np.ndarray) -> np.ndarray:
    if isinstance(model, GaussianMixture):
        return model.fit(X).predict(X)
    return model.fit_predict(X)


def stability(model_factory, X: np.ndarray, labels: np.ndarray, n_boot: int = 15,
              seed: int = 0) -> float:
    """Bootstrap ARI: refit on 80% resamples and compare cluster agreement with the reference.

    A segmentation that cannot be reproduced on a subsample is a quirk of the sample, not a
    structure in the population.
    """
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        model = model_factory()
        sub_labels = fit_labels(model, X[idx])
        scores.append(adjusted_rand_score(labels[idx], sub_labels))
    return float(np.mean(scores))


def choose(candidates: list[dict], stability_map: dict[tuple[str, int], float]) -> dict:
    """Selection rule, stated rather than implicit:

    highest silhouette among candidates that (a) were not rejected, (b) have bootstrap
    stability >= 0.70. If nothing clears stability, fall back to the most stable candidate and
    flag it — the caller must report that, not bury it.
    """
    usable = [c for c in candidates if c.get("rejected") is None and np.isfinite(c.get("silhouette", np.nan))]
    stable = [c for c in usable if stability_map.get((c["model"], c["k"]), 0) >= 0.70]
    pool = stable or usable
    if not pool:
        raise RuntimeError("no viable clustering candidate")
    best = max(pool, key=lambda c: c["silhouette"])
    best = dict(best)
    best["stability"] = stability_map.get((best["model"], best["k"]), 0.0)
    best["met_stability_bar"] = bool(stable)
    return best


def segment_table(df: pd.DataFrame, labels: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Per-segment profile in plain numbers — this is what a human reads.

    Column names avoid a leading underscore on purpose: `itertuples()` renames those to `_1`,
    which turns a readable loop into an AttributeError.
    """
    frame = df.copy()
    frame["segment"] = labels
    frame["risk"] = scores
    agg = frame.groupby("segment").agg(
        n=("risk", "size"),
        risk_score=("risk", "mean"),
        age=("Age", "mean"),
        income=("Annual_Income", "mean"),
        spending_score=("Spending_Score", "mean"),
        purchase_frequency=("Purchase_Frequency", "mean"),
        transaction_amount=("Transaction_Amount", "mean"),
        spend_income_ratio=("spend_income_ratio", "mean"),
    ).sort_values("risk_score", ascending=False).reset_index()
    agg["share"] = agg["n"] / agg["n"].sum()
    agg["risk_band_of_segment"] = pd.cut(agg["risk_score"], bins=[-1, 33.3, 66.7, 101],
                                         labels=["low", "medium", "high"]).astype(str)
    return agg


def band_cuts(scores: np.ndarray) -> dict:
    """Operational risk tiers from the index itself, independent of how many segments exist.

    With k=2 the segments are too coarse to triage with, so the band a borrower lands in comes
    from these cuts: bottom third = low, middle third = medium, top third = high.
    """
    return {"low_max": float(np.quantile(scores, 1 / 3)),
            "medium_max": float(np.quantile(scores, 2 / 3))}


def band_for(score: float, cuts: dict) -> str:
    if score <= cuts["low_max"]:
        return "low"
    if score <= cuts["medium_max"]:
        return "medium"
    return "high"


def score_rows(state: dict, raw: pd.DataFrame) -> list[dict]:
    """The single serving implementation, used by both the predictor and the verifier.

    Having one function instead of two copies is the point: `src/verify.py` compares the live
    endpoint against *this*, so a divergence can only come from the deployment, never from the
    verifier re-implementing the transform slightly differently.
    """
    frame = engineer(raw)
    for col, bounds in state["winsor_bounds"].items():
        frame[col] = frame[col].clip(bounds["lower"], bounds["upper"])
    for col, med in state["medians"].items():
        frame[col] = frame[col].fillna(med)

    features = state["features"]
    X = state["scaler"].transform(frame[features].to_numpy())
    model = state["model"]
    labels = model.predict(X) if hasattr(model, "predict") else model.fit_predict(X)

    centroids = np.asarray(state["centroids"])
    stats = state["risk_stats"]
    components = state["risk_components"]
    lo, hi = state["risk_range"]["lo"], state["risk_range"]["hi"]
    cuts = state.get("band_cuts") or {"low_max": 33.3, "medium_max": 66.7}
    threshold = float(state.get("atypical_threshold", np.inf))

    out = []
    for i, (label, x) in enumerate(zip(labels, X)):
        label = int(label)
        raw_score = 0.0
        for col, spec in components.items():
            mean = stats[col]["mean"]
            std = stats[col]["std"] or 1.0
            raw_score += spec["weight"] * spec["direction"] * (frame.iloc[i][col] - mean) / std
        risk = float(np.clip((raw_score - lo) / ((hi - lo) or 1.0) * 100.0, 0, 100))

        distance = float(np.linalg.norm(x - centroids[label]))
        gap = x - centroids[label]
        order = np.argsort(-np.abs(gap))[:3]

        out.append({
            "segment": label,
            "risk_index": round(risk, 2),
            "risk_band": band_for(risk, cuts),
            "distance_to_centroid": round(distance, 3),
            "atypical": bool(distance > threshold),
            "drivers": [{"feature": features[j], "z_vs_segment_centre": round(float(gap[j]), 3)}
                        for j in order],
            "caveat": ("risk_index ranks strain within this dataset; it is not a probability "
                       "of default"),
        })
    return out
