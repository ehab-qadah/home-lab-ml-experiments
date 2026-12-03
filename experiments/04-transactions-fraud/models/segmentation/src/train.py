"""Customer segmentation (model 2): RFM-style behavioural clusters over cardholders.

No labels exist for "customer type", so this is unsupervised by necessity (ml-work decision guide).
k is chosen by silhouette over a documented sweep and then checked for stability with a bootstrap
ARI — a segmentation that changes every time you refit is a random number generator with a chart.

Features are per-client aggregates over the capped transaction window:
recency (days since last purchase), frequency (transactions), monetary (total spend), average
ticket, category diversity, online share, error rate, and fraud exposure. All are scaled; KMeans is
fitted on the scaled frame and each cluster is profiled in the original units for the UI.
"""
from __future__ import annotations

import json
import os
import pathlib

import joblib
import mlflow
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLEAN = ROOT.parent.parent / "datasets/transactions-fraud/clean"
ART = ROOT / "artifacts"
SEED = 42
K_RANGE = range(2, 9)


def build_features() -> pd.DataFrame:
    txn = pd.read_parquet(CLEAN / "transactions.parquet",
                          columns=["client_id", "date", "amount", "mcc", "is_online",
                                   "has_error", "is_fraud", "yearly_income", "credit_score",
                                   "total_debt", "credit_limit"])
    ref = txn["date"].max()
    g = txn.groupby("client_id")
    f = pd.DataFrame({
        "recency_days": (ref - g["date"].max()).dt.days,
        "frequency": g.size(),
        "monetary": g["amount"].sum().abs(),
        "avg_ticket": g["amount"].mean().abs(),
        "category_diversity": g["mcc"].nunique(),
        "online_share": g["is_online"].mean(),
        "error_rate": g["has_error"].mean(),
        "fraud_rate": g["is_fraud"].mean(),
        "yearly_income": g["yearly_income"].first(),
        "credit_score": g["credit_score"].first(),
        "total_debt": g["total_debt"].first(),
        "credit_limit": g["credit_limit"].first(),
    }).reset_index()
    f["utilisation"] = (f["monetary"] / f["credit_limit"].replace(0, np.nan)).clip(0, 5)
    f["debt_to_income"] = f["total_debt"] / f["yearly_income"].replace(0, np.nan)
    return f.dropna(subset=["yearly_income"]).reset_index(drop=True)


FEATURES = ["recency_days", "frequency", "monetary", "avg_ticket", "category_diversity",
            "online_share", "error_rate", "utilisation", "debt_to_income"]


def main() -> int:
    from sklearn.cluster import KMeans
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    np.random.seed(SEED)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "transactions-fraud"))
    f = build_features()
    X = f[FEATURES].fillna(f[FEATURES].median())
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)

    with mlflow.start_run(run_name="segmentation-kmeans") as run:
        sweep = {}
        for k in K_RANGE:
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
            sweep[k] = {"silhouette": float(silhouette_score(Xs, km.labels_)),
                        "calinski": float(calinski_harabasz_score(Xs, km.labels_)),
                        "davies": float(davies_bouldin_score(Xs, km.labels_))}
        k = max(sweep, key=lambda x: sweep[x]["silhouette"])
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xs)
        labels = km.labels_

        # stability: refit on 80% bootstrap samples, compare to the full-fit labels via ARI
        from sklearn.metrics import adjusted_rand_score
        rng = np.random.default_rng(SEED)
        aris = []
        for _ in range(10):
            idx = rng.choice(len(Xs), size=int(0.8 * len(Xs)), replace=True)
            lab = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Xs[idx])
            aris.append(adjusted_rand_score(labels[idx], lab))
        ari = float(np.mean(aris))

        f["segment"] = labels
        prof = (f.groupby("segment")
                 .agg(n=("segment", "size"), recency=("recency_days", "mean"),
                      frequency=("frequency", "mean"), monetary=("monetary", "mean"),
                      avg_ticket=("avg_ticket", "mean"), utilisation=("utilisation", "mean"),
                      debt_to_income=("debt_to_income", "mean"), fraud_rate=("fraud_rate", "mean"),
                      credit_score=("credit_score", "mean"))
                 .reset_index())
        prof["share"] = prof["n"] / prof["n"].sum()
        # name segments by spend, high -> low: the only ordering the data supports
        order = prof.sort_values("monetary", ascending=False)["segment"].tolist()
        names = ["high-value", "established", "occasional", "low-activity", "dormant", "niche",
                 "small", "other"]
        label_map = {int(s): names[i] if i < len(names) else f"segment {i}" for i, s in enumerate(order)}
        prof["label"] = prof["segment"].map(label_map)

        metrics = {"k": float(k), "silhouette": sweep[k]["silhouette"],
                   "calinski_harabasz": sweep[k]["calinski"], "davies_bouldin": sweep[k]["davies"],
                   "stability_ari": ari, "n_clients": float(len(f))}
        mlflow.log_params({"k_range": f"{K_RANGE.start}-{K_RANGE.stop-1}", "seed": SEED,
                           "features": ",".join(FEATURES), "n_features": len(FEATURES)})
        mlflow.log_metrics(metrics)
        print("[train] " + json.dumps({k2: round(v, 5) for k2, v in metrics.items()}))

        ART.mkdir(parents=True, exist_ok=True)
        bundle = {"kind": "kmeans", "scaler": sc, "kmeans": km, "features": FEATURES,
                  "label_map": label_map, "profile": prof.to_dict(orient="records"),
                  "metrics": metrics, "run_id": run.info.run_id}
        joblib.dump(bundle, ART / "segmentation.joblib")
        mlflow.log_artifact(str(ART / "segmentation.joblib"), artifact_path="models/segmentation")
        (ROOT / "bundle.json").write_text(json.dumps({
            "model_slug": "segmentation", "task": "customer segmentation (unsupervised)",
            "run_id": run.info.run_id, "metrics": metrics, "features": FEATURES,
            "segments": prof.to_dict(orient="records"),
            "caveat": "No customer-type labels exist; clusters are descriptive, not predictive.",
        }, indent=2, default=float))
        print(f"[train] run {run.info.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
