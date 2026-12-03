"""Train the unsupervised risk segmentation and log it to MLflow.

    python -m src.train_segments --config configs/segmentation.yaml
    python -m src.train_segments --dry-run          # evaluate candidates, no MLflow

What gets reported, and why each number is there:

* silhouette / Calinski-Harabasz / Davies-Bouldin  -> is there structure at all
* bootstrap ARI                                    -> would it survive another sample
* per-segment profile + risk band                   -> what the segments *mean*
* the risk-index weights, echoed into the run       -> so the ordering is auditable

There is no accuracy, precision, recall or AUC in this run. Without labels those numbers
cannot be computed, and any that appear would be fabricated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import artifacts, segment
from .catalog import get
from .clean import clean_transactions

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path) -> dict:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text())
    for key in ("dataset", "clustering", "risk_index", "serving"):
        if key not in cfg:
            raise SystemExit(f"config {path} missing section {key!r}")
    weights = sum(c["weight"] for c in cfg["risk_index"]["components"].values())
    if abs(weights - 1.0) > 1e-6:
        raise SystemExit(f"risk_index weights must sum to 1.0, got {weights}")
    return cfg


def prepared(ds, cfg: dict) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(ds.local_path)
    cleaned, report = clean_transactions(raw, id_column=ds.id_column or "Customer_ID",
                                         dedupe=cfg["dataset"].get("dedupe", "aggregate"))
    frame = segment.engineer(cleaned)
    frame, bounds = segment.winsorize(frame, segment.FEATURES)
    frame, medians = segment.impute(frame, segment.FEATURES)
    meta = {"clean_report": report, "bounds": bounds, "medians": medians}
    return frame, meta


def plot_artifacts(X_scaled: np.ndarray, labels: np.ndarray, scores: np.ndarray,
                   candidates: list[dict], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    coords = PCA(n_components=2, random_state=0).fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=6, alpha=0.7)
    ax.set_title("Segments in PCA space (2 components)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.colorbar(sc, ax=ax, label="segment")
    p = out_dir / "segments_pca.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    valid = [c for c in candidates if c.get("rejected") is None and np.isfinite(c.get("silhouette", np.nan))]
    if valid:
        fig, ax = plt.subplots(figsize=(7, 4))
        for name in sorted({c["model"] for c in valid}):
            pts = sorted([c for c in valid if c["model"] == name], key=lambda c: c["k"])
            ax.plot([c["k"] for c in pts], [c["silhouette"] for c in pts], "o-", label=name)
        ax.set_xlabel("k")
        ax.set_ylabel("silhouette")
        ax.set_title("Silhouette by k and algorithm")
        ax.legend()
        p = out_dir / "silhouette.png"
        fig.savefig(p, dpi=130, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores, bins=40, color="#4c72b0")
    ax.set_xlabel("risk index (0-100)")
    ax.set_ylabel("borrowers")
    ax.set_title("Risk index distribution")
    p = out_dir / "risk_distribution.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    return paths


def run(config_path: str, *, dry_run: bool = False) -> dict:
    cfg = load_config(config_path)
    ds = get(cfg["dataset"]["key"])
    frame, meta = prepared(ds, cfg)
    features = segment.FEATURES

    scaler = segment.StandardScaler().fit(frame[features].to_numpy())
    X = scaler.transform(frame[features].to_numpy())

    print(meta["clean_report"].summary())
    print(f"[segment] {len(frame):,} borrowers x {len(features)} features")

    lo, hi = cfg["clustering"]["k_range"]
    candidates = segment.sweep(X, cfg.get("seed", 42), k_range=range(lo, hi + 1),
                               min_share=cfg["clustering"]["min_cluster_share"])
    for c in candidates:
        print(f"  {c['model']:<7s} k={c['k']}  silhouette={c.get('silhouette', float('nan')):.4f}"
              f"  min_share={c['min_cluster_share']:.3f}  {c.get('rejected') or ''}")

    # Stability is expensive, so only the strongest few candidates are bootstrapped.
    ranked = [c for c in candidates if c.get("rejected") is None
              and np.isfinite(c.get("silhouette", np.nan))]
    ranked.sort(key=lambda c: -c["silhouette"])
    stability_map = {}
    for c in ranked[:4]:
        factory = (lambda m=c["model"], k=c["k"]: segment.candidate_models(k, cfg.get("seed", 42))[m])
        labels = segment.fit_labels(factory(), X)
        ari = segment.stability(factory, X, labels, n_boot=cfg["clustering"]["n_boot"],
                                seed=cfg.get("seed", 42))
        stability_map[(c["model"], c["k"])] = ari
        print(f"  stability {c['model']} k={c['k']}: ARI={ari:.3f}")

    best = segment.choose(candidates, stability_map)
    print(f"[segment] chosen: {best['model']} k={best['k']} "
          f"silhouette={best['silhouette']:.4f} stability={best['stability']:.3f} "
          f"(met bar: {best['met_stability_bar']})")

    model = segment.candidate_models(best["k"], cfg.get("seed", 42))[best["model"]]
    labels = segment.fit_labels(model, X)
    centroids = np.vstack([X[labels == i].mean(axis=0) for i in range(best["k"])])

    components = cfg["risk_index"]["components"]
    stats = {c: {"mean": float(frame[c].mean()), "std": float(frame[c].std(ddof=0))}
             for c in components}
    raw_scores = segment.risk_score(frame, components, stats)
    scores = segment.to_0_100(raw_scores, float(raw_scores.min()), float(raw_scores.max()))

    # How far a typical member sits from its own centroid. Anything beyond the 99th percentile
    # at serving time is flagged as atypical instead of being given a confident segment label.
    own = np.linalg.norm(X - centroids[labels], axis=1)
    atypical_threshold = float(np.quantile(own, 0.99))
    print(f"[segment] atypical threshold (p99 centroid distance): {atypical_threshold:.3f}")

    table = segment.segment_table(frame, labels, scores)
    cuts = segment.band_cuts(scores)
    cluster_risk = {int(r.segment): float(r.risk_score) for r in table.itertuples()}
    cluster_band = {int(r.segment): str(r.risk_band_of_segment) for r in table.itertuples()}
    print(f"[segment] band cuts: low<= {cuts['low_max']:.1f}  medium<= {cuts['medium_max']:.1f}")

    summary = {
        "model": best["model"], "k": best["k"], "silhouette": best["silhouette"],
        "stability": best["stability"], "met_stability_bar": best["met_stability_bar"],
        "calinski": best.get("calinski"), "davies": best.get("davies"),
        "n_borrowers": int(len(frame)),
        "segments": table.to_dict("records"),
        "risk_weights": components,
        "caveat": ("Segments are discovered; the risk ORDER is a documented weighted composite "
                   "of strain indicators, not an estimated probability of default. There are no "
                   "labels in this dataset, so no accuracy/AUC is reported anywhere."),
    }

    if dry_run:
        print(json.dumps(table.to_dict("records"), indent=2, default=str))
        return {"summary": summary, "dry_run": True}

    import mlflow

    out_dir = ROOT / "artifacts" / "segments"
    figures = plot_artifacts(X, labels, scores, candidates, out_dir / "figures")
    bundle = {
        "task": "segmentation",
        "model": model,
        "scaler": scaler,
        "features": features,
        "raw_features": segment.RAW_FEATURES,
        "medians": meta["medians"],
        "winsor_bounds": meta["bounds"],
        "risk_stats": stats,
        "risk_components": components,
        "risk_range": {"lo": float(raw_scores.min()), "hi": float(raw_scores.max())},
        "cluster_risk": cluster_risk,
        "cluster_band": cluster_band,
        "band_cuts": cuts,
        "centroids": centroids.tolist(),
        "atypical_threshold": atypical_threshold,
        "selection": {"model": best["model"], "k": best["k"],
                      "silhouette": best["silhouette"], "stability": best["stability"]},
        "format_version": 2,
        "dataset": ds.key,
    }

    run_name = cfg.get("run_name") or f"{ds.key}-{best['model']}-k{best['k']}"
    mlflow.set_experiment(cfg.get("experiment", "borrower-risk-segmentation"))
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "dataset": ds.key, "algorithm": best["model"], "k": best["k"],
            "n_borrowers": len(frame), "n_features": len(features),
            "min_cluster_share": cfg["clustering"]["min_cluster_share"],
            "k_range": f"{lo}-{hi}", "seed": cfg.get("seed", 42),
            **{f"w_{c}": s["weight"] for c, s in components.items()},
        })
        mlflow.log_metrics({
            "silhouette": float(best["silhouette"]),
            "stability_ari": float(best["stability"]),
            "calinski_harabasz": float(best.get("calinski") or np.nan),
            "davies_bouldin": float(best.get("davies") or np.nan),
            "n_segments": float(best["k"]),
        })
        mlflow.log_dict(summary, "segmentation/summary.json")
        mlflow.log_dict({"candidates": candidates,
                         "stability": {f"{k[0]}-k{k[1]}": v for k, v in stability_map.items()}},
                        "segmentation/candidates.json")
        mlflow.log_dict(artifacts.dataset_digest(ds), "data/dataset_manifest.json")
        for p in figures:
            mlflow.log_artifact(str(p), artifact_path="figures")

        bundle_path = artifacts.save_bundle(bundle, out_dir / run.info.run_id)
        mlflow.log_artifact(str(bundle_path), artifact_path="bundle")
        mlflow.set_tags({
            "dataset": ds.key, "task": "segmentation", "labelled": "false",
            "stage": "candidate",
            "note": "no labels: risk order is a documented composite, not a PD",
        })

        try:
            from . import publish

            uri = publish.publish_bundle(bundle_path.parent, cfg, run.info.run_id,
                                         cfg["serving"]["service_name"])
            mlflow.set_tag("bundle_s3_uri", uri)
            print(f"[segment] published {uri}")
        except Exception as exc:  # noqa: BLE001
            print(f"[segment] WARNING bundle not published: {type(exc).__name__}: {exc}")

        print(f"[segment] mlflow run {run.info.run_id}")
        print(json.dumps(table.to_dict("records"), indent=2, default=str))
        return {"run_id": run.info.run_id, "summary": summary, "bundle": str(bundle_path)}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "segmentation.yaml"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    run(args.config, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
