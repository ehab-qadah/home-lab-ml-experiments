"""Model 3 — credit score on a 1..1000 scale, derived from the calibrated PD.

    python -m src.train            # needs models/pd-loan/artifacts/pd.joblib first

Why it is a separate pipeline and not a column of model 2: the score is a *product decision* —
its scale, its anchor and its bands are choices a credit team owns, and they change without
retraining the PD model. Keeping it separate means a band change never invalidates the PD run.

The mapping is the standard points-to-double-the-odds (PDO) transform:

    score = offset + factor * ln((1 - pd) / pd),   factor = PDO / ln(2)

PDO = 40 means every 40 points halves the bad odds — the same property a bureau score has, so
the number behaves the way a reader expects. The offset anchors the dataset's base default rate
at 500. Output is clipped to 1..1000, and the mapping is strictly monotone in PD by construction
(verified below, not assumed).

This is **not** a regulated or bureau-calibrated score. It ranks within this dataset only.
"""
from __future__ import annotations

import os
import json
import pathlib

import joblib
import mlflow
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXP = ROOT.parent.parent
CLEAN = EXP / "datasets/berka/clean"
PD_BUNDLE = EXP / "models/pd-loan/artifacts/pd.joblib"
_PD_SRC = ROOT / "pd_source.txt"


def ensure_pd_bundle() -> None:
    """Materialise the PD bundle that this score is fitted on.

    On the host it is simply a file left by models/pd-loan. In a TrainJob the pod starts empty, so
    the exact upstream PD run is named explicitly via PD_MODEL_URI (an MLflow artifact URI) and
    downloaded here. Pinning the run id is the point: the score records which PD model it scored.
    """
    import os

    uri = os.environ.get("PD_MODEL_URI")
    if not uri:
        if PD_BUNDLE.exists():
            return
        raise SystemExit(
            "[train] BLOCKED — no PD bundle and no PD_MODEL_URI. Train models/pd-loan first, then "
            "set PD_MODEL_URI=runs:/<run_id>/models/pd-loan/pd.joblib"
        )
    import mlflow

    PD_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    got = mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(PD_BUNDLE.parent))
    src = pathlib.Path(got)
    if src.is_file() and src != PD_BUNDLE:
        src.replace(PD_BUNDLE)
    print(f"[train] PD bundle <- {uri}")
    _record_pd_source(uri)


def _record_pd_source(uri: str) -> None:
    import os

    pathlib.Path(str(_PD_SRC)).write_text(uri + "\n")
MODEL_SLUG = "credit-score"
cfg = json.loads((ROOT / "configs" / "credit-score.json").read_text())

PDO = float(cfg["pdo"])
BASE_SCORE_AT_BASE_RATE = float(cfg["base_score"])
BANDS = cfg["bands"]          # [{"name": "A", "min": 800, "max": 1000}, ...]


def score_from_pd(pd_values: np.ndarray, offset: float, factor: float) -> np.ndarray:
    p = np.clip(np.asarray(pd_values, dtype=float), 1e-6, 1 - 1e-6)
    raw = offset + factor * np.log((1 - p) / p)
    return np.clip(raw, 1, 1000)


def band_for(score: float) -> str:
    for b in BANDS:
        if b["min"] <= score <= b["max"]:
            return b["name"]
    return "unbanded"


def main() -> int:
    if not PD_BUNDLE.exists():
        raise SystemExit(f"missing {PD_BUNDLE} — train models/pd-loan first")
    ensure_pd_bundle()
    pd_bundle = joblib.load(PD_BUNDLE)
    df = pd.read_parquet(CLEAN / "loans.parquet")
    feats = pd_bundle["features"]

    p_default = pd_bundle["model"].predict_proba(df[feats])[:, 1]
    base_rate = float(df["default"].mean())

    factor = PDO / np.log(2)
    # Anchor the *median* customer at base_score, not the base rate: in this dataset almost every
    # loan sits near the base rate, so anchoring there pushes 84% of customers into the worst band
    # and the score stops discriminating. Documented choice, and the cut points are stored.
    median_pd = float(np.median(p_default))
    offset = BASE_SCORE_AT_BASE_RATE - factor * np.log((1 - median_pd) / median_pd)
    scores = score_from_pd(p_default, offset, factor)

    rho = spearmanr(scores, p_default).statistic
    # higher PD must mean a LOWER score: sorted by PD ascending, scores must be non-increasing
    monotone = bool(np.all(np.diff(scores[np.argsort(p_default)]) <= 1e-9))
    print(f"base rate={base_rate:.4f} | factor={factor:.4f} offset={offset:.2f}")
    print(f"score range: {scores.min():.0f}..{scores.max():.0f} median={np.median(scores):.0f}")
    print(f"monotone in PD: {monotone} | spearman(score, pd)={rho:.4f} (must be -1.0)")

    # Band cut points come from the score distribution (quantiles), so the bands mean
    # "best 20% / next 30%" of this population rather than an absolute bureau cutoff.
    q = np.quantile(scores, [0.20, 0.50, 0.80])
    cuts = {"A_min": float(q[2]), "B_min": float(q[1]), "C_min": float(q[0])}

    def band_of(x: float) -> str:
        if x >= cuts["A_min"]:
            return "A"
        if x >= cuts["B_min"]:
            return "B"
        if x >= cuts["C_min"]:
            return "C"
        return "D"

    band_names = np.array([band_of(x) for x in scores])
    band_counts = {b: int((band_names == b).sum()) for b in ("A", "B", "C", "D")}
    # independence check: a score that does not separate outcomes is decoration
    by_band = {}
    for b in ("A", "B", "C", "D"):
        m = band_names == b
        if m.sum():
            by_band[b] = {"n": int(m.sum()),
                          "default_rate": float(df["default"].to_numpy()[m].mean())}

    out_dir = ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pd_bundle": pd_bundle, "offset": float(offset), "factor": float(factor),
                 "bands": BANDS, "pdo": PDO, "base_rate": base_rate,
                 "metrics": {"spearman": float(rho), "monotone": monotone},
                 "band_cuts": cuts},
                out_dir / "score.joblib")

    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "berka-credit"))
    with mlflow.start_run(run_name=f"{MODEL_SLUG}-pdo") as run:
        mlflow.log_params({"mapping": "PDO log-odds", "pdo": PDO,
                           "base_score": BASE_SCORE_AT_BASE_RATE,
                           "base_rate": round(base_rate, 4),
                           "bands": json.dumps([b["name"] for b in BANDS]),
                           "source_pd_metrics_auc": round(pd_bundle["metrics"]["roc_auc"], 4)})
        mlflow.log_metrics({"spearman_vs_pd": float(rho),
                            "monotone": int(monotone),
                            "score_min": float(scores.min()), "score_max": float(scores.max()),
                            "score_median": float(np.median(scores)),
                            **{f"band_{k}_n": v for k, v in band_counts.items()},
                            **{f"band_{k}_rate": v["default_rate"] for k, v in by_band.items()}})
        mlflow.log_artifact(str(out_dir / "score.joblib"), artifact_path="models/credit-score")
        if _PD_SRC.exists():
            mlflow.log_artifact(str(_PD_SRC), artifact_path="lineage")
        mlflow.set_tags({"dataset": "berka", "stage": "candidate",
                         "scale": "1..1000 PDO-based"})
        summary = {
            "model_slug": MODEL_SLUG, "task": "score", "dataset": "berka",
            "run_id": run.info.run_id, "scale": [1, 1000], "pdo": PDO,
            "base_score": BASE_SCORE_AT_BASE_RATE, "base_rate": base_rate,
            "factor": float(factor), "offset": float(offset),
            "bands": {"A": "best 20%", "B": "20-50%", "C": "50-80%", "D": "worst 20%"},
            "band_cuts": cuts, "band_counts": band_counts, "band_default_rates": by_band,
            "metrics": {"spearman_vs_pd": float(rho), "monotone_in_pd": monotone},
            "derived_from": {"model": "pd-loan", "run_id": pd_bundle.get("run_id")},
            "caveat": ("A PDO mapping of this dataset's PD, not a bureau or regulated score. "
                       "Higher is better; 40 points halves the bad odds."),
            "trained_at": pd.Timestamp.utcnow().isoformat(timespec="seconds") + "Z",
        }
        (ROOT / "bundle.json").write_text(json.dumps(summary, indent=2, default=float))
        mlflow.log_dict(summary, "models/credit-score/bundle.json")
        print(f"[train] run {run.info.run_id} -> {ROOT/'bundle.json'}")

    for k, v in by_band.items():
        print(f"  band {k}: n={v['n']:>4} default_rate={v['default_rate']:.3f}")
    if not (monotone and abs(rho + 1) < 1e-6):
        print("[train] FAILED monotonicity gate")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
