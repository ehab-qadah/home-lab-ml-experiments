"""Model 2 — probability of default for a given loan amount.

    python -m src.train

The label comes from `loan.status` (B = finished unpaid, D = running in trouble) — a real
observed outcome, so this is supervised. The loan **amount is a feature**, which is what makes
the endpoint useful for "what if we lend this customer X instead".

Leakage controls that decide whether the number is usable:
  * `status` is the label and never a feature; `loan_id` is an identifier.
  * every behavioural feature was computed in data_prep strictly before `loan.date`.
  * grouped CV by `account_id` — 682 loans across ~4500 accounts, and a customer with two loans
    must not sit on both sides of a fold.
  * threshold from a cost matrix (missed default costs 10x a rejected good borrower), never 0.5.
"""
from __future__ import annotations

import os
import json
import pathlib

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLEAN = ROOT.parent.parent / "datasets/berka/clean"
MODEL_SLUG = "pd-loan"
COST_FN, COST_FP = 10.0, 1.0
cfg = json.loads((ROOT / "configs" / "pd-loan.json").read_text())

# `date` is excluded deliberately: loan.status correlates with recency (C/D are running loans,
# A/B are finished ones), so a raw loan date lets the model separate "old" from "new" and inflates
# AUC without knowing anything about the borrower. Caught by reading the SHAP reasons on the live
# endpoint, where `num__date` appeared as a top-3 driver.
DROP = {"loan_id", "account_id", "cutoff", "default", "status", "loan_year", "date"}


def load() -> pd.DataFrame:
    df = pd.read_parquet(CLEAN / "loans.parquet")
    return df


def split_cols(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    feats = [c for c in df.columns if c not in DROP]
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in feats if c not in num]
    return num, cat


def preprocessor(num: list[str], cat: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="NA")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.02))]),
         cat),
    ], remainder="drop")


def metrics(y, p, thr) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    pred = (p >= thr).astype(int)
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "ks": float(np.max(tpr - fpr)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": float(thr),
        "expected_cost": float((fn * COST_FN + fp * COST_FP) / len(y)),
        "tp": int(((pred == 1) & (y == 1)).sum()), "fp": fp, "fn": fn,
        "tn": int(((pred == 0) & (y == 0)).sum()),
        "n": int(len(y)), "base_rate": float(np.mean(y)),
    }


def best_threshold(y, p) -> tuple[float, float]:
    grid = np.linspace(0.02, 0.98, 193)
    costs = [(t, ((1 - ((p >= t).astype(int)) & y).sum() * COST_FN
                  + ((p >= t).astype(int) & (1 - y)).sum() * COST_FP) / len(y)) for t in grid]
    best = min(c for _, c in costs)
    return float(max(t for t, c in costs if c <= best + 1e-12)), float(best)


def main() -> int:
    df = load()
    num, cat = split_cols(df)
    y = df["default"].to_numpy()
    groups = df["account_id"].to_numpy()
    print(f"loans={len(df):,} default={y.mean():.3f} | numeric={len(num)} categorical={len(cat)}")

    oof = np.zeros(len(df))
    fold_auc = []
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (tr, te) in enumerate(sgkf.split(df, y, groups)):
        pre = preprocessor(num, cat)
        Xtr = pre.fit_transform(df.iloc[tr])
        Xte = pre.transform(df.iloc[te])
        m = lgb.LGBMClassifier(**cfg["lgbm"]).fit(Xtr, y[tr])
        oof[te] = m.predict_proba(Xte)[:, 1]
        a = roc_auc_score(y[te], oof[te]) if len(np.unique(y[te])) > 1 else float("nan")
        fold_auc.append(a)
        print(f"  fold {i}: n_train={len(tr)} n_test={len(te)} auc={a:.4f}")

    thr, cost = best_threshold(y, oof)
    m_oof = metrics(y, oof, thr)
    print(f"oof: auc={m_oof['roc_auc']:.4f} pr_auc={m_oof['pr_auc']:.4f} "
          f"ks={m_oof['ks']:.3f} brier={m_oof['brier']:.4f} thr={thr:.3f}")

    pre = preprocessor(num, cat)
    X = pre.fit_transform(df)
    base = lgb.LGBMClassifier(**cfg["lgbm"]).fit(X, y)
    cal = CalibratedClassifierCV(
        Pipeline([("pre", preprocessor(num, cat)),
                  ("clf", lgb.LGBMClassifier(**cfg["lgbm"]))]),
        method="isotonic", cv=3).fit(df[num + cat], y)

    # logistic baseline on the same folds/transform, for the "must beat a scorecard" gate
    oof_lr = np.zeros(len(df))
    for tr, te in sgkf.split(df, y, groups):
        p2 = preprocessor(num, cat)
        lr = LogisticRegression(max_iter=3000, class_weight="balanced")
        lr.fit(p2.fit_transform(df.iloc[tr]), y[tr])
        oof_lr[te] = lr.predict_proba(p2.transform(df.iloc[te]))[:, 1]
    m_lr = metrics(y, oof_lr, 0.5)
    print(f"baseline logistic: auc={m_lr['roc_auc']:.4f} brier={m_lr['brier']:.4f}")
    beats = m_oof["roc_auc"] > m_lr["roc_auc"]

    out_dir = ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": cal, "features": num + cat, "num": num, "cat": cat,
                 "threshold": thr, "metrics": m_oof, "lgbm": cfg["lgbm"]},
                out_dir / "pd.joblib")

    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "berka-credit"))
    with mlflow.start_run(run_name=f"{MODEL_SLUG}-lgbm") as run:
        mlflow.log_params({"model": "lightgbm-isotonic", "n": len(df),
                           "features": len(num + cat), "cost_fn": COST_FN, "cost_fp": COST_FP,
                           "cv": "StratifiedGroupKFold(5) by account_id",
                           **{f"lgbm_{k}": v for k, v in cfg["lgbm"].items()}})
        mlflow.log_metrics({f"lgbm_{k}": v for k, v in m_oof.items()
                            if isinstance(v, (int, float))})
        mlflow.log_metrics({f"logistic_{k}": v for k, v in m_lr.items()
                            if isinstance(v, (int, float))})
        mlflow.log_metrics({"fold_auc_mean": float(np.nanmean(fold_auc)),
                            "beats_logistic": int(beats)})
        mlflow.log_dict({"oof_metrics": m_oof, "baseline": m_lr,
                         "folds": fold_auc}, "models/pd-loan/eval.json")
        mlflow.log_artifact(str(out_dir / "pd.joblib"), artifact_path="models/pd-loan")
        mlflow.set_tags({"dataset": "berka", "stage": "candidate",
                         "label": "loan.status in {B,D}"})

        summary = {
            "model_slug": MODEL_SLUG, "task": "classification", "dataset": "berka",
            "run_id": run.info.run_id, "target": "default within the loan term",
            "target_definition": "loan.status in {B,D}",
            "metrics": m_oof, "baseline_logistic": m_lr, "beats_logistic": bool(beats),
            "threshold_from": "cost matrix FN=10x FP",
            "amount_is_a_feature": True,
            "caveat": ("682 loans, 76 defaults — small-sample; treat the score as a ranking aid. "
                       "Amount is an input, so PD moves with the requested loan size."),
            "trained_at": pd.Timestamp.utcnow().isoformat(timespec="seconds") + "Z",
        }
        (ROOT / "bundle.json").write_text(json.dumps(summary, indent=2, default=float))
        mlflow.log_dict(summary, "models/pd-loan/bundle.json")
        print(f"[train] run {run.info.run_id} -> {ROOT/'bundle.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
