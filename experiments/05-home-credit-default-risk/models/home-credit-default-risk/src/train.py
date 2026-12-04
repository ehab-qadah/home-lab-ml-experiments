"""Train, evaluate and register the borrower-default model.

Shape of the run:
  clean -> grouped CV (same borrower never on both sides) -> LightGBM + logistic baseline
        -> isotonic calibration on out-of-fold scores -> cost-derived threshold
        -> SHAP reason codes -> MLflow (params, metrics, plots, model bundle, dataset digest)

Both models are fit on identical folds with an identical fitted preprocessor, so the
comparison is a model comparison and not a pipeline comparison.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import evaluate
from .catalog import get
from .clean import clean_transactions, profile, write_report
from .features import SKEWED_HINTS, build_preprocessor, split_columns

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------------- config
def load_config(path: str | Path) -> dict:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text())
    missing = [k for k in ("dataset", "split", "model", "serving") if k not in cfg]
    if missing:
        raise SystemExit(f"config {path} missing section(s): {missing}")
    return cfg


# ----------------------------------------------------------------------------- data
def load_frame(ds) -> pd.DataFrame:
    """Prefer the prepared frame over the raw application table.

    Home Credit is nine tables; `prepare.py` aggregates the eight histories onto SK_ID_CURR and
    writes parquet. Training reads that, never the raw CSV — the aggregation is data preparation,
    and re-deriving it inside the fit would make the training job a data job.
    """
    prepared = ds.local_dir / "clean" / "train.parquet"
    if prepared.exists():
        return pd.read_parquet(prepared)
    path = ds.local_path
    if not path.exists():
        raise SystemExit(f"{path} not found — run `python -m src.pull {ds.key}` first")
    return pd.read_csv(path)


def prepare(df: pd.DataFrame, ds, cfg: dict) -> tuple[pd.DataFrame, dict]:
    # One row per application: `prepare.py` already dropped the ids, so there is no entity to
    # group on and the CV is plain stratified. Grouping mattered for the transaction datasets,
    # where the same customer appears many times; here repetition would be a bug in the join.
    from .clean import CleanReport
    report = CleanReport(rows_in=len(df), rows_out=len(df))
    target = ds.require_target()
    if target not in df.columns:
        raise SystemExit(
            f"target column '{target}' is declared in the catalog but absent from "
            f"{ds.local_path.name}; columns are {list(df.columns)}"
        )

    drop = list(cfg["dataset"].get("drop_columns", [])) + list(ds.leaky)
    if ds.id_column and ds.id_column not in drop:
        drop.append(ds.id_column)     # an id is never a feature, only a grouping key
    # The label is NEVER a feature. It used to survive into X because only the preprocessor's
    # column selection excluded it: the fit was clean (AUC 0.78, not 1.0) but the bundle's
    # required-feature schema listed TARGET, so the endpoint rejected every real caller with
    # "missing required feature(s): ['TARGET']" — and a future refactor could have made it real
    # leakage without changing a single line of the model.
    if target not in drop:
        drop.append(target)

    y = (df[target] == ds.positive_label).astype(int)
    X = df.drop(columns=[c for c in drop if c in df.columns])
    return X, {"y": y, "target": target, "drop": drop, "clean_report": report,
               "groups": df[ds.id_column] if ds.id_column in df.columns else None}


# ----------------------------------------------------------------------------- models
def make_models(cfg: dict, pos_weight: float) -> dict:
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression

    mc = cfg["model"]
    lgbm = LGBMClassifier(
        objective="binary",
        n_estimators=int(mc.get("n_estimators", 600)),
        learning_rate=float(mc.get("learning_rate", 0.03)),
        num_leaves=int(mc.get("num_leaves", 31)),
        min_child_samples=int(mc.get("min_child_samples", 40)),
        subsample=float(mc.get("subsample", 0.9)),
        subsample_freq=1,
        colsample_bytree=float(mc.get("colsample_bytree", 0.9)),
        reg_lambda=float(mc.get("reg_lambda", 1.0)),
        # Class weighting rather than SMOTE: resampling inflates the score and corrupts the
        # probability scale, and a PD that is not calibrated is not usable for pricing.
        scale_pos_weight=pos_weight,
        random_state=int(cfg.get("seed", 42)),
        n_jobs=int(mc.get("n_jobs", 4)),
        verbose=-1,
    )
    logistic = LogisticRegression(
        max_iter=2000, class_weight="balanced", C=float(mc.get("C", 1.0)),
        random_state=int(cfg.get("seed", 42)),
    )
    return {"lightgbm": lgbm, "logistic": logistic}


def cv_scores(model, X, y, groups, preprocessor, cfg: dict) -> dict:
    """Out-of-fold probabilities, with the preprocessor refit inside every fold."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    n_splits = int(cfg["split"].get("n_folds", 5))
    use_groups = cfg["split"].get("strategy") == "group_by_customer" and groups is not None
    splitter = (StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg.get("seed", 42))
                if use_groups else
                StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.get("seed", 42)))

    oof = np.zeros(len(X))
    folds = []
    iterator = (splitter.split(X, y, groups) if use_groups else splitter.split(X, y))
    for fold, (tr, te) in enumerate(iterator):
        pre = clone(preprocessor)
        Xtr = pre.fit_transform(X.iloc[tr])
        Xte = pre.transform(X.iloc[te])
        est = clone(model)
        est.fit(Xtr, y.iloc[tr])
        p = est.predict_proba(Xte)[:, 1]
        oof[te] = p
        folds.append({
            "fold": fold,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "roc_auc": float(evaluate.binary_metrics(
                y.iloc[te], p, 0.5, 1.0, 1.0)["roc_auc"]),
        })
        print(f"  fold {fold}: n_train={len(tr):,} n_test={len(te):,} "
              f"auc={folds[-1]['roc_auc']:.4f}")
    return {"oof": oof, "folds": folds}


# ----------------------------------------------------------------------------- main
def run(config_path: str, *, dry_run: bool = False) -> dict:
    cfg = load_config(config_path)
    ds = get(cfg["dataset"]["key"])

    print(f"[train] dataset={ds.key} target={ds.target!r}")
    if dry_run:
        print("[train] dry run: validating plumbing only, no MLflow run will be created")

    raw = load_frame(ds)
    X, meta = prepare(raw, ds, cfg)
    y = meta["y"]

    costs = cfg["serving"]["costs"]
    cost_fn, cost_fp = float(costs["false_negative"]), float(costs["false_positive"])

    numeric, categorical = split_columns(X, target=meta["target"], drop=[])
    skew = {c: any(h in c.lower() for h in SKEWED_HINTS) for c in numeric}
    preprocessor = build_preprocessor(numeric, categorical, skew)
    print(f"[train] {len(numeric)} numeric / {len(categorical)} categorical features, "
          f"{y.mean():.3f} positive rate over {len(X):,} rows")
    print(meta["clean_report"].summary())

    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    results, fitted = {}, {}
    for name, model in make_models(cfg, pos_weight).items():
        print(f"[train] {name}: {cfg['split'].get('n_folds', 5)}-fold "
              f"{cfg['split'].get('strategy')}")
        cv = cv_scores(model, X, y, meta["groups"], preprocessor, cfg)
        thr, cost = evaluate.best_threshold_by_cost(y, cv["oof"], cost_fn, cost_fp)
        metrics = evaluate.binary_metrics(y, cv["oof"], thr, cost_fn, cost_fp)
        results[name] = {
            "metrics": metrics,
            "folds": cv["folds"],
            "calibration": evaluate.calibration_points(y, cv["oof"]),
            "lift": evaluate.lift_table(y, cv["oof"]),
            "oof": cv["oof"],
        }
        print(f"[train] {name}: auc={metrics['roc_auc']:.4f} "
              f"pr_auc={metrics['pr_auc']:.4f} brier={metrics['brier']:.4f} "
              f"ks={metrics['ks']:.3f} thr={thr:.3f}")

    primary = cfg["model"].get("primary", "lightgbm")
    print(f"[train] primary={primary}  "
          f"(baseline={cfg['model'].get('baseline', 'logistic')})")

    if dry_run:
        return {"results": {k: v["metrics"] for k, v in results.items()}, "dry_run": True}

    return finalize(cfg, ds, X, y, meta, results, primary, cost_fn, cost_fp)


def finalize(cfg, ds, X, y, meta, results, primary, cost_fn, cost_fp) -> dict:
    """Fit the primary model on all folds' worth of data, calibrate, log, register."""
    import mlflow
    import mlflow.sklearn
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline

    from . import artifacts

    cfg_model = cfg["model"]
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    base = make_models(cfg, pos_weight)[primary]
    numeric, categorical = split_columns(X, target=meta["target"], drop=[])
    skew = {c: any(h in c.lower() for h in SKEWED_HINTS) for c in numeric}
    pre = build_preprocessor(numeric, categorical, skew)

    pipe = Pipeline([("pre", pre), ("clf", base)])
    # Isotonic on top of the whole pipeline: the calibrator sees the same transform serving
    # will, so the probabilities the endpoint returns are the ones that were calibrated.
    calibrated = CalibratedClassifierCV(pipe, method="isotonic", cv=3)
    calibrated.fit(X, y)

    # Evaluate on OUT-OF-FOLD scores, never on the rows the model was fitted to. The final
    # calibrated model above is refit on all of X, so scoring X with it reports how well it
    # memorised, not how well it will rank a new applicant — the earlier version did exactly
    # that and produced an AUC indistinguishable from the CV one by luck.
    #
    # The threshold has to live on the CALIBRATED scale, because that is what the endpoint
    # returns. So: map the held-out scores through an isotonic fit of (oof -> y), then take the
    # cost-optimal cut on those.
    from sklearn.isotonic import IsotonicRegression

    oof = results[primary]["oof"]
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
    calibrated_oof = iso.predict(oof)
    thr, _ = evaluate.best_threshold_by_cost(y, calibrated_oof, cost_fn, cost_fp)
    metrics_final = evaluate.binary_metrics(y, calibrated_oof, thr, cost_fn, cost_fp)

    run_name = cfg.get("run_name") or f"{ds.key}-{primary}"
    mlflow.set_experiment(cfg.get("experiment", "home-credit-default-risk"))
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "dataset": ds.key, "target": meta["target"], "primary": primary,
            "n_rows": len(X), "n_features": X.shape[1],
            "n_numeric": len(numeric), "n_categorical": len(categorical),
            "pos_weight": round(pos_weight, 4), "seed": cfg.get("seed", 42),
            "split_strategy": cfg["split"].get("strategy"),
            "n_folds": cfg["split"].get("n_folds", 5),
            "calibration": "isotonic",
            **{f"lgbm_{k}": v for k, v in cfg_model.items()
               if k not in ("primary", "baseline")},
        })
        mlflow.log_param("cost_fn", cost_fn)
        mlflow.log_param("cost_fp", cost_fp)

        for name, res in results.items():
            for key, value in res["metrics"].items():
                mlflow.log_metric(f"{name}_{key}", float(value))
            mlflow.log_dict(res["calibration"], f"calibration/{name}.json")
            mlflow.log_dict(res["lift"], f"lift/{name}.json")

        mlflow.log_dict(meta["clean_report"].as_dict(), "data/clean_report.json")
        mlflow.log_dict(profile(X), "data/feature_profile.json")
        mlflow.log_dict(artifacts.dataset_digest(ds), "data/dataset_manifest.json")

        figures = artifacts.plots(results, y)
        for path in figures:
            mlflow.log_artifact(str(path), artifact_path="figures")

        shap_summary = artifacts.shap_values(calibrated, X, primary)
        if shap_summary:
            mlflow.log_dict(shap_summary, "explainability/shap_top_features.json")

        bundle = artifacts.model_bundle(calibrated, X, threshold=thr, primary=primary,
                                        dataset=ds.key, target=meta["target"],
                                        metrics=metrics_final, cost_fn=cost_fn,
                                        cost_fp=cost_fp)
        # The operating point that actually ships. Without this the run only carries the
        # CV-stage threshold measured on uncalibrated scores (0.4926) and a reader — or the UI —
        # would quote a number 5.5x away from what the endpoint applies (0.0888 on the calibrated
        # scale). Log both, with names that say which scale each belongs to.
        for key, value in metrics_final.items():
            mlflow.log_metric(f"primary_{key}", float(value))
        mlflow.log_param("threshold_scale", "calibrated_oof")
        bundle_path = artifacts.save_bundle(bundle, ROOT / "artifacts" / run.info.run_id)
        mlflow.log_artifact(str(bundle_path), artifact_path="bundle")

        # Publish next to the run id so the InferenceService can fetch it by URI. A failure here
        # (no S3 creds in a local run) must not throw away a good training run, so it is logged
        # and left to scripts/03_train.sh to complete.
        try:
            from . import publish

            s3_uri = publish.publish_bundle(bundle_path.parent, cfg, run.info.run_id,
                                            cfg["serving"].get("service_name",
                                                               "home-credit-default-risk"))
            mlflow.set_tag("bundle_s3_uri", s3_uri)
            print(f"[train] published {s3_uri}")
        except Exception as exc:  # noqa: BLE001
            print(f"[train] WARNING bundle not published: {type(exc).__name__}: {exc}")

        mlflow.set_tags({
            "dataset": ds.key, "model_family": primary,
            "stage": "candidate", "labelled": "true",
            # The metrics below are measured on held-out fold scores, not on the fitted rows.
            "evaluation": "out_of_fold",
        })
        info = mlflow.sklearn.log_model(
            calibrated, name="model",
            registered_model_name=cfg["serving"].get("registered_model", "home-credit-default-risk"),
            pip_requirements=artifacts.pip_requirements(),
            # MLflow 3 defaults to skops, which refuses a pipeline containing types it does not
            # recognise: our own `_Log1P` transformer, the LightGBM booster, the calibrated wrapper.
            # cloudpickle is what `bundle.joblib` already uses, so the registry flavour matches the
            # artefact serving actually loads instead of being a second, untested serialisation.
            serialization_format="cloudpickle",
        )
        print(f"[train] mlflow run {run.info.run_id}  model uri {info.model_uri}")
        print(f"[train] final metrics {json.dumps(metrics_final, indent=2)}")
        print(f"[train] bundle {bundle_path}")
        return {"run_id": run.info.run_id, "metrics": metrics_final, "bundle": str(bundle_path),
                "threshold": thr}


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .catalog import MissingTargetError

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "credit-default.yaml"))
    ap.add_argument("--dry-run", action="store_true",
                    help="validate data + CV plumbing, skip MLflow and registration")
    args = ap.parse_args(argv)
    try:
        run(args.config, dry_run=args.dry_run)
    except MissingTargetError as exc:
        # A guard, not a crash: say what is missing and what to do, without a traceback.
        print(f"\n[train] BLOCKED — {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
