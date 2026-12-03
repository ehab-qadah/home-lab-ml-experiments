"""Artifacts: plots, SHAP summary, the serialisable model bundle, and the dataset digest.

The bundle is the contract between training and serving: it carries the fitted calibrator
(which already contains the preprocessor), the decision threshold, the exact input schema and
the metrics the model was registered with. Serving never re-derives any of those.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np

BUNDLE_FILE = "model_bundle.joblib"


def dataset_digest(ds) -> dict:
    path = ds.local_dir / "MANIFEST.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"dataset": ds.key, "ref": ds.ref, "files": {}, "note": "no manifest"}


def plots(results: dict, y) -> list[Path]:
    """ROC, calibration and lift plots for every model in `results`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    out_dir = Path(os.environ.get("ARTIFACT_DIR", "/tmp/figures"))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(np.asarray(y).astype(int), res["oof"])
        ax.plot(fpr, tpr, label=f"{name} (AUC {res['metrics']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC — out-of-fold")
    ax.legend(loc="lower right")
    path = out_dir / "roc.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, res in results.items():
        cal = res["calibration"]
        ax.plot(cal["mean_predicted"], cal["fraction_positive"], "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect")
    ax.set_xlabel("Mean predicted probability (PD)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration — out-of-fold")
    ax.legend()
    path = out_dir / "calibration.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / max(len(results), 1)
    n_dec = len(next(iter(results.values()))["lift"]["deciles"]) if results else 0
    for i, (name, res) in enumerate(results.items()):
        dec = res["lift"]["deciles"]
        xs = np.arange(len(dec)) + i * width
        ax.bar(xs, [d["lift"] for d in dec], width=width, label=name)
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(n_dec) + width)
    ax.set_xticklabels([f"D{i}" for i in range(1, n_dec + 1)])
    ax.set_ylabel("Lift vs base rate")
    ax.set_title("Decile lift by predicted risk (D1 = highest risk)")
    ax.legend()
    path = out_dir / "lift.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    return paths


def shap_values(calibrated, X, primary: str) -> dict | None:
    """Mean |SHAP| per input feature for the tree model, as plain JSON.

    Failure is not fatal — the model is still deployable without an explanation artefact, and
    a training run should not die because the explainer could not build. It is recorded as
    skipped instead of silently absent.
    """
    if primary != "lightgbm":
        return {"skipped": f"no tree explainer configured for {primary}"}
    try:
        import shap

        # CalibratedClassifierCV -> [pipeline] .named_steps['clf']
        inner = calibrated.calibrated_classifiers_[0].estimator
        pre = inner.named_steps["pre"]
        clf = inner.named_steps["clf"]
        Xt = pre.transform(X)
        names = list(pre.get_feature_names_out())
        explainer = shap.TreeExplainer(clf, feature_perturbation="interventional",
                                       data=shap.sample(Xt, min(200, len(Xt))))
        values = explainer.shap_values(Xt)
        if isinstance(values, list):
            values = values[1]
        mean_abs = np.abs(values).mean(axis=0)
        order = np.argsort(-mean_abs)[:25]
        return {
            "method": "TreeSHAP (interventional)",
            "n_samples": int(min(200, len(Xt))),
            "top_features": [
                {"feature": names[i], "mean_abs_shap": float(mean_abs[i])} for i in order
            ],
        }
    except Exception as exc:  # noqa: BLE001 — recorded, not hidden
        return {"skipped": f"{type(exc).__name__}: {exc}"}


def model_bundle(calibrated, X, *, threshold: float, primary: str, dataset: str, target: str,
                 metrics: dict, cost_fn: float, cost_fp: float) -> dict:
    return {
        "model": calibrated,
        "threshold": float(threshold),
        "primary": primary,
        "dataset": dataset,
        "target": target,
        "input_features": list(X.columns),
        "input_dtypes": {c: str(t) for c, t in X.dtypes.items()},
        "metrics": {k: v for k, v in metrics.items()},
        "costs": {"false_negative": cost_fn, "false_positive": cost_fp},
        "format_version": 1,
    }


def save_bundle(bundle: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / BUNDLE_FILE
    joblib.dump(bundle, path)
    features = bundle.get("input_features") or bundle.get("features", [])
    (directory / "schema.json").write_text(json.dumps({
        "task": bundle.get("task", "binary"),
        "input_features": features,
        "input_dtypes": bundle.get("input_dtypes", {}),
        "threshold": bundle.get("threshold"),
        "target": bundle.get("target"),
        "metrics": bundle.get("metrics", {}),
        "selection": bundle.get("selection", {}),
    }, indent=2, default=str))
    return path


def pip_requirements() -> list[str]:
    return [
        "lightgbm==4.6.0",
        "scikit-learn==1.9.1",
        "pandas==3.1.1",
        "numpy==2.5.4",
        "shap==0.48.0",
        "joblib==1.6.0",
        "cloudpickle",
    ]
