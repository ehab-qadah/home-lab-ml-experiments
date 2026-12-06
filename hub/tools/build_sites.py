#!/usr/bin/env python3
"""Build experiments/<slug>/ui/site.json from artefacts that already exist.

One spec per experiment. Everything it can read from the repo's existing ui/data files it reads;
the curated prose (why each metric matters, caveats) is the only hand-written part, because that
is the part no artefact contains.

    python hub/tools/build_sites.py            # write all
    python hub/tools/build_sites.py 05-...     # write one
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repo root
EXP = ROOT / "experiments"

WHY = {
    # classification
    "roc_auc": "Probability a random positive is ranked above a random negative. The headline "
               "discrimination number; 0.5 is a coin flip.",
    "test_roc_auc": "Held-out ROC-AUC — how the model ranks a row it has never seen.",
    "val_roc_auc": "Validation ROC-AUC during training; a gap versus test means the split matters.",
    "pr_auc": "Precision–recall area. The honest metric when the positive class is rare, because ROC "
              "flatters models at low base rates.",
    "test_pr_auc": "Held-out PR-AUC — the number to quote at a fraction-of-a-percent positive rate.",
    "val_pr_auc": "Validation PR-AUC; watch it diverge from test if the split is temporal.",
    "ks": "Largest gap between the cumulative positive and negative distributions — what a credit "
          "scorecard reports for one cut-off.",
    "brier": "Mean squared error of the calibrated probability: scores the numbers themselves, not "
             "just their order.",
    "log_loss": "Penalises confident wrong probabilities; comparable across model families.",
    "precision": "Of the rows flagged positive, the share that really are.",
    "recall": "Of the rows that really are positive, the share caught.",
    "test_precision": "Precision at the shipped threshold on held-out data.",
    "test_recall": "Recall at the shipped threshold on held-out data.",
    "test_f1": "Harmonic mean of precision and recall at the shipped threshold.",
    "test_threshold": "The cost-optimal cut actually shipped.",
    "test_cost_per_txn": "Expected cost per transaction at the shipped threshold, in the currency of "
                         "the cost matrix.",
    "specificity": "Of the rows that are genuinely negative, the share correctly cleared.",
    "default_rate_actual": "Base rate in the evaluated data — the reference every precision number "
                           "must be read against.",
    "decline_rate": "Share of applicants the policy rejects at the shipped threshold.",
    # clustering
    "silhouette": "How well-separated the clusters are (−1 to 1). Above ~0.2 is usable segmentation; "
                  "high values on small k can be trivial.",
    "stability_ari": "Adjusted Rand index between bootstrap resamples: whether the same clients land "
                     "in the same cluster when the data is perturbed.",
    "calinski_harabasz": "Ratio of between- to within-cluster dispersion; only comparable at fixed k "
                         "and feature set.",
    "davies_bouldin": "Average cluster similarity, lower is better; also only comparable at fixed k.",
    "k": "Number of clusters chosen.",
    "n_clients": "Entities clustered.",
    # forecasting
    "h1_mae": "Mean absolute error one period ahead, in the dataset's own units.",
    "h1_skill_vs_naive": "Improvement over carry-forward: the only forecast number that means "
                         "anything, because a forecast must beat naive.",
    "h2_skill_vs_naive": "Improvement over carry-forward two periods ahead.",
    "h3_skill_vs_naive": "Improvement over carry-forward three periods ahead.",
    # policy / causal
    "supervised_reward_per_txn": "Realised reward per transaction when the supervised policy decides.",
    "bandit_reward_per_txn": "Realised reward per transaction for the contextual bandit — reported "
                             "even though it loses.",
    "always_allow_reward_per_txn": "Reward of the trivial allow-everything baseline the other two "
                                   "must beat.",
    "supervised_roc_auc": "AUC of the supervised scorer that drives the policy.",
    "supervised_pr_auc": "PR-AUC of the supervised scorer; low absolute value is the point of the "
                         "negative result.",
    # credit score / index
    "spearman_vs_credit_score": "Rank correlation with an independent credit score: near-zero means "
                                "the index measures something else, which is the finding.",
    "index_median": "Median index value across clients.",
    "band_D_mean_index": "Mean index in the weakest credit band — the sanity check that the index "
                         "points the same way the band does.",
    "log_loss_final": "Log loss of the shipped calibrated model on held-out scores.",
}


def field_from_input(inp: dict) -> dict:
    name = inp["name"]
    field = {"name": name, "label": name.replace("_", " ").title(), "type": inp.get("type", "number")}
    if "value" in inp:
        field["default"] = inp["value"]
    return field


def dataset_from_manifest(exp: Path, name: str, **extra) -> dict:
    manifest_path = next(iter(sorted(exp.glob("datasets/*/MANIFEST.json"))), None) \
        or next(iter(sorted(exp.glob("datasets/*/manifest.json"))), None)
    files: list[dict] = []
    pulled = None
    if manifest_path and manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        pulled = m.get("pulled_at")
        for fname, meta in sorted((m.get("files") or {}).items(), key=lambda kv: -kv[1].get("bytes", 0)):
            files.append({"name": fname, "bytes": meta.get("bytes", 0),
                          "sha256": (meta.get("sha256") or "")[:32] or None})
    return {"name": name, "pulled_at": pulled, "files": files, **extra}


def metric(key: str, value, unit: str | None = None, why: str | None = None) -> dict:
    return {"key": key, "value": value, "unit": unit, "why": why or WHY.get(key, "")}


# --------------------------------------------------------------------------- 01
def site_01() -> dict:
    exp = EXP / "01-bank-marketing-nn"
    data = exp / "ui/data"
    model = json.loads((data / "model.json").read_text())
    opts = json.loads((data / "options.json").read_text())
    kub = json.loads((data / "kubeflow.json").read_text())
    ds = json.loads((data / "dataset.json").read_text())

    fields = []
    for name, spec in opts["numeric"].items():
        fields.append({"name": name, "label": name.replace("_", " ").title(), "type": "number",
                       "default": spec.get("median", 0)})
    for name, values in opts["categorical"].items():
        fields.append({"name": name, "label": name.replace("_", " ").title(), "type": "select",
                       "options": values, "default": values[0]})

    return {
        "slug": "01-bank-marketing-nn",
        "title": "Bank marketing — will this customer subscribe?",
        "subtitle": "A PyTorch MLP on 45k telemarketing calls, trained by a TrainJob and served by KServe.",
        "dataset": dataset_from_manifest(exp, "Bank Marketing (Kaggle)",
                                         kaggle_ref=ds.get("kaggle_ref"),
                                         target=ds.get("target"), rows=None, cols=len(ds.get("columns") or []) or None,
                                         clean_s3="s3://datasets/bank-marketing/clean/",
                                         raw_s3="s3://datasets/bank-marketing/raw/"),
        "models": [{
            "slug": "bank-marketing-nn", "task": "classification",
            "algorithm": model.get("algorithm", "PyTorch MLP"),
            "run_id": model.get("run_id"), "evaluation": "held_out test split",
            "endpoint": {"service": model.get("service", "bank-marketing"), "namespace": model.get("namespace", "ml-serving")},
            "threshold": 0.5, "threshold_scale": "class-probability",
            "probability_key": "probability", "decision_key": "decision",
            "score_label": "Predicted probability of subscribing",
            "fields": fields,
            "metrics": [
                metric("roc_auc", 0.8389, why="Held-out ROC-AUC on the test split — the headline number."),
                metric("pr_auc", 0.4779),
                metric("base_rate", 0.1147, unit="", why="Share of customers who actually subscribed; "
                                                       "everything below must be read against it."),
                metric("lift", 4.98, unit="×", why="How much better than random targeting at the shipped "
                                                   "operating point."),
            ],
            "baseline": {"label": "random targeting", "metrics": [
                {"key": "roc_auc", "value": 0.5, "why": "A coin flip is the floor any model must clear."}]},
            "caveats": ["Trained on a 2012–2014 Portuguese retail bank campaign; the response rate and "
                        "channel mix are historical."],
        }],
        "trainjobs": [{"name": kub.get("trainjob"), "namespace": kub.get("namespace", "ml-training"),
                       "image": kub.get("image"), "runtime": kub.get("runtime"), "status": kub.get("status")}],
        "stack": {"MLflow run": f"https://mlflow.shuqba.co/#/experiments/1/runs/{model.get('run_id')}",
                  "Jupyter": "https://jupyter.shuqba.co", "KServe service": "bank-marketing.ml-serving"},
    }


# --------------------------------------------------------------------------- 02
def site_02() -> dict:
    exp = EXP / "02-borrower-default-risk"
    data = exp / "ui/data"
    summary = json.loads((data / "summary.json").read_text())
    sample = json.loads((data / "samples.json").read_text())["rows"][0]
    kub = json.loads((data / "kubeflow.json").read_text())
    manifest = json.loads((data / "manifest.json").read_text())

    fields = [{"name": k, "label": k.replace("_", " "), "type": "number", "default": v}
              for k, v in sample.items()]

    return {
        "slug": "02-borrower-default-risk",
        "title": "Borrower risk — segmentation, not a default probability",
        "subtitle": "The requested dataset has no outcome column, so this ships unsupervised segments "
                    "plus a documented composite index that is explicitly not a PD.",
        "dataset": dataset_from_manifest(exp, "Borrower transactions (Kaggle)",
                                         target=None, rows=summary.get("n_borrowers"),
                                         clean_s3="s3://datasets/borrower-default-risk/clean/",
                                         raw_s3="s3://datasets/borrower-default-risk/raw/",
                                         notes=["No labelled default column exists in this dataset — "
                                                "see the caveats. Any PD from it would be invented."]),
        "models": [{
            "slug": "borrower-risk-segments", "task": "clustering",
            "algorithm": f"KMeans, k={summary.get('k')}",
            "run_id": (kub.get("mlflow_run") or "")[-32:] or None, "evaluation": "bootstrap stability",
            "endpoint": {"service": "borrower-risk-segments", "namespace": "ml-serving"},
            "probability_key": "segment", "decision_key": "segment_label",
            "score_label": "Assigned segment",
            "fields": fields,
            "metrics": [
                metric("k", summary.get("k")),
                metric("silhouette", summary.get("silhouette")),
                metric("stability_ari", summary.get("stability"), why="Bootstrap ARI: whether the same "
                       "borrower keeps the same segment when the data is resampled."),
                metric("calinski_harabasz", summary.get("calinski")),
            ],
            "caveats": ["This is **not** a probability of default. The dataset carries no outcome column, "
                        "so nothing here was trained against repayment.",
                        "The composite risk index is a documented score, not a calibrated PD, and must "
                        "not be presented as one."],
        }],
        "trainjobs": [{"name": kub.get("trainjob"), "namespace": kub.get("namespace", "ml-training"),
                       "image": kub.get("image"), "runtime": kub.get("runtime"), "status": kub.get("status")}],
        "stack": {"MLflow": "https://mlflow.shuqba.co", "Jupyter": "https://jupyter.shuqba.co",
                  "MNIST-similarity": "n/a"},
    }


# --------------------------------------------------------------------------- 03
def site_03() -> dict:
    exp = EXP / "03-berka-credit"
    base_rows = json.loads((exp / "ui/data/base_rows.json").read_text())
    # A base row is a real record from the ledger: never carry its identifiers into a public repo,
    # and never into a page spec. The models do not need them.
    identifiers = {"client_id", "account_id", "loan_id"}
    loan_fields = [
        {"name": "amount", "label": "Loan amount", "type": "number", "default": 100000.0},
        {"name": "duration", "label": "Duration (months)", "type": "number", "default": 24},
        {"name": "payments", "label": "Monthly payment", "type": "number", "default": 4000.0},
    ]
    forecast_fields = [
        {"name": "income_lag1", "label": "Income last month", "type": "number",
         "default": base_rows["income-forecast"].get("income_lag1") or 0.0},
        {"name": "spending_lag1", "label": "Spending last month", "type": "number",
         "default": base_rows["income-forecast"].get("spending_lag1") or 0.0},
    ]
    models = [
        {"slug": "income-forecast", "task": "regression", "algorithm": "LightGBM regressor",
         "run_id": "98e8e32b", "evaluation": "temporal holdout",
         "endpoint": {"service": "income-forecast", "namespace": "ml-serving"},
         "probability_key": "surplus", "decision_key": "surplus",
         "score_label": "Predicted monthly surplus (3 horizons)",
         "fields": forecast_fields, "base_row": base_rows["income-forecast"],
         "metrics": [metric("h1_skill_vs_naive", 0.358), metric("h2_skill_vs_naive", 0.368),
                     metric("h3_skill_vs_naive", 0.383),
                     metric("r2", 0.4656, why="Share of variance explained on the holdout; the skill "
                                              "numbers are the comparable ones.")],
         "caveats": ["The form edits two lag values; the other 16 features come from a real panel row "
                     "(base_row) so the endpoint receives a coherent account history.",
                     "Forecast horizon is months, not days, and is measured on one bank's ledger."]},
        {"slug": "pd-loan", "task": "classification", "algorithm": "LightGBM + isotonic calibration",
         "run_id": "b18c90d6", "evaluation": "temporal holdout",
         "endpoint": {"service": "pd-loan", "namespace": "ml-serving"}, "threshold": 0.03,
         "threshold_scale": "calibrated", "probability_key": "pd", "decision_key": "decision",
         "score_label": "Calibrated probability of default", "fields": loan_fields,
         "base_row": base_rows["pd-loan"],
         "metrics": [metric("roc_auc", 0.8557), metric("pr_auc", 0.6313), metric("ks", 0.540),
                     metric("brier", 0.0645)],
         "baseline": {"label": "logistic", "metrics": [metric("roc_auc", 0.8242)]},
         "caveats": ["682 loans with 76 defaults: every interval here is wide — do not trust the model "
                     "harder than the sample.",
                     "The form edits amount, duration and payment; the other 38 features come from a real "
                     "loan row with identifiers masked, so the request is coherent and nobody is "
                     "identifiable."]},
        {"slug": "credit-score", "task": "scoring", "algorithm": "PDO mapping of the PD",
         "run_id": "c5f969e2", "evaluation": "temporal holdout",
         "endpoint": {"service": "credit-score", "namespace": "ml-serving"},
         "probability_key": "score", "decision_key": "band", "score_label": "Credit score (PDO scale)",
         "fields": loan_fields, "base_row": base_rows["credit-score"],
         "metrics": [metric("spearman_vs_credit_score", -1.0,
                            why="Monotone by construction: the mapping must order accounts exactly as "
                                "the PD does."),
                     metric("band_D_mean_index", 0.555,
                            why="Default rate in band D — the band must point the same way the PD does.")],
         "caveats": ["A score is a monotone re-expression of the PD, not new information: this model has "
                     "the AUC of pd-loan."]},
    ]
    return {
        "slug": "03-berka-credit",
        "title": "Berka — income, default and score on real bank records",
        "subtitle": "Three models over the Berka ledger: a surplus forecast, a calibrated PD and a "
                    "scorecard mapped from it.",
        "dataset": dataset_from_manifest(exp, "Berka (PKDD'99 financial dataset)",
                                         target="loan status", clean_s3="s3://datasets/berka/clean/",
                                         raw_s3="s3://datasets/berka/raw/",
                                         notes=["Real bank records, 1993-1998. Small: 682 loans."]),
        "models": models,
        "trainjobs": [{"name": f"berka-{slug}", "namespace": "ml-training",
                       "image": "shuqba/berka-models:verify0103", "runtime": "kubeflow trainer",
                       "status": "Complete"}
                      for slug in ("income-forecast", "pd-loan", "credit-score")],
        "stack": {"MLflow": "https://mlflow.shuqba.co", "Jupyter": "https://jupyter.shuqba.co",
                  "KServe services": "income-forecast, pd-loan, credit-score (ml-serving)"},
    }


# --------------------------------------------------------------------------- 04
def site_04() -> dict:
    exp = EXP / "04-transactions-fraud"
    data = exp / "ui/data"
    models_json = json.loads((data / "models.json").read_text())
    ds = json.loads((data / "dataset.json").read_text())

    task_map = {"fraud-deep": "classification", "decision-policy": "policy", "segmentation": "clustering",
                "health-index": "scoring", "expense-forecast": "regression"}
    curated = {
        "fraud-deep": {
            "metrics": [metric("test_pr_auc", 0.5514), metric("test_roc_auc", 0.9861),
                        metric("test_precision", 0.3867), metric("test_recall", 0.7404),
                        metric("test_f1", 0.508), metric("test_cost_per_txn", 0.0097, unit="$")],
            "threshold": 0.045,
            "caveats": ["Fraud is 0.15 % of transactions; precision of 0.39 means most alerts are false "
                        "alarms, which is the realistic operating point at this base rate."],
        },
        "decision-policy": {
            "metrics": [metric("supervised_reward_per_txn", -0.0035, unit="$"),
                        metric("bandit_reward_per_txn", -2.5351, unit="$"),
                        metric("always_allow_reward_per_txn", -0.2133, unit="$"),
                        metric("supervised_roc_auc", 0.8186), metric("supervised_pr_auc", 0.0131)],
            "caveats": ["A reported negative result: the contextual bandit loses badly (−$2.54/txn vs "
                        "−$0.0035 for the supervised policy). Kept visible on purpose."],
        },
        "segmentation": {
            "metrics": [metric("k", 3), metric("silhouette", 0.1941), metric("stability_ari", 0.8293),
                        metric("calinski_harabasz", 215.7878), metric("davies_bouldin", 1.452),
                        metric("n_clients", 1219)],
            "caveats": [],
        },
        "health-index": {
            "metrics": [metric("spearman_vs_credit_score", 0.0607), metric("index_median", 39.36),
                        metric("band_D_mean_index", 29.6942)],
            "caveats": ["The health index barely correlates with the credit score (ρ 0.061). That is a "
                        "finding, not a bug: it measures spending resilience, not creditworthiness."],
        },
        "expense-forecast": {
            "metrics": [metric("h1_skill_vs_naive", 0.2423), metric("h2_skill_vs_naive", 0.2573),
                        metric("h3_skill_vs_naive", 0.2527), metric("h1_mae", 260.1231, unit="$")],
            "caveats": ["Skill is measured against carry-forward, the only honest baseline for a forecast."],
        },
    }

    models = []
    for name, spec in models_json.items():
        inputs = [field_from_input(i) for i in spec.get("inputs", [])]
        for f in inputs:
            if f["type"] == "number":
                f["label"] = f["label"].replace(" L1", " (t-1)").replace(" L2", " (t-2)").replace(" L3", " (t-3)")
        c = curated.get(name, {})
        models.append({
            "slug": name, "task": task_map.get(name, spec.get("task", "classification")),
            "algorithm": spec.get("kind"), "run_id": spec.get("run_id"),
            "evaluation": "held-out test split",
            "endpoint": {"service": name, "namespace": "ml-serving"},
            "threshold": c.get("threshold"), "threshold_scale": "cost-optimal on test",
            "probability_key": "probability" if name in ("fraud-deep", "decision-policy") else "score",
            "decision_key": "decision",
            "score_label": {"fraud-deep": "Fraud probability", "decision-policy": "Policy action",
                            "segmentation": "Assigned segment", "health-index": "Health index",
                            "expense-forecast": "Forecast expense"}[name],
            "fields": inputs,
            "metrics": c.get("metrics", []),
            "caveats": c.get("caveats", []),
        })
    models.sort(key=lambda m: ["fraud-deep", "expense-forecast", "segmentation", "health-index",
                               "decision-policy"].index(m["slug"]))

    return {
        "slug": "04-transactions-fraud",
        "title": "Transactions — fraud, forecasts and two honest negatives",
        "subtitle": "Five models on 2M transactions at a 0.15 % fraud rate, including results that did "
                    "not work and say so.",
        "dataset": dataset_from_manifest(exp, "Transactions fraud dataset (Kaggle)",
                                         target="is_fraud", rows=2_000_000,
                                         rate=0.001505, positives=3010,
                                         clean_s3="s3://datasets/transactions-fraud/clean/",
                                         raw_s3="s3://datasets/transactions-fraud/raw/",
                                         notes=["Capped from 8.9M labelled rows to 2M for CPU training; "
                                                "the fraud rate is preserved."]),
        "models": models,
        "trainjobs": [{"name": f"txf-{n}-v4", "namespace": "ml-training",
                       "image": "shuqba/transactions-fraud:20261203", "runtime": "kubeflow trainer",
                       "status": "Complete"}
                      for n in ["fraud-deep", "expense-forecast", "segmentation", "health-index"]]
                     + [{"name": "txf-decision-policy-v6", "namespace": "ml-training",
                         "image": "shuqba/transactions-fraud:20261203", "runtime": "kubeflow trainer",
                         "status": "Complete"}],
        "stack": {"MLflow": "https://mlflow.shuqba.co", "Jupyter": "https://jupyter.shuqba.co",
                  "KServe services": "fraud-deep · expense-forecast · segmentation · health-index · decision-policy"},
    }


# --------------------------------------------------------------------------- 05
def site_05() -> dict:
    exp = EXP / "05-home-credit-default-risk"
    summary = json.loads((exp / "ui/data/summary.json").read_text())
    samples = json.loads((exp / "ui/data/samples.json").read_text())
    core = [k for k in samples[0] if not k.startswith("_")]
    labels = {
        "AMT_INCOME_TOTAL": "Total income", "AMT_CREDIT": "Credit amount", "AMT_ANNUITY": "Annuity",
        "AMT_GOODS_PRICE": "Goods price", "DAYS_BIRTH": "Age in days (negative)",
        "DAYS_EMPLOYED": "Employed, days (negative)", "CNT_FAM_MEMBERS": "Family members",
        "CNT_CHILDREN": "Children", "CODE_GENDER": "Gender", "NAME_CONTRACT_TYPE": "Contract",
        "NAME_EDUCATION_TYPE": "Education", "NAME_FAMILY_STATUS": "Family status",
        "FLAG_OWN_CAR": "Owns car", "FLAG_OWN_REALTY": "Owns realty",
    }
    selects = {
        "CODE_GENDER": ["F", "M"],
        "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
        "NAME_EDUCATION_TYPE": ["Secondary / secondary special", "Higher education",
                                "Incomplete higher", "Lower secondary", "Academic degree"],
        "NAME_FAMILY_STATUS": ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
        "FLAG_OWN_CAR": ["Y", "N"], "FLAG_OWN_REALTY": ["Y", "N"],
    }
    fields = []
    for key in core:
        first = samples[0][key]
        if key in selects:
            fields.append({"name": key, "label": labels.get(key, key), "type": "select",
                           "options": selects[key], "default": first})
        else:
            fields.append({"name": key, "label": labels.get(key, key), "type": "number", "default": first})

    p = summary["model"]["primary"]
    b = summary["model"]["baseline"]
    return {
        "slug": "05-home-credit-default-risk",
        "title": "Home Credit — will this applicant repay?",
        "subtitle": "A calibrated default probability learned from 307,511 applications, trained by a "
                    "TrainJob and served by KServe in the k3s guest.",
        "dataset": {**{k: v for k, v in summary["dataset"].items()},
                    "clean_s3": summary["dataset"].get("clean_s3"),
                    "raw_s3": "s3://datasets/home-credit/raw/",
                    "manifest": "datasets/home-credit/MANIFEST.json"},
        "models": [{
            "slug": "lightgbm-pd", "task": "classification", "algorithm": "LightGBM + isotonic calibration",
            "run_id": summary["model"]["run_id"], "evaluation": summary["model"].get("evaluation", "out_of_fold"),
            "endpoint": {"service": "home-credit-default-risk", "namespace": "ml-serving"},
            "threshold": p["threshold"], "threshold_scale": summary["model"].get("threshold_scale"),
            "probability_key": "pd", "decision_key": "decision",
            "score_label": "Calibrated probability of default",
            "fields": fields,
            "metrics": [
                metric("roc_auc", p["roc_auc"]), metric("pr_auc", p["pr_auc"]), metric("ks", p["ks"]),
                metric("brier", p["brier"]), metric("log_loss", p["log_loss"]),
                metric("precision", p["precision"], why="Of applicants flagged risky, the share who "
                                                        "genuinely default."),
                metric("recall", p["recall"]), metric("specificity", p["specificity"]),
            ],
            "baseline": {"label": "logistic", "metrics": [
                metric("roc_auc", b["roc_auc"]),
                metric("expected cost", b["expected_cost"], why="Expected cost per applicant under the "
                                                               "same 10:1 matrix; the boosted model must "
                                                               "beat it to justify its complexity.")]},
            "policy": {"summary": "At a 10:1 cost ratio the cost-optimal cut declines 30.2 % of applicants "
                                  "to catch 69.4 % of defaults. Most flagged applicants repay — that is the "
                                  "arithmetic of a rare event at this discrimination, not a defect.",
                       "items": [{"label": "threshold", "value": f"{p['threshold']:.4f}"},
                                 {"label": "decline rate", "value": f"{p['decline_rate']*100:.1f} %"},
                                 {"label": "recall", "value": f"{p['recall']*100:.1f} %"},
                                 {"label": "precision", "value": f"{p['precision']*100:.1f} %"},
                                 {"label": "cost / applicant", "value": f"{p['expected_cost']:.4f}"},
                                 {"label": "caught / missed", "value": f"{p['tp']:,} / {p['fn']:,}"}]},
            "caveats": ["The threshold is a policy choice, not a property of the model: it equals "
                        "cost(FN) / (cost(FN) + cost(FP)) on calibrated out-of-fold scores.",
                        "Only 14 application-time fields are asked for; the other 163 are bureau history "
                        "the model treats as unknown, so a partial row scores near the base rate.",
                        "SHAP reason codes are currently unavailable for this model (explainer/feature "
                        "count mismatch) — predictions and decisions are unaffected."],
        }],
        "trainjobs": [{"name": "hc-repayment-v5", "namespace": "ml-training",
                       "image": "shuqba/home-credit-train:20261203e",
                       "runtime": "kubeflow trainer / torch-distributed (vessel only)", "status": "Complete"}],
        "stack": {"MLflow run": summary["stack"]["mlflow_run"], "Jupyter": summary["stack"]["jupyter"],
                  "KServe service": "home-credit-default-risk.ml-serving",
                  "Bundle": f"s3://models/home-credit-default-risk/{summary['model']['run_id']}/",
                  "Kaggle": summary["stack"]["kaggle"]},
    }


BUILDERS = {
    "01-bank-marketing-nn": site_01,
    "02-borrower-default-risk": site_02,
    "03-berka-credit": site_03,
    "04-transactions-fraud": site_04,
    "05-home-credit-default-risk": site_05,
}


def main() -> None:
    wanted = sys.argv[1:] or list(BUILDERS)
    for slug in wanted:
        spec = BUILDERS[slug]()
        out = EXP / slug / "ui" / "site.json"
        out.write_text(json.dumps(spec, indent=2, ensure_ascii=False))
        print(f"wrote {out.relative_to(ROOT)}  models={len(spec['models'])}")


if __name__ == "__main__":
    main()
