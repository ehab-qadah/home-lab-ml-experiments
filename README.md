# 02-borrower-default-risk

Predict, for a new borrower, the probability that they default — plus a decision at a
cost-derived threshold and per-applicant reason codes — trained on `shuqba`, tracked in MLflow,
served by KServe.

End to end: `pull → clean → train → register → publish → deploy → verify`.

## Status

| Stage | State |
|---|---|
| Dataset profiled | **done** — the requested Kaggle file has no outcome column and no inter-feature signal (`docs/01-dataset-profile.md`) |
| Approach researched + selected | **done** — `docs/02-approach-research.md` |
| Pipeline implemented | **done** — cleaning, features, CV, calibration, metrics, SHAP, bundle, predictor, deploy, verify |
| Training on real labels | **blocked — needs a target decision from the user** |
| Deployment on the ML stack | **blocked on the above** (path is proven by experiment 01) |

The blocker is not a technical gap: the dataset named in the request has **no `default` column**,
and every pairwise correlation among its five numeric columns is ≤ 0.02 — consistent with
independent random draws. A label synthesised from those columns would only teach a model the
rule used to synthesise it. See `docs/01-dataset-profile.md`.

## Decision: LightGBM, against a logistic-regression baseline

Full justification and citations in `docs/02-approach-research.md`. Short version:

- Boosting owns tabular credit risk; Banco de España WP 2105 measured XGBoost > Lasso with
  12.4–17% lower capital, and found deep nets do **not** predict better. Nguyen 2025 and
  Yu 2024 both land on LightGBM.
- LightGBM specifically: fastest on CPU (the only real accelerator here — the RTX 3070 sits on
  a Gen1 ×1 link), native missing/categorical handling, TreeSHAP for reason codes.
- Logistic regression stays in the run as the baseline. A boosting model that cannot beat a
  scorecard does not get deployed.

## What is enforced, and why

| Rule | Why |
|---|---|
| Target comes from the catalog, never an argument | a dataset with `target=None` raises `MissingTargetError` instead of silently inventing a label |
| Post-outcome columns declared `leaky` in `src/catalog.py` | the cheapest way to get a beautiful, undeployable model |
| Grouped CV by `Customer_ID` | 4,198 repeated IDs in the raw file; a random split puts the same borrower on both sides and inflates every metric |
| Class weighting, not SMOTE | resampling inflates the score and breaks PD calibration; held as an ablation only |
| Isotonic calibration on the full pipeline | a PD feeds pricing and provisioning, so probabilities must mean something |
| Threshold from a cost matrix, never 0.5 | a missed default and a rejected good borrower cost different amounts |
| Fitted preprocessor ships inside the bundle | serving must apply the exact training transform, or it drifts silently |
| Predictor rejects rows with missing features (400) | imputing a caller's bug produces a confident, wrong PD |

## Layout

```
configs/credit-default.yaml   dataset, split, model, serving costs, threshold economics
datasets/<key>/               raw bytes (git-ignored) + MANIFEST.json with sha256 per file
docs/                         01 dataset profile (measured), 02 approach research
src/catalog.py                dataset registry: target, id, leaky columns
src/pull.py                   kaggle download + sha256 manifest
src/clean.py                  named, counted cleaning rules
src/report.py                 profile/clean CLI (no training)
src/features.py               fitted ColumnTransformer (impute → log1p → scale / one-hot)
src/evaluate.py               AUC/PR-AUC/KS/Brier, cost-optimal threshold, calibration, lift
src/train.py                  CV, calibration, SHAP, MLflow, bundle, registry
src/artifacts.py              plots, SHAP summary, model bundle
src/publish.py                bundle → s3://models/borrower-default-risk/<run_id>
src/predictor.py              KServe V2 predictor (PD + decision + reason codes)
src/deploy.py                 render/apply InferenceService, wait for Ready
src/infer_client.py           call the endpoint with real rows
src/verify.py                 endpoint vs local bundle agreement check
k8s/inferenceservice.yaml     Standard-mode InferenceService template
scripts/00..07                build, pull, profile, train, import image, deploy, smoke, verify
tests/test_pipeline.py        cleaning rules, no-target guard, cost threshold, metrics, preprocessor
```

## Run order

```bash
./scripts/00_build.sh                       # image: pull + train + serve
./scripts/01_pull.sh customer-transactions  # download + sha256 manifest
./scripts/02_profile.sh                     # clean report + max feature correlation
./scripts/03_train.sh --dry-run             # validate CV plumbing, no MLflow run
./scripts/03_train.sh                       # train, log to MLflow, publish bundle
./scripts/04_import_image.sh                # docker save | ssh | k3s ctr images import
./scripts/05_deploy.sh <mlflow_run_id>      # InferenceService -> Ready
./scripts/06_smoke.sh                       # real rows through Envoy Gateway
./scripts/07_verify.sh <mlflow_run_id>      # endpoint must match the bundle
```

`03_train.sh` currently stops at `MissingTargetError` — that is the guard working, not a bug.

## Serving

`POST /v2/models/borrower-default-risk/infer` returns, per row:

```json
{"pd": 0.183, "decision": "accept", "threshold": 0.212,
 "reasons": [{"feature": "num__Annual_Income", "shap": -0.41}]}
```

`/predict` takes `{"instances": [...]}` for curl. `EXPLAIN=0` disables reason codes.

## Not in this repo

The platform (MLflow, SeaweedFS, KServe, k3s guest) lives in `Herms_work_repo/ml-platform`;
the notebook container exports `MLFLOW_TRACKING_URI=http://mlflow:5000`. MLflow is behind
Pocket ID and is deliberately notebook-only — scripts here run inside `ehabnet`.
