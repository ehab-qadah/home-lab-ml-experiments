# 05 — Home Credit Default Risk

Predict how capable each applicant is of repaying a loan. One classification model, trained by a
Kubeflow `TrainJob` inside the k3s guest, served by KServe, documented by a tailnet-only UI.
Generated from the `ml-work` scaffold, then built out for this dataset.

## Headline result (verified, run `04113101589f40d4a5e7ef95802b1f1c`)

| Metric | LightGBM | Logistic baseline |
|---|---|---|
| ROC-AUC | **0.7849** | 0.7669 |
| PR-AUC | 0.2712 | — |
| KS | 0.4280 | — |
| Brier (calibrated) | 0.0661 | — |
| Expected cost / applicant | **0.4923** | 0.5160 |

- Evaluated on **out-of-fold** scores, never on the fitted rows (MLflow tag `evaluation=out_of_fold`).
- Operating threshold **0.0888**, on the calibrated scale (`threshold_scale=calibrated_oof`); it equals
  `cost_FN / (cost_FN + cost_FP)` for the 10:1 matrix.
- At that cut: recall **69.4 %**, precision **18.6 %**, decline rate **30.2 %**. The decline rate is the
  honest consequence of a rare event at this discrimination, and the UI states it rather than hiding it.

## Layout

```
models/home-credit-default-risk/   this model: configs, src, tests, Dockerfile        (R1)
datasets/home-credit/              raw bytes + MANIFEST.json + clean/ (git-ignored)   (R2)
ui/site.json                       this experiment's page spec, rendered by hub/       (R3-R6)
k8s/                               InferenceService, TrainJob
packaging/export_ui_data.py        builds ui/data/summary.json from the real artefacts
scripts/00..10                     build, pull, profile, train, import, deploy, smoke, ui
docs/                              01 dataset profile, 02 approach research
```

## Run order

```bash
./scripts/00_build.sh
./scripts/01_pull.sh home-credit            # once; bytes -> s3://datasets/home-credit/raw/
./scripts/02_profile.sh
./scripts/03_train.sh                       # applies TrainJob hc-repayment-v5 in ml-training
./scripts/04_import_image.sh
./scripts/05_deploy.sh <mlflow_run_id>      # KServe InferenceService
./scripts/06_smoke.sh
./scripts/10_ui.sh                          # rebuild + validate ui/site.json (no container)
```

## Deployed

| What | Where |
|---|---|
| Endpoint | `home-credit-default-risk.ml-serving` (KServe Standard) via Envoy |
| UI | https://ml.shuqba.co/05-home-credit-default-risk/ — rendered by `hub/` from `ui/site.json` |
| Run | https://mlflow.shuqba.co — experiment `home-credit` |
| Bundle | `s3://models/home-credit-default-risk/04113101589f40d4a5e7ef95802b1f1c/` |
| Clean frames | `s3://datasets/home-credit/clean/{train,test}.parquet` |

## Three traps this experiment hit (worth knowing before rebuilding)

1. **MLflow 3 defaults to skops**, which refuses a pipeline containing a custom transformer, the
   LightGBM booster and a calibrated wrapper. `mlflow.sklearn.log_model(..., serialization_format="cloudpickle")`
   fixes it and matches what `bundle.joblib` already is.
2. **Do not score the rows you fitted on.** The first green run reported metrics computed on its own
   training frame. The fold loop already produced out-of-fold scores; `finalize()` now uses them, and an
   isotonic fit of `oof -> y` puts the threshold on the calibrated scale the endpoint returns.
3. **The training image inherits a serving base that already carries another experiment's `/app/src`.**
   Without `workingDir: /app/models/home-credit-default-risk` on the InferenceService container,
   `python -m src.predictor` runs the *old* predictor against this bundle: the feature contract comes
   from the wrong codebase and every real caller is rejected.

## Known gap

SHAP reason codes are wired but currently unavailable for this model: the explainer is built for the
161 model features while the frame it receives has been reduced by the pre-processor, so
`_shap_reasons()` logs `input_features should have length equal to number of features (161), got 7` and
the response carries no `reasons` key. The UI renders correctly without it; predictions and decisions
are unaffected.

## Not in this repo

MLflow, SeaweedFS, Jupyter, KServe and the k3s guest live in `Herms_work_repo/ml-platform`.
