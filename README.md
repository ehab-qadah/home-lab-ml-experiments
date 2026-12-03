# 02-borrower-default-risk

Score a new borrower from transaction and application data on `shuqba`: **trained, tracked in
MLflow, published as a bundle, and served by KServe** as a live inference endpoint.

Two paths live in this repo, because the requested dataset forces the choice:

| Path | State |
|---|---|
| **Unsupervised risk segmentation** (what is deployed) | **done end to end** — trained, logged to MLflow, deployed to KServe, verified |
| Supervised default (PD) model | implemented and tested, **blocked**: the dataset has no outcome column |

## What is live

| Piece | Value |
|---|---|
| Endpoint | `POST http://192.168.10.121/v2/models/borrower-risk-segments/infer` (Envoy; host header `borrower-risk-segments-ml-serving.kserve.shuqba.co`) |
| InferenceService | `borrower-risk-segments`, ns `ml-serving`, Standard mode, Ready |
| MLflow run | `3763ea47064b4dc1ba3a956ae0a4f003` (experiment `borrower-risk-segmentation`) |
| Bundle | `s3://models/borrower-risk-segments/<run_id>/` on SeaweedFS |
| Model | KMeans, k=2, silhouette 0.2505, bootstrap ARI 0.979 over 6,002 borrowers |
| Verified | 200/200 rows scored; max abs delta vs local bundle **0.0**; segment agreement 200/200 |

Response per row:

```json
{"segment": 1, "risk_index": 34.40, "risk_band": "medium",
 "distance_to_centroid": 2.71, "atypical": false,
 "drivers": [{"feature": "Purchase_Frequency", "z_vs_segment_centre": 1.788}],
 "caveat": "risk_index ranks strain within this dataset; it is not a probability of default"}
```

That `caveat` is not decoration. With no labels there is no PD, and the API says so on every row.

## Why not a default classifier

The Kaggle file has **no `default` column**, and every pairwise correlation among its five numeric
columns is ≤ 0.02 — consistent with independent random draws per column. Measurement:
`docs/01-dataset-profile.md`. A label synthesised from those columns would teach a model the rule
used to synthesise it; the resulting AUC would measure my own code.

The supervised pipeline is still built and tested (`src/train.py`): the moment a labelled outcome
exists it runs unchanged. Research and justification in `docs/02-approach-research.md` — LightGBM
primary, logistic baseline, grouped CV, isotonic calibration, cost-based threshold, SHAP.

## Why this segmentation, and what it does not claim

`docs/03-unsupervised-approach.md`. Short version:

- KMeans vs Gaussian mixture vs Ward, k=2…8, scored on silhouette / Calinski-Harabasz /
  Davies-Bouldin, then bootstrapped ARI. The selection rule is explicit in `segment.choose()`.
- **Segments are discovered; the risk order is not.** The ordering is a weighted composite of four
  named strain indicators (spend/income 0.40, income 0.25, txn/monthly-income 0.20, spending score
  0.15), weights in `configs/segmentation.yaml`, echoed into every MLflow run.
- Silhouette 0.25 is weak-to-moderate and is reported as such: this population splits on
  essentially one axis. Bands (low/medium/high) come from tertiles of the index, not the clusters.

## Guards enforced in code

| Rule | Why |
|---|---|
| `target: null` in the catalog raises `MissingTargetError` | a dataset with no outcome cannot be trained, and must not have one invented |
| post-outcome columns declared `leaky` | the cheapest route to a beautiful, undeployable model |
| grouped CV by `Customer_ID` | 4,198 repeated IDs; a random split leaks identity across folds |
| class weights, not SMOTE | resampling inflates the score and breaks PD calibration |
| isotonic calibration on the whole pipeline | a PD feeds pricing, so probabilities must mean something |
| threshold from a cost matrix, never 0.5 | a missed default ≠ a rejected good borrower |
| one `score_rows()` for predictor *and* verifier | the verifier cannot "fix" drift by re-implementing the transform |
| atypical borrowers flagged | distance beyond the p99 centroid distance returns `atypical: true` |
| missing features → 400 naming them | imputing a caller's bug produces a confident, wrong score |

## Layout

```
configs/segmentation.yaml     clustering sweep, risk weights, serving target
configs/credit-default.yaml   supervised path (blocked, documented)
docs/01..03                   dataset audit, supervised research, segmentation design
datasets/<key>/               raw bytes (git-ignored) + MANIFEST.json with sha256 per file
src/catalog.py                dataset registry: target, id, leaky columns
src/pull.py                   kaggle download + sha256 manifest
src/clean.py                  named, counted cleaning rules
src/report.py                 profile/clean CLI (no training)
src/segment.py                features, clustering sweep, stability, risk index, score_rows()
src/features.py               fitted ColumnTransformer (impute -> log1p -> scale / one-hot)
src/evaluate.py               AUC/PR-AUC/KS/Brier, cost-optimal threshold, calibration, lift
src/train.py                  supervised: CV, calibration, SHAP, MLflow, registry
src/train_segments.py         unsupervised: sweep, stability, MLflow, bundle, publish
src/artifacts.py              plots, SHAP summary, bundle save/load
src/publish.py                bundle -> s3://models/<service>/<run_id>
src/predictor.py              KServe V2 predictor, dispatches on bundle["task"]
src/deploy.py                 render/apply InferenceService, wait for Ready
src/infer_client.py           call the endpoint with real rows
src/verify.py                 endpoint vs local bundle agreement check
k8s/inferenceservice.yaml     Standard-mode InferenceService template
scripts/00..09                build, pull, profile, train (both paths), import, deploy, smoke, verify, test
tests/                        15 tests: cleaning, guards, metrics, segmentation, serving
```

## Run order

```bash
./scripts/00_build.sh                          # image: pull + train + serve
./scripts/01_pull.sh customer-transactions     # download + sha256 manifest
./scripts/02_profile.sh                        # clean report + max feature correlation
./scripts/09_train_segments.sh                 # sweep -> MLflow -> S3 bundle
./scripts/04_import_image.sh                   # docker save | ssh | k3s ctr images import
./scripts/05_deploy.sh <mlflow_run_id>         # InferenceService -> Ready
./scripts/06_smoke.sh                          # real rows through Envoy Gateway
./scripts/07_verify.sh <mlflow_run_id>         # endpoint must match the bundle
./scripts/08_test.sh                           # plumbing tests
```

The supervised path is the same shape with `./scripts/03_train.sh`; it exits with
`BLOCKED — dataset 'customer-transactions' has no target column`, which is the guard working.

## Serving contract

`POST /v2/models/{name}/infer` with `{"inputs":[{"name":"rows","datatype":"BYTES","data":["{...}"]}]}`.
`/predict` takes `{"instances": [...]}` for curl. The bundle's `task` field decides the response
shape — `pd`/`decision`/`reasons` for a supervised bundle, `segment`/`risk_index`/`risk_band`/
`drivers` for a segmentation bundle. `EXPLAIN=0` disables reason codes.

## Notes for whoever runs this next

- The ml-node SSH key lives at `/opt/data/.ssh/ml_node_key` — **not** in `cache/scratch`, which is
  pruned. It had to be recovered once through `qemu-guest-agent`; that recipe is in the
  `ml-platform-stack` skill.
- `docker build` takes the container path (`/opt/data/…`); `-v` takes the host path (`/mnt/cache/…`).
- The experiment image needs `libgomp1` for lightgbm; lightgbm and shap are not in the jupyter image.

## Not in this repo

The platform (MLflow, SeaweedFS, KServe, k3s guest) lives in `Herms_work_repo/ml-platform`; the
notebook container exports `MLFLOW_TRACKING_URI=http://mlflow:5000`. MLflow is behind Pocket ID and
is deliberately notebook-only — scripts here run inside `ehabnet`.

## UI — `borrower-default-risk.shuqba.co`

One page that scores a borrower **and** documents the project: pipeline diagram, measured
dataset audit, the full (algorithm × k) sweep, segment profiles, request path, and a
"What this is not" panel. Under `ui/` in this folder; its own README records the layout and the
two traps.

| | |
|---|---|
| URL | `https://borrower-default-risk.shuqba.co` — tailnet only, Pocket ID passkey gate |
| Gate | `borrower-risk-oauth2` (oauth2-proxy :4180, `static://202` upstream) + Caddy `forward_auth` |
| App | `borrower-risk-ui` (FastAPI :8080, no host ports, on `ehabnet`) |
| Model call | the page posts to the **live** KServe endpoint, never to a copy of the bundle |
| DNS | Headscale `extra_records` A → 100.64.0.2 + `dns.nameservers.split` for the exact name |
| Cert | Let's Encrypt DNS-01 via the edge's Cloudflare token |
| Rebuild | `./scripts/10_ui.sh` |

The charts and tables are server-rendered from `ui/data/*.json` (+ the run's own PNGs), exported
once from MLflow run `3763ea47…`. Nothing on the page is illustrative: refresh the JSON and the
page follows.
