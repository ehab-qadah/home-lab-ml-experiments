# 03-berka-credit

Three models on one dataset — a 3-month cash-flow forecast, a calibrated probability of default
for a requested loan amount, and a 1–1000 credit score — built end to end on the shuqba ML stack.
Generated from the `ml-work` skill; the layout is that skill's R1/R4 shape.

## Results (from the runs, not from intent)

| model | run | result |
|---|---|---|
| `income-forecast` | `98e8e32b` | skill vs seasonal-naive **+0.358 / +0.368 / +0.383** (income / spending / surplus) |
| `pd-loan` | `b18c90d6` | **AUC 0.8557**, PR-AUC 0.6313, KS 0.540, Brier 0.0645 at threshold 0.055; logistic baseline AUC 0.8242 |
| `credit-score` | `c5f969e2` | PDO mapping of the PD, **monotone (Spearman −1.0)**; band default rates A/B/C 0.000, D 0.555 |

## Layout

```
data_prep/            dataset-level ETL — audit.py, build.py (shared by all three models)
packaging/            assemble.py -> one serving bundle per model
models/
  income-forecast/    configs, src/train.py, artifacts/bundle.joblib, bundle.json
  pd-loan/            configs, src/train.py, artifacts/bundle.joblib, bundle.json
  credit-score/       configs, src/train.py, artifacts/bundle.joblib, bundle.json
serving/              one V2 app, three models, BUNDLE selects the artifact
ui/                   tailnet page: form, dataset audit, model cards, metrics, stack links
k8s/                  InferenceService template, one per model
docs/                 01 dataset profile · 02 approach research
datasets/berka/       raw/ (+ MANIFEST sha256), clean/ parquet, profile.json, clean_report.json
```

## Runbook

```bash
# once per dataset (R2)
kaggle datasets download -d marceloventura/the-berka-dataset -p datasets/berka/raw --unzip
python data_prep/audit.py            # profile: shapes, label distribution, sha256
python data_prep/build.py            # three parquet artefacts + counted clean report

# each model, own MLflow run
(cd models/income-forecast && python -m src.train)
(cd models/pd-loan        && python -m src.train)
(cd models/credit-score   && python -m src.train)   # needs pd-loan's artefacts first

python packaging/assemble.py         # -> models/<slug>/artifacts/bundle.joblib

docker build -t shuqba/berka-models:latest .
docker save shuqba/berka-models:latest | ssh -i /opt/data/.ssh/ml_node_key ehab@192.168.10.121 \
  'sudo k3s ctr images import -'
# render k8s/inferenceservice.yaml per model, apply, then
#   kubectl rollout restart deploy/<slug>-predictor -n ml-serving
```

## Six mandates

- [x] **R1** each model lives under `models/<slug>/`
- [x] **R2** dataset pulled once → `datasets/berka/raw/` + sha256 manifest (S3 upload pending, see gaps)
- [ ] **R3** UI tailnet-only — page is built; exposure not yet wired
- [x] **R4** three models, three configs, three bundles, three InferenceServices, one UI
- [x] **R5** metrics section explains every metric and why it is used
- [x] **R6** stack links section (MLflow, Jupyter, KServe, S3 paths, replica status)
- [x] **R7** not used — a real outcome column existed, so no LLM labelling ran

## Verified so far

- `data_prep/build.py` → 1,056,320 transactions, 158,326 account-months, 682 loans, 4,500 accounts.
- Three MLflow runs FINISHED with the metrics above, each against a baseline.
- `packaging/assemble.py` → three bundles (19.5 MB / 1.8 MB / 1.8 MB).

## Known gaps (stated, not hidden)

1. **Bundles are baked into the serving image** instead of fetched from `s3://models/<slug>/<run_id>/`.
   The `BUNDLE` env var is the seam to switch to S3; today a model change means an image rebuild.
2. **UI is not yet deployed or exposed.** No `berka-credit.shuqba.co` Caddy block, no Pocket ID client.
3. **No replica** of the dataset to postgres/clickhouse — R2 replication is opt-in and was not asked for.
4. **682 loans / 76 defaults**: the PD model is a ranking aid on a small sample, not a production cut-off.

## What this is not

- "Income" is credit-side cash flow, not salary (the dataset has no income field).
- The score is a PDO mapping of this dataset's PD — **not** a bureau or regulated score; its bands
  are quantiles of this population.
- No LLM labels are involved anywhere in these three models.

## Not in this repo

MLflow, SeaweedFS, Jupyter, KServe and the k3s guest live in `Herms_work_repo/ml-platform`.

## Training runs (Kubeflow TrainJob — R8)

Training happens **inside the k3s guest**, never `docker run` on the host (rule R8 in the `ml-work`
skill). One manifest per model in `k8s/`:

| Model | Manifest | Job name |
|---|---|---|
| `pd-loan` | `k8s/trainjob-pd-loan.yaml` | `berka-pd-loan-v2` |
| `income-forecast` | `k8s/trainjob-income-forecast.yaml` | `berka-income-forecast` |
| `credit-score` | `k8s/trainjob-credit-score.yaml` | `berka-credit-score` |

```bash
kubectl apply -f k8s/trainjob-income-forecast.yaml
kubectl get trainjob berka-income-forecast -n ml-training -w    # must reach Complete
kubectl logs -n ml-training -l jobset.sigs.k8s.io/jobset-name=berka-income-forecast
```

Inputs arrive from the cluster, not the host filesystem: `data_prep` publishes the cleaned parquet
to `s3://datasets/berka/clean/` once (R2) and each job's `src/fetch_data.py` pulls it before fitting.
`credit-score` additionally pins the exact PD model it scores via `PD_MODEL_URI`
(`runs:/<run_id>/models/pd-loan/pd.joblib`), recorded as a `lineage` artifact on its run.

Images: `shuqba/berka-train:<tag>` (training deps: boto3, pyarrow, mlflow) is separate from
`shuqba/berka-models` (serving). Rebuild, then
`docker save … | ssh ml-node 'sudo k3s ctr images import -'`. **Use a new tag every time** —
re-importing an existing tag does not move it and the job silently reruns old code.

Latest verified runs (all `Complete`, MLflow experiment `berka-credit`):

| Model | Run | Result |
|---|---|---|
| pd-loan | `08403ec7` | AUC 0.8500, PR 0.6171, Brier 0.0666 |
| income-forecast | `a186a86c` | skill vs naive: +0.358 / +0.368 / +0.383 |
| credit-score | `c5d6b4ce` | Spearman vs PD −1.0, band D default rate 0.559 |
