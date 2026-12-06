# home-lab-ml-experiments

Experiments, notebooks and training specs for the self-hosted ML platform on `shuqba`.

## What this plugs into

| Piece | Where |
|---|---|
| Tracking + registry | MLflow 3 — `http://mlflow:5000` from inside `ehabnet`, https://mlflow.shuqba.co in a browser (Pocket ID gate) |
| Artifacts | `s3://mlflow` on SeaweedFS, endpoint `http://seaweedfs:8333` |
| Datasets | `s3://datasets/<key>/` on SeaweedFS; Kaggle token provisioned on host, VM and cluster |
| Training | Kubeflow Trainer `TrainJob` on the `ml-node` k3s guest (`192.168.10.121`), namespace `ml-training` |
| Serving | KServe `InferenceService` (Standard mode) in `ml-serving`, behind Envoy Gateway |
| Notebooks | https://jupyter.shuqba.co — tokenless, Pocket ID is the gate; work dir `/home/jovyan/work` |

## Conventions

- **Never hard-code the tracking URI.** Use `os.environ["MLFLOW_TRACKING_URI"]`, which the notebook
  image already exports. The MLflow UI is behind SSO, so code that logs must run inside `ehabnet`.
- **All training runs as a Kubeflow `TrainJob`**, never a bare `docker run` on the host. A model is
  only "trained" when the TrainJob reports `Complete` **and** its MLflow run exists with metrics, and
  the UI must be able to name the job that trained it.
- **No dataset bytes in git.** Every experiment pulls once into `datasets/`, uploads to
  `s3://datasets/<key>/raw/`, and commits only a `MANIFEST.json` with the sha256 of each file.
  `git rev-list --objects --all` should contain no blob over a few MB.
- **No credentials in the repo.** Tokens live under `/mnt/cache/appdata/ml-platform/` on the host and
  are mounted read-only into the consumers; oauth2-proxy env files sit in
  `/mnt/cache/appdata/hindsight-proxy/` at mode 640.
- **One directory per experiment**, each self-contained and none importing another's code. 03 and 04
  keep one sub-folder per model under `models/<model-slug>/`; 01 and 02 predate that layout and stay
  flat at their root (`src/`) — a deliberate exception, not an oversight.

## Layout

```
experiments/          # one directory per experiment, each self-contained
  <NN>-<dataset>/     # models/<model-slug>/{src,k8s,artifacts}, docs/, ui/, k8s/
try_tools/            # third-party tool evaluations on an existing experiment's dataset
  <tool>-poc/         # no serving, no UI page, no TrainJob — the deliverable is a verdict
```

| # | Experiment | What it shows |
|---|---|---|
| 01 | [`01-bank-marketing-nn`](experiments/01-bank-marketing-nn) | PyTorch MLP on Kaggle Bank Marketing — pull → train → MLflow → KServe V2. Test ROC AUC **0.8392**, PR-AUC 0.480, base rate 11.5 %, **lift 4.98×** at the shipped operating point. TrainJob `bank-marketing-nn`. UI: `ml.shuqba.co/01-bank-marketing-nn/` |
| 02 | [`02-borrower-default-risk`](experiments/02-borrower-default-risk) | No outcome column exists in the requested dataset, so this ships **unsupervised segmentation** (KMeans, k=2, silhouette **0.2505**, bootstrap ARI **0.9786**) plus a documented composite risk index that is explicitly *not* a PD. TrainJob `borrower-risk-segments`. UI: `ml.shuqba.co/02-borrower-default-risk/` |
| 03 | [`03-berka-credit`](experiments/03-berka-credit) | Three models on the Berka bank records: `income-forecast` (R² **0.4656**, skill **+35.8 %** over carry-forward), `pd-loan` (AUC **0.8500**, PR-AUC 0.6171, KS 0.533, Brier 0.0666 — small sample, 682 loans / 76 defaults), `credit-score` (PDO mapping, band D default rate 0.559). TrainJobs `berka-*`. UI: `ml.shuqba.co/03-berka-credit/` |
| 04 | [`04-transactions-fraud`](experiments/04-transactions-fraud) | Five models on 2M transactions at a 0.15 % fraud rate: `fraud-deep` (PR-AUC **0.5514**, ROC 0.9861, precision@100 **0.80**), `expense-forecast` (skill **+24–26 %** over carry-forward), `segmentation` (k=3, ARI 0.829), `health-index` (ρ **0.061** vs credit score — a reported negative result), `decision-policy` (supervised **−$0.0035**/txn; the contextual bandit loses badly at −$2.54 and says so). TrainJobs `txf-*`. UI: `ml.shuqba.co/04-transactions-fraud/` |
| 05 | [`05-home-credit-default-risk`](experiments/05-home-credit-default-risk) | LightGBM on 307,511 Home Credit applications at an **8.07 %** default rate. Out-of-fold ROC-AUC **0.7849** (logistic 0.7669), PR-AUC 0.2712, KS 0.428, Brier **0.0661** after isotonic calibration. Threshold **0.0888** from the 10:1 cost matrix → catches **69.4 %** of defaults at 18.6 % precision while declining 30.2 % of applicants — stated as the cost of the assumption, not hidden. TrainJob `hc-repayment-v5`. UI: `ml.shuqba.co/05-home-credit-default-risk/` |

Every page above is served by **`hub/`** — one container at https://ml.shuqba.co, tailnet-only behind
Pocket ID. Each experiment ships `ui/site.json` and the hub renders it; the old per-experiment
containers, images and oauth2-proxies are gone, and their hostnames 301 to the hub. Adding an
experiment is a commit, not a deployment. Each page links back to its MLflow run, the Jupyter
instance, the KServe endpoint and the `s3://models/<slug>/<run_id>/` bundle.

## Tool evaluations (`try_tools/`)

Not experiments — no model is served and no page is published; the deliverable is a verdict against
a baseline this repo already trusts, on the same dataset bytes.

| Tool | Dataset | Verdict |
|---|---|---|
| [`kumo-poc`](try_tools/kumo-poc/) — NVIDIA Kumo Engine, relational GNN with predictive queries | Berka (same eight tables as `03-berka-credit`) | **inconclusive**: zero engineered features, ROC-AUC **0.8791** mean of 3 runs (0.8440–0.9305) vs the `pd-loan` baseline's **0.8500** — the 0.087 spread is three times the +0.029 difference on a test third with 7 defaults. PR-AUC 0.4782 vs 0.6171. 1.08 M rows ingested in ~11 s, model in ~2 min on CPU |

## Not in this repo

The platform itself — MLflow, SeaweedFS, Jupyter, k3s, KServe, Kubeflow Trainer — lives in
`Herms_work_repo/ml-platform` and is documented in `/opt/data/docs/shuqba-full-setup.md` (§4.9e–4.9i).
