# 03 — Results

Three runs of the same graph and query, no seed control available in the API, aggregated by
`src/aggregate.py`. Numbers are on the 83-loan held-out third (7 defaults); the baseline's are
`StratifiedGroupKFold` out-of-fold over all 682 loans. **The two are not the same measurement**,
which is why the verdict below is about what this experiment *cannot* show.

## The numbers

| metric | Kumo (mean of 3, range) | LightGBM baseline (41 features) | delta |
|---|---|---|---|
| ROC-AUC | **0.8791** (0.8440 – 0.9305) | 0.8500 | +0.029 |
| PR-AUC | **0.4782** (0.3227 – 0.6292) | 0.6171 | −0.139 |
| KS | **0.7287** (0.6842 – 0.7895) | 0.5325 | +0.196 |
| Brier | **0.0647** (0.0585 – 0.0684) | 0.0666 | −0.002 |

Training: 530 examples, 30 steps/epoch, best checkpoint by validation AUROC, ~2 min per run on CPU
(1.4 M parameters, train AUROC reaches 0.998 — it overfits the 530 rows and early-stopping does the
real work).

Cost-optimal operating point (10:1 missed-default : false-decline, threshold searched on the
validation third, applied to the test third):

| run | threshold | precision | recall | expected cost/row |
|---|---:|---:|---:|---:|
| s1 | 0.083 | 0.146 | 0.857 (6/7) | 0.542 |
| s2 | 0.110 | 0.233 | 1.000 (7/7) | 0.277 |
| s3 | 0.086 | 0.219 | 1.000 (7/7) | 0.301 |
| baseline (its own split) | 0.030 | — | — | 0.485 |

## The verdict

> **Inconclusive.** The run-to-run ROC-AUC spread (0.0865) is three times the +0.029 difference
> between the two approaches, on a held-out set with **seven** positives. This experiment cannot
> separate a relational GNN with no engineered features from a tuned LightGBM with 41 of them.

What it *can* say:

1. **Kumo works on this data and this box.** Eight tables, 1.08 M rows, ingested in ~11 s; a real
   model in ~2 min on CPU, no GPU, no feature engineering, ~120 lines of code including the docstrings.
2. **The "no features" claim holds.** The graph is NVIDIA's published Berka schema, the query is one
   line, and nothing in the pipeline computes a transaction window or a balance aggregate.
3. **PR-AUC is the honest worry.** Mean 0.478 against the baseline's 0.617 is the one gap that points
   the same way every run — but it is also the metric with the widest spread (0.31), and the two
   numbers come from different protocols. It is a reason to run the like-for-like test, not a result.

## Why each metric, and how to read it here

- **ROC-AUC** — probability that a random defaulter scores above a random non-defaulter; threshold-free,
  so it measures ranking only. It is the decision metric because the bank's action (decline / investigate)
  is a ranking problem, not a probability-threshold problem. *Read this run as*: 0.879 ≈ "88 times out
  of 100 a real defaulter outranks a good loan", ±0.04 at this sample size.
- **PR-AUC** — area under precision-vs-recall; unlike ROC-AUC it is sensitive to the base rate, which is
  why it is 0.48 here and not 0.88. It answers "if I act on the top of the list, how much of what I find
  is real?" *Read it as*: at these class proportions, roughly half of the top-decile flags are true.
- **KS** — the largest gap between the cumulative score distributions of the two classes; the standard
  credit-risk separation statistic, and the one a risk committee will recognise. 0.73 is high, but it is
  computed on 83 rows.
- **Brier** — mean squared error of the probability itself (calibration + sharpness). 0.065 matches the
  baseline to three decimals — and that is *expected*, because Kumo applies Platt scaling to its head
  while the baseline uses isotonic; both land near the base rate. Do not read the match as agreement.
- **Expected cost** — the number that decides money: `10 × missed defaults + 1 × false declines`, per row.
  Kumo's 0.28–0.54 range straddles the baseline's 0.485, which is the cleanest illustration of how
  little this sample can resolve.

## What would make this a result

1. **A like-for-like split.** Re-fit the baseline LightGBM on Kumo's 530 training rows and score its 83
   test rows. Right now the baseline is measured on the rows it also trained on (out-of-fold, but on a
   different partition of a different n). That is the single highest-value follow-up, and it is ~30 lines
   because `03-berka-credit/data_prep/build.py` already produces the feature table.
2. **More seeds.** The API exposes no seed knob at `ModelPlan` level, but three runs already show the
   spread; ten would tighten the interval to roughly ±0.02 and might decide the PR-AUC question.
3. **A dataset with more defaults.** 76 positives is the binding constraint, not the model family.
   Home Credit (2.6 GB, 8 tables, 8 % default over 307 k applications) is already on this box and is
   the natural next step — hours of CPU per run, which is the trade.
4. **A second task shape.** Time-windowed forecasting (`PREDICT COUNT(TRANS.*, 0, 90, days)`) is where
   Kumo's point-in-time sampling should separate from hand-written window joins. The static query used
   here is the weakest case for it.

## Reproduce

```bash
bash scripts/00_prepare.sh
for i in 1 2 3; do
  docker run --rm --ulimit nofile=65535:65535 --shm-size=8g \
    -v "$PWD/src:/app/src:ro" -v "$PWD/data:/app/data" -v "$PWD/runs:/app/runs" -v "$PWD/scratch:/app/scratch" \
    shuqba/kumo-poc:poc2 -m src.run_kumo --parquet-dir data/berka_parquet --out "runs/berka-s$i" --scratch-dir scratch
done
docker run --rm -v "$PWD/src:/app/src:ro" -v "$PWD/runs:/app/runs" -w /app shuqba/kumo-poc:poc2 \
  -m src.aggregate runs/berka-s1 runs/berka-s2 runs/berka-s3 --out runs/summary.json
docker run --rm --network ehabnet -v "$PWD/src:/app/src:ro" -v "$PWD/runs:/app/runs" -w /app shuqba/kumo-poc:poc2 \
  -m src.compare --kumo-metrics runs/berka-s1/metrics.json --summary runs/summary.json \
  --tracking-uri http://mlflow:5000 --out runs/comparison.json
```
