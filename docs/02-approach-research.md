# 02 — Approach research: three models on one dataset

Three questions, three pipelines, one dataset. They are deliberately separate MLflow runs and
separate KServe endpoints (R4): a band change on the score must not invalidate the PD model, and a
forecast retrain must not touch credit policy.

## Model 1 — forecast income, spending, surplus for the next 3 months

| Approach | Verdict |
|---|---|
| Per-account ARIMA/ETS | rejected — most accounts have <24 usable months; fitting 4,500 fragile models is worse than one robust one |
| Global panel regression (LightGBM, multioutput) | **selected** |
| Deep sequence model (LSTM/TCN) | rejected — data volume per account does not justify it, and it cannot be explained to a planner |
| Seasonal-naive (carry last month) | **mandatory baseline**, not a strawman |

Setup: 158k account-months, 3 targets × 3 horizons, time-based split at 1998-07. The metric that
matters is **skill vs naive**, because MAE in currency has no scale on its own.

Result: income **+0.358**, spending **+0.368**, surplus **+0.383** — the model beats "no change" at
every horizon, which is the minimum bar for shipping a forecast at all.

Caveat that must travel with it: "income" is credits, not salary; the forecast assumes behaviour
stays similar to the last 12 months.

## Model 2 — probability of default for a given loan amount

| Approach | Verdict |
|---|---|
| Logistic regression on application features | **baseline** — the scorecard a bank would already have |
| LightGBM + isotonic calibration | **selected** |
| Survival / time-to-default | rejected — 682 loans, 76 events; not enough events to estimate a hazard curve |
| TabNet / deep tabular | rejected — 682 rows |

Controls: grouped 5-fold CV by `account_id` (a customer with two loans must not straddle a fold),
`status` dropped as the label, all features pre-decision, isotonic calibration because the output
feeds pricing, threshold from a cost matrix with a missed default at **10× a rejected good
borrower** — never 0.5.

The loan amount is a **feature**, which is what makes the endpoint answer "PD at *this* requested
amount" rather than replaying history.

Result: **AUC 0.8557, PR-AUC 0.6313, KS 0.540, Brier 0.0645** at threshold 0.055, against a logistic
baseline of **AUC 0.8242 / Brier 0.1379**. The boosting model beats the scorecard, so it earns its
place; the calibration halves the Brier error versus the uncalibrated baseline.

## Model 3 — credit score 1..1000

| Approach | Verdict |
|---|---|
| Regress a 1–1000 number directly | rejected — no natural target, and the scale stops meaning anything |
| Quantile-map the PD | rejected — loses the "every 40 points doubles the odds" property readers expect |
| **PDO log-odds mapping of the calibrated PD** | **selected** |

`score = offset + factor · ln((1−pd)/pd)` with `factor = PDO/ln 2`, **PDO = 40** (40 points halves
the bad odds). The offset anchors the **median** customer at 600, not the base rate: anchoring on
the base rate pushes ~84% of this population into the worst band and the score stops
discriminating. Bands are quantiles of the score (A best 20%, B 20–50%, C 50–80%, D worst 20%),
stored in the bundle so a reader can see they are population-relative.

Verified, not asserted: the mapping is **monotone in PD** (Spearman −1.0), and the bands separate
outcomes — A/B/C default rate 0.000, D 0.555.

This is **not** a bureau or regulated score; it ranks within this dataset only.

## Why no LLM labelling

`loan.status` is a real observed outcome (B/D = default). The R7 labelling path is for datasets with
no target and text evidence; using it here would have replaced a true label with an inference.
