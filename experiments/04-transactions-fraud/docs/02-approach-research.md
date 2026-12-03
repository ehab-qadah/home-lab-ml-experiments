# Approach research — what was considered, what was built, and why

Five model families were requested against one card-transaction dataset. Each section states the
candidates, the selection, and the reason in terms of *this* data rather than general folklore.
References are to the methods themselves; no claim here depends on a benchmark I did not run.

---

## 1. Income & expenses forecasting

| candidate | why it was considered | why it lost |
|---|---|---|
| SARIMA / ETS per client | classic, interpretable, handles seasonality | 1,219 clients × 30+ months of sparse counts — most series are too short and too irregular to fit a state-space model reliably; 1,219 separate fits is also slow on CPU |
| Prophet | robust to missing months, holidays | heavier dependency, and the per-client series have no holiday structure worth modelling |
| DeepAR-style RNN | strong for many related series, gives distributions | CPU-only box; ~1.2k series × 3 horizons does not justify a sequence model, and it would need tuning we cannot afford to spend a GPU-less session on |
| **LightGBM per horizon (chosen)** | handles NaN lags, mixed feature types, trains in seconds, one model per horizon | loses the explicit time-series error structure — mitigated by reporting against a carry-forward baseline |
| carry-forward baseline | the number a forecast must beat | it *is* the baseline, reported alongside every horizon |

**Selected:** LightGBM regressor per horizon (h = 1, 2, 3) on lag features, scored by
`1 − MAE_model / MAE_carry-forward`. Rationale: with ~12 months per client and heavy sparsity,
capacity is not the binding constraint — the lags are. Reporting skill against carry-forward makes a
weak result impossible to hide (Ke et al., *LightGBM*, NeurIPS 2017).

**The honest limit:** income is a synthetic flat band (`yearly_income / 12`); the surplus line moves
only because spend moves. Any real income forecast needs salary-credit data this dataset lacks.

## 2. Customer segmentation

| candidate | consideration | outcome |
|---|---|---|
| KMeans on RFM + behaviour | fast, stable given scaling, easy to name clusters | **chosen** |
| Gaussian mixture | soft assignment, elliptical clusters | rejected: on 1,219 clients it fits covariance noise, and hard labels are what a UI needs |
| Ward hierarchical | no k needed up front | rejected: O(n²) memory and the dendrogram cut is as arbitrary as k |
| DBSCAN / HDBSCAN | finds arbitrary shapes, flags outliers | rejected: with dense behavioural features nearly everything joins one blob, or the min-samples choice decides the answer |

**Selected:** KMeans with `k` swept 2–8 by **silhouette**, then a 10-round 80% bootstrap
**adjusted Rand index** to check the clusters are stable (Rousseeuw, *Silhouettes*, 1987).
A segmentation that changes on refit is decoration.

## 3. Financial health indicators

No label exists, so this cannot be supervised. Options were: (a) fit a regressor against the
`credit_score` column, (b) build a transparent weighted composite, (c) cluster into health bands.

**(b) chosen.** Predicting `credit_score` would either reproduce a bureau model badly or trip over
the fact that `credit_score` is itself an input feature to it — circular. A documented composite
(savings rate 25%, spend volatility 15%, utilisation 15%, debt-to-income 20%, buffer 10%, category
diversity 10%, fraud exposure 5%) is auditable line by line, and Spearman agreement with
`credit_score` is *reported* as a sanity check rather than optimised as a target.

## 4. Decision policy — supervised vs reinforcement learning

| candidate | consideration | outcome |
|---|---|---|
| **Cost-sensitive LightGBM + argmin expected cost** | direct, calibrated, standard in production fraud/credit stacks | **chosen — "supervised decisioner"** |
| **Contextual bandit (per-action logistic scorers, IPS-evaluated)** | answers "what should we do", evaluable off-policy; the RL shape the request asks for | **chosen — "bandit policy"**, on a documented uniform exploration policy |
| Deep Q-learning / offline RL (CQL, BCQ) | strongest offline-RL methods | rejected: needs a transition model or a large logged dataset with known behaviour policy; with a *simulated* reward it would demonstrate library usage, not learning |
| Always-allow baseline | the null policy | reported as the floor every policy must beat |

**Selected:** both, side by side on identical held-out transactions, evaluated with the same
simulated cost model (review £3, wrongly blocked genuine £25, allowed fraud = transaction amount).
The bandit is evaluated by inverse-propensity scoring with uniform propensities (1/3), which is
unbiased under the logging policy assumed here (Li et al., *LinUCB*, WWW 2010; Horvitz–Thompson
estimators for IPS). **Every reward is simulated; this is not credit underwriting.**

## 5. Deep learning for pattern recognition

| candidate | consideration | outcome |
|---|---|---|
| **MLP with categorical embeddings** | represents "odd hour × online × unfamiliar MCC × amount" as one region; CPU-trainable on 2M rows | **chosen** |
| LSTM/GRU over per-card sequences | captures ordering within a card's history | rejected on cost: sequence batching of 2M rows on 10 vCPU overruns every reasonable training budget, and the win over an MLP here is unproven |
| Autoencoder (unsupervised anomaly) | no labels needed, catches novel fraud | rejected as the *primary* because 13k labelled frauds exist — using them is strictly better; noted as the right choice if labels were absent |
| Gradient boosting | usually the tabular winner | used for the decisioner; not chosen here because the request was explicitly for deep pattern recognition, and it gives a second, differently-shaped model to compare |

**Selected:** MLP with embeddings (128→64→32), class-weighted BCE, isotonic calibration on validation,
threshold from the cost matrix, grouped split by client. Scored by PR-AUC and precision@k, since
accuracy at a 0.15% base rate measures nothing (Arik & Pfister, *TabNet*, AAAI 2021, for the
tabular-deep-learning framing; Zadrozny & Elkan, 2002, for isotonic calibration).

---

## What this experiment deliberately does not claim

- No model here predicts **creditworthiness**. The dataset has fraud labels, not repayments.
- The RL policy's reward is a **cost model**, not observed outcomes; its numbers are simulated.
- The health index is a **composite**, not a score anyone should lend against.
- The income series is **synthetic**; the expense forecast is real, the income line is arithmetic.
