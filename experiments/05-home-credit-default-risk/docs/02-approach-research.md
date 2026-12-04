# Approach research — predicting repayment capability (Home Credit Default Risk)

## The decision this score feeds

A loan application is either approved or declined. `TARGET=1` means the client had payment
difficulties on the **first installments** of the loan — i.e. they defaulted early. Two errors cost
different things:

- **False negative** (approve a defaulter): the principal is at risk. On these products that is
  roughly the full disbursed amount minus recoveries — 10–100× the interest the loan would earn.
- **False positive** (decline a good client): the lost margin, one loan's interest.

So the operating point is chosen from a cost matrix, never 0.5, and the output must be a
**calibrated probability** — the business compares it against an expected-loss threshold, not against
an arbitrary rank cut.

## What the data is

| Table | Grain | Rows (approx) |
|---|---|---|
| `application_train` | one row per application, **carries TARGET** | 307,511 (8.07 % positive) |
| `application_test` | submission set, no TARGET | 48,744 |
| `bureau` | one row per prior credit at another institution | 1.7 M |
| `bureau_balance` | monthly status per bureau credit | 27 M |
| `previous_application` | prior applications at Home Credit | 1.7 M |
| `POS_CASH_balance` | monthly POS/cash snapshots | 10 M |
| `installments_payments` | installment payment history | 13.6 M |
| `credit_card_balance` | monthly card snapshots | 3.8 M |

Nine tables, five different grains, keyed by `SK_ID_CURR` / `SK_ID_BUREAU` / `SK_ID_PREV`. The core
of the task is **aggregating the histories onto the application row** without leaking time.

## Candidate approaches, and why the chosen one wins

| Approach | What it would give | Cost here | Verdict |
|---|---|---|---|
| **Logistic regression on raw application columns** | interpretable baseline | minutes | **Built as the baseline.** The shipping model must beat it, or the complexity is not paying for itself |
| **LightGBM on aggregated history features** | the actual state of the art for this tabular problem | ~30 min CPU | **Chosen.** Native categorical handling, missing-value handling without imputation, fast enough on 10 vCPU |
| XGBoost / CatBoost ensembles | +0.001–0.002 AUC in a blend, mostly via diversity | 3× the training time, 3× the weight | Not built solo. One gradient-boosted family, documented, beats three undocumented near-duplicates |
| Neural net / denoising autoencoder | the 1st place team used DAE+NNs **for ensemble diversity** (their NN alone was 0.795 vs LGBM 0.8039) | hours, and this box's GPU is on a Gen1 ×1 link | Not built. The evidence says NN helps only as a weak learner in a stack, which is a different project |
| kNN target encoding (mean TARGET of the 500 nearest neighbours in EXT_SOURCE × credit/annuity space) | described by the winners as "very strong" | expensive at 307k×307k | Not built for v1; noted as the highest-value next step |
| Interest-rate reconstruction (from disbursed amount, annuity, term) | top-10 differentiator; the rate encodes Home Credit's own risk model | cheap | **Built** — it is arithmetic on provided columns, not external data (competition rules forbid external data) |

The 1st place solution used ~700 engineered features, 287 after Ridge-based forward selection, and
finished at CV 0.80657 / private 0.80570
([1st place writeup](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/home-aloan-1st-place-solution),
[discussion](https://www.kaggle.com/c/home-credit-default-risk/discussion/64480)). Their own summary
is that **feature engineering and selection mattered far more than hyper-parameter tuning**, and that
model diversity mattered more than any single strong model. That is the shape we follow: a heavy
feature layer, one well-tuned booster, a linear baseline to prove the lift.

## The structure we ship

1. **Feature layer** (`features.py`): per-table aggregation onto `SK_ID_CURR` — count/sum/mean/std/
   min/max plus domain ratios (credit-to-annuity, credit-to-income, days-employed-to-age), payment
   punctuality from `installments_payments` (days early/late, share paid late), and utilisation from
   `credit_card_balance`. Aggregate on the **full** history, then join; never truncate before the
   join or the counts silently change meaning.
2. **Model** (`train.py`): LightGBM, 5-fold stratified CV, class weighting instead of resampling
   (resampling corrupts calibration), isotonic calibration on out-of-fold predictions.
3. **Threshold**: derived from the cost matrix in `configs/credit-default.yaml`, reported alongside
   the default 0.5 so the cost of the default is visible.
4. **Explainability**: SHAP reason codes on the served model, so an underwriter sees why.

## Leakage discipline

- `SK_ID_CURR`, `SK_ID_BUREAU`, `SK_ID_PREV` are identifiers, never features.
- `DAYS_EMPLOYED = 365243` is a sentinel for "not employed" — flagged and nulled, not treated as a
  thousand-year tenure.
- Every aggregate is computed **over the whole history before the application date**, and the
  history tables are already censored at application time by the competition's construction; we do
  not reintroduce recency by joining current-month snapshots.
- `application_test` is never used for fitting, only for a submission preview.

## What this model cannot do

- It scores the **application**, not the person's whole financial life: it knows only Home Credit's
  and the bureau's view.
- It is trained on a 2018 portfolio of consumer loans in one emerging market; it is not a
  bureau-agnostic score and does not transfer without re-fitting.
- AUC is a ranking metric. The number the business acts on is the calibrated PD at the cost-derived
  threshold, and the page reports both.

## References

- [1st place solution (Home Aloan)](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/home-aloan-1st-place-solution) — 700 features, 287 selected, CV 0.80657 / private 0.80570
- [1st place discussion thread](https://www.kaggle.com/c/home-credit-default-risk/discussion/64480)
- [2nd place (ikiri_DS)](https://www.kaggle.com/c/home-credit-default-risk/discussion/) — DAE + NN + LGBM + CatBoost blend
- [Silver-medal writeup](https://amalog.hateblo.jp/entry/kaggle-home-credit) — per-table features, `feature_fraction = max(0.1, sqrt(n)/n)`
