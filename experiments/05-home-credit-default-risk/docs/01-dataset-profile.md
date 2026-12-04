# Dataset profile — Home Credit Default Risk

Measured, not assumed: every number here comes from `src/prepare.py` on the pulled bytes
(`datasets/home-credit/MANIFEST.json` records the sha256 of each raw file).

## Raw

| File | Bytes | Grain |
|---|---|---|
| `application_train.csv` | 166,133,370 | one row per application — **carries TARGET** |
| `application_test.csv` | 26,567,651 | submission set, no TARGET |
| `bureau.csv` | 170,016,717 | one row per prior credit at another institution |
| `bureau_balance.csv` | 375,592,889 | monthly status per bureau credit |
| `previous_application.csv` | 404,973,293 | prior Home Credit applications |
| `POS_CASH_balance.csv` | 392,703,158 | monthly POS / cash snapshots |
| `installments_payments.csv` | 723,118,349 | installment payment history |
| `credit_card_balance.csv` | 424,582,605 | monthly card snapshots |
| `sample_submission.csv` | 536,202 | 48,744 rows |
| `HomeCredit_columns_description.csv` | 37,383 | column dictionary |

**2.50 GB, 9 modelling tables + 1 dictionary.**

## Modelled frame

| | |
|---|---|
| Rows | **307,511** train / **48,744** test |
| Columns | **178** (122 application columns + 50 aggregates + 6 ratios) |
| Target | `TARGET`, **8.073 %** positive — **24,825** defaults |
| Rows dropped | **0** — histores are joined, never filtered |

## Aggregate blocks added

| Block | Columns | What it captures |
|---|---|---|
| `bureau` (+`bureau_balance`) | 14 | prior credits elsewhere: count, active/closed, debt, max overdue, share of months in 2+ DPD |
| `previous_application` | 12 | prior Home Credit applications: count, amounts, term, interest, approval rate |
| `installments_payments` | 7 | punctuality: mean/max days late, share paid late, underpayment |
| `POS_CASH_balance` | 8 | restructured loans: DPD, remaining instalments, completion rate |
| `credit_card_balance` | 9 | utilisation, balance, drawings, DPD |

## Known data problems, and what we did

- **`DAYS_EMPLOYED = 365243`** is a sentinel for "not employed". **55,374** rows in train (18 %)
  carry it. Left as a number it would read as a 1,000-year tenure and dominate the model. Nulled,
  plus a `FLAG_EMPLOYED_SENTINEL` indicator so the information "this person is not employed" is kept.
- **`EXT_SOURCE_1` is 56.4 % null** in train. Kept as null — the imputer and LightGBM both handle
  missing values, and imputing a credit-bureau score would invent one.
- **Five grains.** Aggregating the wrong frame gives one row per *payment* instead of per
  *application*; the join is on `SK_ID_CURR` after aggregation, and the ids are dropped before the
  frame reaches the model.
- **No target in `application_test.csv`.** It is never fitted on, only used for a submission preview.

## What is expected to dominate (to be confirmed at training)

`EXT_SOURCE_1/2/3` are the strongest single predictors in this dataset — they are external credit
bureau scores. **Not yet measured on our frame**; the training run reports their SHAP ranking, and
that is where the claim gets confirmed or dropped. Their dominance would not be leakage: they are
computed before the application decision, and lift over the logistic baseline is reported with and
without them.

## Why this dataset can support the requested model

The request was "predict how capable each applicant is of repaying a loan". `TARGET=1` is exactly
that outcome — payment difficulties on the first installments — so this is a supervised
classification task with 24,825 observed defaults, not a proxy. No synthetic label is used
(ml-work R7 is not engaged).
