# 01 — Dataset audit (Berka / PKDD'99)

Source: the same bytes `experiments/03-berka-credit` already pulled
(`datasets/berka/raw`, Kaggle `marceloventura/the-berka-dataset`). This POC does not re-download it;
it points at that directory read-only.

## Tables, as ingested

| table | rows | primary key | notes |
|---|---:|---|---|
| `TRANS` | 1,056,320 | `TRANS_ID` | the only table with real volume; every account's statement lines |
| `ORDERS` | 6,471 | `ORDER_ID` | standing orders; **no date column** in this distribution |
| `DISP` | 5,369 | `DISP_ID` | account↔client bridge (joint accounts) |
| `CLIENT` | 5,369 | `CLIENT_ID` | `BIRTH_NUMBER` encodes sex + date of birth |
| `ACCOUNT` | 4,500 | `ACCOUNT_ID` | opened date, statement frequency |
| `CARD` | 892 | `CARD_ID` | `ISSUED` is the only `YYMMDD HH:MM:SS` field in the dataset |
| `LOAN` | 682 | `LOAN_ID` | **the prediction entity** |
| `DISTRICT` | 77 | `DISTRICT_ID` | 16 census columns; `A2` is the district name, dropped |
| **total** | **1,079,680** | | |

## The label

`LOAN.STATUS` is assigned by the bank after the fact:

| status | meaning | count | |
|---|---|---:|---|
| `C` | running contract, no problems | 403 | non-default |
| `A` | finished, repaid | 203 | non-default |
| `D` | running, **in debt** | 45 | **default** |
| `B` | finished, **not repaid** | 31 | **default** |

**76 of 682 loans default → 11.14 % base rate.** That is the same rate the baseline's MLflow run
logs (`lgbm_base_rate = 0.1114`), which is the cheapest possible check that this POC and the
existing experiment are labelling the same thing.

Two properties of that table matter for every number that follows:

- **682 rows total, 83 in the held-out third, 7 positives there.** A single ROC-AUC on 7 positives
  has a 95 % confidence interval roughly ±0.09 wide. Any difference smaller than that is noise, no
  matter how it is computed — so the runner is repeated and the spread reported.
- **`STATUS` mixes finished and running loans.** A loan still running has not had time to default;
  `C` partly means "not yet". The label is the bank's own, so this is inherited from the dataset
  rather than introduced here, but it caps how good any model can look.

## Leakage check

`STATUS` is the target expression, and no copy of it is written to Parquet — Kumo excludes the
query's target columns from the inputs. Everything else in `LOAN` (`AMOUNT`, `DURATION`,
`PAYMENTS`, `DATE`) is known at application time. `DISTRICT` census columns are static
demographics of the district the account was opened in.

The one genuinely post-outcome field is the *status itself*; there is no `PAYMENTS`-to-`STATUS`
history table in Berka, which is why this dataset can be modelled but never inspected for
drift-over-time.

## What the baseline does with this data

`03-berka-credit` hand-builds 41 features from the same tables (transaction windows over
`TRANS`, balance levels, district codes, account age) and fits LightGBM with isotonic calibration,
5-fold `StratifiedGroupKFold`, cost-optimal threshold at 10:1. Its logged numbers:
ROC-AUC 0.8500, PR-AUC 0.6171, KS 0.5325, Brier 0.0666.

That is the bar. This POC gets the same rows with **zero** engineered columns.
