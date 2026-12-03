# Dataset profile — `computingvictor/transactions-fraud-datasets`

Source: <https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets>
Pulled once by `models/transactions-fraud/src/pull.py`; sha256 of every file is in
`datasets/transactions-fraud/MANIFEST.json`, raw bytes in `s3://datasets/transactions-fraud/raw/`.

## What ships

| file | bytes | content |
|---|---:|---|
| `transactions_data.csv` | 1,258,531,040 | 13,305,915 card transactions, 12 columns |
| `train_fraud_labels.json` | 159,083,088 | `{"target": {"<txn_id>": "Yes"|"No"}}` — 8,914,963 labels |
| `cards_data.csv` | 509,860 | 6,146 cards (brand, type, limit, open date, dark-web flag) |
| `users_data.csv` | 164,831 | 2,000 cardholders (age, income band, debt, **credit_score**) |
| `mcc_codes.json` | 4,716 | merchant category code → description |

## Shape after the data layer

```
transactions_raw                     13,305,915
amount unparseable                            0     (parsed from "$-77.00" explicitly)
date unparseable                              0
rows without a fraud label            4,390,952     dropped — the label file does not cover them
rows after label join                 8,914,963
fraud rows (full)                        13,332     0.1495%
capped to (random, seed 42)           2,000,000
fraud rows (capped)                       3,010     0.1505%
cards / users unmatched                       0
panel_rows (client x month)              139,216
panel_clients                              1,219
```

## The five facts that drive every modelling decision

1. **The label is fraud, not credit.** There is no loan, repayment, default or decision outcome
   anywhere in this dataset. Anything framed as "credit decisioning" is transaction authorisation
   with a simulated reward — the UI says so on every card.
2. **0.15% positives.** Accuracy is a trap: predicting "not fraud" for every row scores 99.85%.
   So: PR-AUC, precision@k, and a cost-derived operating point; never accuracy, never a 0.5 threshold.
3. **`amount` is a currency string** (`"$-77.00"`, `"$1,234.56"`). A bare `to_numeric` silently nulls
   the whole column; it is parsed with an explicit regex and the unparseable count is asserted.
4. **No income flow exists.** `users_data.yearly_income` is a static demographic band. Per the user's
   decision, monthly income is synthesised as `yearly_income / 12` and is **labelled synthetic**
   everywhere it appears — a flat constant is not a forecast.
5. **`cards_data` carries `card_number` and `cvv`.** Both are dropped at ingest, never written to a
   bundle or an S3 artefact. `address`, `latitude`, `longitude`, `zip` are dropped too: not secrets,
   but geo-identifiers a model can memorise.

## Split policy

Grouped by `client_id` (70/15/15). The same cardholder must not appear on both sides of a fold —
with 8 rows per customer on average, a random split leaks the person into the test set and inflates
every metric on the page. Forecasting models use a **time-based** cutoff (last 6 months held out)
instead, because a grouped split still lets a model see the future of other clients.
