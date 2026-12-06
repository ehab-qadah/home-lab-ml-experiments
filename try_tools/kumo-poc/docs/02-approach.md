# 02 — Approach

## The question, precisely

Both arms answer the same business question — *which loans will end up in arrears?* — with the same
label and the same source database:

| | baseline (`03-berka-credit/models/pd-loan`) | this POC |
|---|---|---|
| model | LightGBM + isotonic calibration | Kumo Engine GNN over the relational graph |
| inputs | 41 engineered features (transaction windows, balances, district codes) | 8 raw tables, no engineered columns |
| label | `loan.status in {B, D}` | same expression, written as PQL |
| split | StratifiedGroupKFold out-of-fold, all 682 loans | Kumo's held-out third (`SPLIT == 2`) |
| metric that decides | ROC-AUC, then PR-AUC at a cost-derived threshold | ROC-AUC, then PR-AUC |

The interesting variable is the second row: **who does the feature engineering.** In the baseline a
human decided that "average balance over the last 90 days" matters. In Kumo the graph says only that
`TRANS.ACCOUNT_ID → ACCOUNT`, and the model learns what to aggregate.

## The graph

Eight tables, eight edges, lifted verbatim from NVIDIA's published Berka example
(`local_kumo_engine_financial_loan_risk.py`, Apache-2.0) so that a poor result indicts the engine
rather than a schema we invented:

```
DISTRICT ── ACCOUNT ── DISP ── CLIENT
    │          │  │      └── CARD
    │          │  ├── LOAN      (the prediction entity)
    │          │  ├── ORDERS
    │          │  └── TRANS     (~1.06 M rows, the only table with real volume)
    └──────────┘ CLIENT.DISTRICT_ID
```

Edges, as `(source, foreign key, destination)`:

```
ACCOUNT.DISTRICT_ID → DISTRICT      CLIENT.DISTRICT_ID → DISTRICT
DISP.ACCOUNT_ID     → ACCOUNT       DISP.CLIENT_ID     → CLIENT
CARD.DISP_ID        → DISP          LOAN.ACCOUNT_ID    → ACCOUNT
ORDERS.ACCOUNT_ID   → ACCOUNT       TRANS.ACCOUNT_ID   → ACCOUNT
```

`TRANS` carries no direct edge to `LOAN`; a loan reaches its transactions over two hops
(`LOAN → ACCOUNT → TRANS`), which is exactly the part a hand-built feature would have to do with a
windowed join.

## The predictive query

```sql
PREDICT (LOAN.STATUS = 'B') OR (LOAN.STATUS = 'D') FOR EACH LOAN.LOAN_ID
```

Deliberate choices:

- **No time window on the target.** The example's query is static classification: one row per loan,
  answered from everything the graph knows about that loan's account. Writing
  `COUNT(TRANS.amount, 0, 90, days) > 0` instead would be forecasting a future window, which is a
  different question (and would need a prediction time per row).
- **Positive class is the default**, the complement of NVIDIA's "good loan" expression. Same model,
  inverted label, so the numbers read the same way as the baseline's PD.
- **`STATUS` is the only label source.** Kumo excludes the query's target columns from the inputs;
  no `DEFAULT` column is written to Parquet, so there is no second copy to leak.

## What was prepared, and why

`src/prepare.py` rewrites the raw CSV into typed Parquet. Four things are not cosmetic:

1. **`;` delimiter + quoted fields** — a plain `read_csv` yields one column named
   `"loan_id";"account_id";...` and Kumo happily builds a graph over a single string column.
2. **`YYMMDD` integers → timestamps** — `930101` as an integer is a huge-range numeric feature, not
   a point in time; the graph's ordering assumptions need the latter.
3. **`district.csv` has no id column** — `A1` *is* the district code, so it is renamed to
   `DISTRICT_ID`; without it the `DISTRICT` edges resolve to nothing.
4. **Dropped columns** — `TRANS.BANK`, `TRANS.ACCOUNT`, `ORDERS.ACCOUNT_TO`, `DISTRICT.A2` are
   identifiers/names that only add cardinality. Same drops as NVIDIA's example.

`tests/test_graph_contract.py` asserts the parts that fail silently: primary keys unique and
non-null, every foreign key resolving to a parent (allowing <5% orphans — closed accounts are real
Berka noise), dates actually being datetimes, and the label rate staying in a plausible band.

## Reproducing

Environment: CPU only. The host GPU is an RTX 3070 on a Gen1 ×1 link, which is slower than the CPU
for this graph size, and the container has no GPU device anyway.

```bash
bash scripts/00_prepare.sh      # ~10 s
bash scripts/01_run.sh          # minutes on CPU
bash scripts/02_compare.sh      # reads the baseline from MLflow
```
