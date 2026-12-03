# 01 — Berka dataset profile (measured)

Source: <https://www.kaggle.com/datasets/marceloventura/the-berka-dataset> (CC0-1.0), pulled once
into `datasets/berka/raw/` with sha256 per file in `datasets/berka/profile.json`.

## Shape

| table | rows | cols | notes |
|---|---|---|---|
| trans | 1,056,320 | 10 | 1993-01-01 → 1998-12-31 |
| order | 6,471 | 6 | standing orders |
| client | 5,369 | 3 | birth_number encodes sex + DOB |
| disp | 5,369 | 4 | client↔account, type OWNER/DISPOSER |
| account | 4,500 | 4 | opened 1993, statement frequency |
| loan | 682 | 7 | **the only table with an outcome** |
| card | 892 | 4 | |
| district | 77 | 16 | no header names (`A1..A16`) |

## Two traps that produce silently wrong data

1. **The files are semicolon-separated**, not comma. Reading with the default `sep` yields one
   column per file and **no error** — every downstream step then works on garbage. `data_prep`
   sniffs the header instead of assuming.
2. **`type` is Czech**: `PRIJEM` (incoming), `VYDAJ` (outgoing), `VYBER` (cash withdrawal). A
   filter for `credit`/`debit` matches zero rows. The first build produced **0 usable rows** this
   way; the fix maps PRIJEM→income and VYDAJ+VYBER→spending.

## The label exists, so no labelling step was needed

`loan.status`:

| status | meaning | n |
|---|---|---|
| C | running, paid as agreed so far | 403 |
| A | finished, paid | 203 |
| D | running, **in trouble** | 45 |
| B | finished, **not paid** | 31 |

**default = status in {B, D} → 76 of 682 = 11.1%.** This is an observed outcome, so the optional
LLM-labelling stage (R7 of the skill) was skipped: a real target beats a synthesised one.

## Causality rules

- For loans, every behavioural feature is computed from transactions **strictly before
  `loan.date`** — post-decision data is leakage.
- `status` is the label and never a feature; `loan_id`/`account_id` are identifiers.
- Age and `days_since_last_txn` are measured **at the loan's own date**, not at a fixed 1998
  snapshot — a single reference date smuggles the loan year into a demographic feature (found and
  fixed after the first PD run).
- The last month of every account cannot be a forecast origin: 3 forward months must exist.

## Cleaning rules (all counted in `datasets/berka/clean_report.json`)

| rule | rows |
|---|---|
| panel rows dropped (lags or 3-month horizon unavailable) | 27,000 |
| panel rows dropped (no 3-month horizon) — superseded by the rule above | 13,500 |
| trans rows with negative amount → absolute | 0 |
| trans rows with unknown type | 0 |
| accounts without an OWNER disposition | 0 |

Outputs: `monthly_panel.parquet` 158,326 account-months · `loans.parquet` 682 rows with history ·
`accounts.parquet` 4,500 current snapshots.

## What the dataset cannot support

- **No income field.** "Income" is the credit-side cash flow; it is not salary.
- **682 loans / 76 defaults** is a small sample — the PD model's 0.86 AUC has a wide interval, and
  it should be read as a ranking aid, not a production cut-off.
- No collateral, pricing, employment or repayment-schedule data, so nothing about affordability
  beyond observed cash flow.
