# 01 — Dataset profile (measured, not assumed)

Source: <https://www.kaggle.com/datasets/mohammedarfathr/customer-transactions-dataset>
File: `unclean_customer_data.csv` (682,544 bytes, `kaggle datasets download` 2026-12-03)
Licence on the card: apache-2.0

## Shape

- **10,200 rows × 6 columns**
- Columns: `Customer_ID`, `Age`, `Annual_Income`, `Spending_Score`, `Purchase_Frequency`, `Transaction_Amount`

## What the audit found

| Issue | Measurement |
|---|---|
| **No target / label column** | There is no `Default`, `Delinquent`, `Charged_Off` or any outcome field. The dataset cannot be used to *train* a default classifier as shipped. |
| Duplicate customers | `Customer_ID` has 6,002 unique values over 10,200 rows — 4,198 repeated IDs (up to 6 rows per ID). 200 rows are exact duplicates. |
| Missing values | `Age` 257 (2.5%), `Transaction_Amount` 256 (2.5%). Other columns complete. |
| Impossible ages | 1 row with `Age = 0`; 462 rows (4.5%) with `Age < 18` — minors billed as borrowers. |
| Negative money | `Annual_Income` min **−17,177.83** (4 rows); `Transaction_Amount` min **−86.59** (217 rows). |
| Text/type damage | None — every column parses as numeric. "Unclean" here means outliers, not dirty strings. |

## The decisive problem: no signal

Pairwise Pearson correlation between all five feature columns:

|  | Age | Income | Spend | Freq | Txn |
|---|---|---|---|---|---|
| Age | 1.000 | 0.006 | 0.016 | −0.019 | −0.008 |
| Income | 0.006 | 1.000 | −0.000 | −0.007 | 0.005 |
| Spend | 0.016 | −0.000 | 1.000 | −0.000 | 0.013 |
| Freq | −0.019 | −0.007 | −0.000 | 1.000 | 0.013 |
| Txn | −0.008 | 0.005 | 0.013 | 0.013 | 1.000 |

Every |r| ≤ 0.02, and the marginals are near-perfectly uniform (`Spending_Score` fills 1–100 evenly, p10 = 11.2, p90 = 90.9). This is consistent with the file being **independent random draws per column**, not observed behaviour. There is no relationship in the data for a model to learn.

## Consequence for the project

A classifier needs a label, and a *useful* classifier needs features that carry information about that label. This dataset supplies neither. Any "default" column synthesized from these five columns would be a rule I invented, and a model trained on it would score well by re-learning my own rule — a number with no evidential value.

Two honest ways forward (asked of the user before training, no default assumed):

1. Train the default model on a labelled credit-risk dataset, and use this file as an optional schema/shape reference for "new borrower" input.
2. Keep this file as the feature source and have the user supply a label definition or a labelled variant.
