# 02 — Approach research: what is actually used for default prediction

Scope: binary classification of a *new borrower* → will default (1) / will not (0), scored from
tabular application + transaction features, with a probability output (PD) rather than only a hard
label, because lending decisions need a calibrated risk, not just a class.

## 1. The candidate families

| # | Family | Representative | Strengths | Weaknesses on this problem |
|---|---|---|---|---|
| A | Linear / scorecard | Logistic regression, L1/L2 (lasso) | Interpretable per-coefficient, monotone, trivially auditable, calibrates well, the industry baseline (WOE scorecards) | Misses interactions and non-linearity unless hand-engineered; needs careful binning |
| B | Bagged trees | Random Forest | Robust, little tuning, handles mixed scales | Poorly calibrated for PD, memory-heavy, no native missing-value logic, usually beaten by boosting |
| C | Gradient boosting | XGBoost, LightGBM, CatBoost | Best accuracy on tabular credit data in essentially every benchmark; native missing-value handling; fast; feature importance + SHAP | Can overfit rare events, needs monotonic constraints for sane risk curves, less transparent than a scorecard |
| D | Neural / deep tabular | MLP, TabNet, FT-Transformer | Learns interactions, good with very wide/behavioural sequences | Needs more data than a home lab has; unstable; TabNet's advantage over boosting is unproven outside its own papers |
| E | Imbalance treatment | class weights, SMOTE / SMOTEENN / SMOTETomek | Recovers recall on the minority class | Resampling inflates optimistic metrics and breaks probability calibration; threshold tuning + class weights usually serve better for PD |

## 2. What the literature says

- **Alonso & Carbó (Banco de España, Working Paper 2105, 2021)** — 75,000 real Spanish bank loans,
  Logit vs Lasso vs CART vs Random Forest vs XGBoost vs Deep Learning, evaluated on both
  classification *and* calibration. ML beats Logit, **XGBoost is the strongest**, and — the load-bearing
  finding for us — **the most complex models (deep nets) do not necessarily predict better**. Same
  paper prices the gain: 12.4–17% lower regulatory capital vs Lasso. It also names the price of
  complexity: interpretability, stability, governance.
- **Nguyen et al. (Cogent Economics & Finance, 2025)** — 7,542 Vietnamese borrowers, AdaBoost vs
  XGBoost vs LightGBM vs CatBoost on six metrics. **LightGBM wins**; the top drivers are Monthly
  Liability, Credit Balance, Credit History Length, Max Credit Limit, Yearly Income — i.e. *debt
  service and credit history*, not demographics.
- **Yu et al. (arXiv:2408.03497, 2024)** — 40k+ bank records, PCA/t-SNE + LightGBM / XGBoost / TabNet,
  with SMOTEENN. **LightGBM + PCA + SMOTEENN** is the best combination, ahead of TabNet. Note what is
  doing the work: resampling a small, imbalanced sample, and the result is dataset-specific.
- **Ginting et al. (BIC 2024, Atlantis Press)** — LR vs RF vs XGBoost vs CatBoost with SMOTETomek.
  Ensembles, **XGBoost and CatBoost specifically**, beat logistic regression on accuracy and
  robustness under imbalance.

**Consistent picture:** boosting (XGBoost / LightGBM / CatBoost) is the accuracy ceiling on tabular
credit data; logistic regression remains the baseline that must be beaten to justify anything
heavier; deep tabular models rarely repay their cost at this data scale; resampling changes the
metrics more than it changes the model.

## 3. Two things the accuracy literature under-weights, and that decide this build

1. **Calibration, not just AUC.** A PD feeds pricing and provisioning. Boosting is systematically
   over-confident out of the box; it needs `CalibratedClassifierCV` (isotonic or Platt) and a
   reliability curve + Brier score reported next to ROC-AUC.
2. **A decision threshold with a cost attached.** "Default vs not" is not a 0.5 problem — missed
   defaults and rejected good borrowers cost different amounts. The threshold must come from an
   explicit cost matrix, not from `argmax`.

## 4. Selection (pending the label question in `01-dataset-profile.md`)

**Primary: LightGBM** in an sklearn `Pipeline` with the fitted preprocessor bundled in the artifact.
**Baseline: L2 logistic regression** on the same folds — reported side by side, because a boosting
model that cannot beat a scorecard does not deserve to be deployed.

Why LightGBM over XGBoost/CatBoost here:

- Fastest on CPU, which is the only accelerator this box really has (the RTX 3070 sits on a Gen1 ×1
  link, ~250 MB/s — see `ml-platform-stack`). Training thousands of candidate configs on CPU favours
  LightGBM's histogram method.
- Native categorical + missing-value handling, which suits transaction-derived and application fields
  without a one-hot explosion.
- TreeSHAP support via `shap`, so per-applicant reason codes are available for a lending decision —
  the same reason a bank would accept it.
- CatBoost's edge is high-cardinality categoricals; not the deciding factor on a handful of
  application fields. XGBoost's edge is maturity; LightGBM's is speed at equal accuracy.

Why not the alternatives: Random Forest (B) is a weaker, poorly calibrated version of C; TabNet/MLP
(D) needs data volume this box does not have and is beaten in the benchmarks above; SMOTE (E) is held
in reserve as an ablation, not the default, because it corrupts PD calibration.

**Non-negotiables in the build:** time- or ID-grouped split (same customer must not appear in both
train and test — the 4,198 duplicated IDs in the shipped file make a naive split a leak), class
weights rather than synthetic minority rows, isotonic calibration, SHAP explanations, and metrics
reported at a cost-derived threshold.

## 5. Delivery target (already standing on this box)

Train inside the `jupyter`/`ehabnet` environment → log params, metrics, dataset digest and the
bundled preprocessor to MLflow (`mlflow.shuqba.co`, notebook-only by design) → register the model →
serve as a KServe `InferenceService` in Standard mode on `ml-node` (192.168.10.121) with a custom
V2 predictor container → verify by a real `POST /v2/models/{name}/infer`. This is the same path
`01-bank-marketing-nn` took, so it is proven on this stack.
