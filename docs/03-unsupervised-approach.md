# 03 — Unsupervised risk segmentation: approach and what it does not claim

Chosen after the supervised path was ruled out (`docs/01-dataset-profile.md`: no outcome column,
independent features). This document records what was built instead, why, and the boundary of
what the result means.

## The split of responsibility

| Question | Answered by | Reproducible? |
|---|---|---|
| How many groups are in this population, and what are they? | clustering, scored by silhouette + bootstrap ARI | yes — re-running gives the same answer |
| Which group is riskier? | **a weighted composite of named strain indicators, weights in `configs/segmentation.yaml`** | yes — but it is a *stated judgement*, not an estimated quantity |
| What is the probability this borrower defaults? | **nothing. Not estimated, not claimed.** | — |

That third row is the whole point. With no labels, a PD would be invented. Instead the model
returns a `risk_index` on 0–100 and a `risk_band`, both explicitly documented as a ranking of
strain, and the API response carries the caveat string on every prediction so a consumer cannot
mistake it for a probability.

## Methods considered

| Family | Tested / reason | Outcome |
|---|---|---|
| **KMeans** | tested, k = 2…8 | **selected**, k=2 |
| **Gaussian mixture (full covariance)** | tested, k = 2…8 | silhouette collapses (0.21 → 0.002); no better |
| **Ward agglomerative** | tested, k = 2…8 | unstable on bootstrap (ARI 0.20 at k=2) |
| DBSCAN / HDBSCAN | rejected before fitting | needs a density scale; on 9 standardised dimensions of near-independent data this returns one cluster plus noise |
| Self-organising maps / autoencoders | rejected | latent geometry is not interpretable enough to hand to a lending decision, and adds a training cost the data cannot justify |
| Supervised default model | impossible | no label |

The comparison was not decorative: all three candidates were fitted across seven values of k and
scored on silhouette, Calinski-Harabasz and Davies-Bouldin, then the top four were bootstrapped
(15 resamples, 80 % each) and scored by adjusted Rand index. Selection rule, stated in
`src/segment.py:choose()`: **highest silhouette among non-rejected candidates with stability
≥ 0.70**; if nothing clears the bar, the most stable candidate is returned with
`met_stability_bar = false` and must be reported as such.

## Result on the shipped dataset

6,002 borrowers, 9 features, 15 candidate configurations.

| model | k | silhouette | stability (ARI) |
|---|---|---|---|
| **kmeans** | **2** | **0.2505** | **0.979** |
| gmm | 2 | 0.2120 | 0.975 |
| ward | 2 | 0.1757 | 0.201 |
| kmeans | 3 | 0.1633 | 0.934 |
| kmeans | 4 | 0.1569 | — |

Selected: **KMeans, k = 2**, stable across resamples (ARI 0.98).

| segment | share | income | spend/income | purchases/mo | segment risk |
|---|---|---|---|---|---|
| 0 | 34.2 % | 40,358 | **0.66** | 17.9 | 47.3 (medium) |
| 1 | 65.8 % | 55,255 | 0.24 | 12.9 | 24.2 (low) |

**The honest reading:** silhouette 0.25 is weak-to-moderate — real customer segmentation on
behavioural data usually reaches 0.35–0.55. What this says is that the population does not
contain rich multi-dimensional structure; it splits essentially along one axis, spending relative
to income. That is consistent with the feature audit: independent columns can only produce a
split driven by whichever derived ratio happens to be noisiest.

So the deliverable is a **two-tier strain split plus a per-borrower risk index**, not five
personas. Because k=2 is too coarse to triage with, the band a borrower lands in comes from
tertiles of the index itself (`band_cuts` in the bundle), which gives low/medium/high regardless
of how many clusters exist.

## Risk index

Weighted z-score composite over four named strain indicators, all higher = riskier after
applying direction:

| Component | Direction | Weight | Why it is there |
|---|---|---|---|
| `spend_income_ratio` (annual spend / income) | + | 0.40 | the classic debt-service proxy |
| `log_income` | − | 0.25 | capacity to absorb a shock |
| `txn_to_monthly_income` | + | 0.20 | single-purchase size against monthly earnings |
| `Spending_Score` | − | 0.15 | thin/low engagement profile |

Mapping to 0–100 is fixed from the training population's min/max and stored in the bundle, so a
borrower scored today is comparable with one scored last week. Weights live in the config and are
echoed into every MLflow run (`w_*` params) — changing them is a visible, auditable event.

## Assumption that had to be made, and its blast radius

`Purchase_Frequency` is treated as **purchases per month**, so annual spend ≈
`Transaction_Amount × Purchase_Frequency × 12`. The dataset has no data dictionary. If the true
period is weekly, every ratio scales by a constant and the *ordering* of borrowers is unchanged —
but absolute ratio values and the 0–100 index are not meaningful in that case. This is stated in
`src/segment.py:engineer()` and in `docs/01-dataset-profile.md`.

## What would replace this, and when

The moment a labelled outcome exists (a `default` flag, a delinquency date, a charged-off field),
the supervised pipeline in `src/train.py` takes over: LightGBM + logistic baseline, grouped CV,
isotonic calibration, cost-based threshold, SHAP — see `docs/02-approach-research.md`. The
segmentation would then become a feature (`segment_id`, `risk_index`) rather than the answer.
