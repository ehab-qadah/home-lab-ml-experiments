# try_tools — tool evaluations

Third-party modelling tools, tried on a dataset this repo already models so the comparison has a
known baseline. These are **not** experiments: no serving, no UI page, no TrainJob, no registry
entry. The deliverable is a verdict and the reasoning behind it.

| tool | dataset | verdict | code |
|---|---|---|---|
| [Kumo Engine](kumo-poc/) (NVIDIA, Apache-2.0) — relational GNN, predictive queries | Berka, the same eight tables `experiments/03-berka-credit` uses | **inconclusive** on 682 loans; the engine works with zero engineered features, but the 0.087 run-to-run ROC-AUC spread is three times the +0.029 difference vs the hand-featured LightGBM | [`kumo-poc/`](kumo-poc/) |

## Why a separate folder

An experiment owns a target, a model, a bundle and a page — `ml-work` R1–R9 apply to it. A tool
evaluation has none of those: it needs a *fixed* baseline to measure against and freedom to be
inconclusive. Putting one under `experiments/` would put a "model" in the index that never serves
anything, and the page generator would look for a `site.json` that should not exist.

What they do share: the dataset bytes (read, never re-downloaded), the label definition, and the
baseline's own metrics — so a tool can be judged against the model this repo already trusts.

## Rules these follow

- **Never re-pull a dataset** — read `experiments/<NN>-<slug>/datasets/` read-only, so the tool and
  the baseline see identical bytes.
- **Report the run-to-run spread.** Two tools compared on one run each is a coin flip dressed as an
  evaluation; repeat the run and carry the range into the verdict.
- **State what the test cannot show.** "Inconclusive" with the reason (7 held-out positives) is a
  usable result; a verdict invented from a 0.03 delta on 83 rows is not.
- **Payloads stay local.** `data/`, `runs/` and `scratch/` are git-ignored per tool; only code,
  docs and the small metric JSONs are committed.
