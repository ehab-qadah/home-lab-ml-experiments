# Kumo Engine POC — Berka credit default

**Question.** On the same eight-table Berka database the `home-lab-ml-experiments` repo already
models, how does Kumo Engine's relational GNN — which builds its own context from the graph, with
**no hand-built features** — compare with the hand-featured LightGBM PD model
(`experiments/03-berka-credit/models/pd-loan`, AUC 0.8500)?

That is the only question this repo answers. It is a POC: one graph, one query, one split, one
number next to the baseline, plus the reasoning for each metric. It is not a production pipeline.

## Results

<!-- RESULTS:BEGIN -->
Three runs, no seed control, aggregated (`src/aggregate.py`). Kumo on the 83-loan held-out third
(7 defaults) vs the LightGBM baseline's grouped-CV numbers over all 682 loans — **different
protocols, so read the deltas as directional.**

| metric | Kumo (mean of 3, range) | LightGBM (41 features) | delta |
|---|---|---|---|
| ROC-AUC | **0.8791** (0.8440–0.9305) | 0.8500 | +0.029 |
| PR-AUC | **0.4782** (0.3227–0.6292) | 0.6171 | −0.139 |
| KS | **0.7287** (0.6842–0.7895) | 0.5325 | +0.196 |
| Brier | **0.0647** (0.0585–0.0684) | 0.0666 | −0.002 |

**Verdict: inconclusive** — the run-to-run ROC-AUC spread (0.087) is three times the +0.029
difference, on a test set with seven positives. The POC does establish that the engine works on this
data with zero engineered features (1.08 M rows ingested in ~11 s, model in ~2 min on CPU), and it
isolates the one question worth chasing: a like-for-like split. Details and the metric reasoning:
[`docs/03-results.md`](docs/03-results.md).
<!-- RESULTS:END -->

## What Kumo Engine is

`pip install kumo-engine` gives an in-process Python library (NVIDIA, Apache-2.0). You describe the
tables and their keys, write one predictive query (PQL), and it (a) materialises the tables as an
on-disk graph, (b) samples each entity's related history up to its prediction time, (c) trains a GNN
on that context, (d) scores. No feature engineering, no point-in-time joins written by hand.

Docs: <https://docs.nvidia.com/sdgm/kumo-engine/get-started-with-kumo-engine/overview>

## Layout

```
results/            the three runs' metrics.json + summary + comparison, committed (20 KB)
src/prepare.py      Berka CSVs -> typed Parquet (delimiter, case, YYMMDD dates, district id)
src/graph.py        the eight tables, eight edges and the PQL — one definition
src/run_kumo.py     snapshot -> train -> score the held-out split -> metrics.json
tests/              graph contract: keys unique, every foreign key resolves
configs/berka.yaml  paths and knobs for a run
docs/               01 dataset audit, 02 approach, 03 results
```

## Run

Three stages, each a module. The defaults in `configs/berka.yaml` point at the sibling experiment's
raw Berka CSVs (`experiments/03-berka-credit/datasets/berka/raw`) and the `pd-loan` bundle, both
read-only.

```bash
# 1. Berka CSVs -> typed Parquet (writes data/berka_parquet, 16 MB, git-ignored)
python -m src.prepare --raw-dir experiments/03-berka-credit/datasets/berka/raw \
                      --out-dir data/berka_parquet

# 2. snapshot -> train -> score the held-out third (~2 min on CPU)
python -m src.run_kumo --parquet-dir data/berka_parquet --out runs/berka

# 3. the numbers, next to the LightGBM baseline
python -m src.compare --kumo-metrics runs/berka/metrics.json \
    --baseline-json experiments/03-berka-credit/models/pd-loan/bundle.json \
    --out runs/comparison.json
```

With Docker — the build is ~90 s once the uv layer is cached, 3.12 GB:

```bash
docker build -t shuqba/kumo-poc:poc2 .

# the image's entrypoint is `python -m`, so the module name is the first argument
docker run --rm --ulimit nofile=65535:65535 --shm-size=8g \
  -v "$PWD/data:/app/data" -v "$PWD/runs:/app/runs" -v "$PWD/scratch:/app/scratch" \
  shuqba/kumo-poc:poc2 src.run_kumo --parquet-dir data/berka_parquet --out runs/berka
```

`--shm-size` is not optional: at the 64 MB default Kumo silently drops `num_workers` 16 → 0 and the
trained model changes (best checkpoint moved from epoch 5 back to epoch 0). `--ulimit nofile` silences
Kumo's own open-file warning. The Berka raw CSVs are not in the image; mount them or run `prepare`
outside Docker.

## What this is not

- **Not a ranking of feature engineering against deep learning.** One dataset, one query, and no seed
  control in the API — three runs moved ROC-AUC by 0.087. Berka is small (682 loans, 76 defaults, 7 in
  the held-out third), so the honest verdict is the one in the results block: inconclusive.
- **Not a calibration claim.** Kumo's probabilities are reported with a Brier score and nothing else;
  the baseline is isotonic-calibrated, this is not, so do not read the matching Brier as agreement.
- **Not a serving story.** `run_kumo.py` leaves a model bundle on disk. Getting that behind the
  hub UI and KServe is a separate exercise (`ml-work` stages 6–9), deliberately out of scope.

## License / provenance

Graph shape and query form are lifted from NVIDIA's published example
(`examples/kumo-example-notebooks/kumo-engine/fsi/sdk-code-examples/local_kumo_engine_financial_loan_risk.py`,
Apache-2.0), so the POC measures the engine rather than a graph tuned to flatter it.
Berka data is the PKDD'99 financial dataset, already pulled by `experiments/03-berka-credit`.
