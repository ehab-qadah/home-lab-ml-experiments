"""Train Kumo Engine on the Berka graph and score the held-out split.

Run: ``python -m src.run_kumo --parquet-dir data/berka_parquet --out runs/berka``

Artifacts, all under ``--out``:

* ``model/``              the exported Kumo model bundle
* ``training_table/``     generated examples with their SPLIT column
* ``predictions.parquet`` one row per held-out loan
* ``metrics.json``        this run's numbers, plus the query and plan it came from

The split is Kumo's own: SPLIT == 2 is the test third the engine holds out. Nothing here
re-splits the data, so the number is comparable with the engine's own evaluation rather
than with a split we chose after seeing the result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


# Matches the baseline's cost matrix (experiments/03-berka-credit: cost_fn=10, cost_fp=1):
# a missed default costs ten times a wrongly declined good loan.
COST_FN = 10
COST_FP = 1


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def pick_target(frame: pd.DataFrame) -> str:
    for candidate in ("TARGET", "TARGET_VALUE", "LABEL"):
        if candidate in frame.columns:
            return candidate
    reserved = {"ENTITY", "ENTITY1", "TIMESTAMP", "SPLIT"}
    leftovers = [c for c in frame.columns if c not in reserved]
    if not leftovers:
        raise KeyError(f"no target column in {list(frame.columns)}")
    return leftovers[0]


def main(parquet_dir: Path, out_dir: Path, scratch_dir: Path, accelerator: str) -> dict:
    from kumo.engine import (
        FileConnector,
        ModelOutputConfig,
        PredictionTable,
        Trainer,
        TrainingTableOutputConfig,
        configure,
    )

    from src.graph import build, QUERY

    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    # Kumo refuses to publish a model into a directory that already holds one
    # ("Publish to an empty destination directory"), so a re-run starts from a clean
    # output dir. Refuse to delete anything that is not a previous run of this script.
    if out_dir.exists() and any(out_dir.iterdir()):
        ours = {"model", "training_table", "metrics.json", "predictions.parquet", "scoring.parquet"}
        unexpected = {p.name for p in out_dir.iterdir()} - ours
        if unexpected:
            raise SystemExit(f"{out_dir} holds unexpected entries {sorted(unexpected)}; refusing to clear it")
        import shutil

        shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
    configure(scratch_dir=scratch_dir)

    graph, query = build(parquet_dir)
    graph.validate()
    query.validate()
    print(f"query: {QUERY}")
    print(f"task type: {query.get_task_type()}")

    snapshot = graph.snapshot()
    training = query.generate_training_table(snapshot, plan=None)
    plan = query.suggest_model_plan(snapshot)

    trainer = Trainer(plan, accelerator=accelerator)
    fit = trainer.fit(
        training,
        snapshot=snapshot,
        export_config=ModelOutputConfig(FileConnector(root_dir=str(out_dir)), path="model"),
    )
    print(f"engine metrics: {fit.metrics}")

    training.export(
        TrainingTableOutputConfig(FileConnector(root_dir=str(out_dir)), "training_table")
    )
    table = pd.read_parquet(out_dir / "training_table")
    target_column = pick_target(table)
    print(f"training table: {len(table)} rows, target column {target_column!r}, "
          f"splits {table['SPLIT'].value_counts().to_dict()}")

    # Score the validation and test thirds together: the operating threshold is chosen on
    # validation (the run must not tune on the rows it reports), and the baseline's own
    # number comes from a cost matrix, so 0.5 would compare the wrong object.
    holdout = table.loc[table["SPLIT"].isin([1, 2])].copy()
    if (holdout["SPLIT"] == 2).sum() < 2:
        raise ValueError(f"held-out split has {(holdout['SPLIT'] == 2).sum()} rows")

    entity_columns = [c for c in ("ENTITY1", "ENTITY") if c in holdout.columns]
    if not entity_columns:
        raise KeyError(f"no entity column in {list(holdout.columns)}")
    scoring = holdout[[entity_columns[0], "TIMESTAMP"]].rename(columns={entity_columns[0]: "ENTITY1"})
    scoring.to_parquet(out_dir / "scoring.parquet", index=False)

    population = PredictionTable.from_source_table(
        FileConnector(root_dir=str(out_dir))["scoring.parquet"],
        pq=query,
        snapshot=snapshot,
        plan=trainer.training_table_generation_plan,
    )
    scores = trainer.predict(
        population, snapshot=snapshot, binary_classification_threshold=0.5
    ).frame
    scores.to_parquet(out_dir / "predictions.parquet", index=False)

    merged = holdout.merge(
        scores, left_on=entity_columns[0], right_on="ENTITY", how="inner"
    )
    if len(merged) != len(holdout):
        raise AssertionError(f"scored {len(merged)} of {len(holdout)} held-out rows")

    validation = merged.loc[merged["SPLIT"] == 1]
    test = merged.loc[merged["SPLIT"] == 2]

    # Same 10:1 cost matrix the baseline uses (cost_fn=10, cost_fp=1), searched on validation.
    def expected_cost(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
        pred = (p >= threshold).astype(int)
        return float(((pred == 0) & (y == 1)).sum() * COST_FN + ((pred == 1) & (y == 0)).sum() * COST_FP)

    grid = np.unique(np.round(np.concatenate([np.linspace(0.0, 0.5, 101), validation["True_PROB"].to_numpy()]), 4))
    val_y = validation[target_column].astype(int).to_numpy()
    val_p = validation["True_PROB"].astype(float).to_numpy()
    cost_threshold = float(min(grid, key=lambda t: expected_cost(val_y, val_p, t)))

    y_true = test[target_column].astype(int).to_numpy()
    y_score = test["True_PROB"].astype(float).to_numpy()
    y_pred = (y_score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost_pred = (y_score >= cost_threshold).astype(int)
    ctn, cfp, cfn, ctp = confusion_matrix(y_true, cost_pred, labels=[0, 1]).ravel()
    metrics = {
        "rows": int(len(test)),
        "validation_rows": int(len(validation)),
        "positives": int(y_true.sum()),
        "base_rate": round(float(y_true.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "ks": round(ks_statistic(y_true, y_score), 4),
        "brier": round(float(brier_score_loss(y_true, y_score)), 4),
        "threshold": 0.5,
        "precision": round(float(tp / (tp + fp)) if tp + fp else 0.0, 4),
        "recall": round(float(tp / (tp + fn)) if tp + fn else 0.0, 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "cost_matrix": {"cost_fn": COST_FN, "cost_fp": COST_FP},
        "cost_threshold": round(cost_threshold, 4),
        "cost_threshold_metrics": {
            "precision": round(float(ctp / (ctp + cfp)) if ctp + cfp else 0.0, 4),
            "recall": round(float(ctp / (ctp + cfn)) if ctp + cfn else 0.0, 4),
            "confusion": {"tn": int(ctn), "fp": int(cfp), "fn": int(cfn), "tp": int(ctp)},
            "expected_cost": round(
                float(cfn * COST_FN + cfp * COST_FP) / max(len(y_true), 1), 4
            ),
        },
        "engine_metrics": {k: float(v) for k, v in (fit.metrics or {}).items()},
        "query": QUERY,
        "accelerator": accelerator,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, default=Path("scratch"))
    parser.add_argument("--accelerator", default="cpu", choices=["cpu", "gpu", "mps"])
    args = parser.parse_args()
    main(args.parquet_dir, args.out, args.scratch_dir, args.accelerator)
