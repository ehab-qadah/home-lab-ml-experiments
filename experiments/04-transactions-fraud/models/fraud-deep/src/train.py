"""Deep pattern-recognition model for card fraud (model 5).

Why a neural net here and not the LightGBM that wins elsewhere on this box: the request is
explicitly pattern recognition, and fraud is the one task in this dataset where the signal is
*interactions between categorical context and amount* rather than a monotone per-feature effect.
An MLP with learned embeddings for merchant category / channel / card attributes can represent
"small online purchase, unfamiliar MCC, odd hour" as one region of space, which is what fraud
investigators actually describe.

Honesty constraints baked in:
  * 0.1505% positives — accuracy is meaningless, so selection is on **PR-AUC**, and the reported
    operating point is precision/recall at a cost-derived threshold, never 0.5.
  * Class weighting, not resampling: SMOTE would corrupt the calibrated probability.
  * Isotonic calibration on the validation fold, because the output is a probability someone acts on.
  * The threshold comes from a cost matrix (FN = 20 x FP: a charged-back fraud plus investigation
    costs far more than a declined-but-genuine purchase the customer re-tries).
  * Grouped split by `client_id` — the same cardholder must not sit on both sides, or the model
    memorises the person and every number on the page is inflated.
"""
from __future__ import annotations

import json
import os
import pathlib

import joblib
import mlflow
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLEAN = ROOT.parent.parent / "datasets/transactions-fraud/clean"
ART = ROOT / "artifacts"

NUMERIC = ["amount_abs_log", "hour", "dow", "month", "is_online", "has_error",
           "credit_limit", "current_age", "credit_score", "yearly_income", "total_debt",
           "num_credit_cards"]
CATEGORICAL = ["mcc", "use_chip", "card_brand", "card_type", "merchant_state"]
TARGET = "is_fraud"
GROUP = "client_id"

CFG = {
    "hidden": [128, 64, 32],
    "dropout": 0.2,
    "epochs": 6,
    "batch_size": 8192,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "patience": 2,
    "cost_fn": 20.0,
    "cost_fp": 1.0,
    "seed": 42,
}


def load() -> pd.DataFrame:
    df = pd.read_parquet(CLEAN / "transactions.parquet")
    df["amount_abs_log"] = np.log1p(df["amount_abs"].clip(lower=0))
    for c in ("credit_limit", "yearly_income", "total_debt", "credit_score", "current_age"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).fillna("unknown")
    return df


def split(df: pd.DataFrame, seed: int = 42):
    """Group split by client_id: a cardholder is entirely in train, val or test."""
    clients = df[GROUP].dropna().unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(clients)
    n = len(clients)
    tr, va = clients[: int(n * 0.7)], clients[int(n * 0.7): int(n * 0.85)]
    te = clients[int(n * 0.85):]
    return (df[df[GROUP].isin(tr)], df[df[GROUP].isin(va)], df[df[GROUP].isin(te)])


def encode(tr, va, te):
    """Ordinal-encode categoricals on train, unseen -> index 0; impute numerics with train medians."""
    maps, sizes = {}, {}
    tr = tr.copy(); va = va.copy(); te = te.copy()
    for c in CATEGORICAL:
        cats = pd.Index(tr[c].astype(str).unique())
        maps[c] = {v: i + 1 for i, v in enumerate(cats)}   # 0 reserved for unseen
        sizes[c] = len(cats) + 1
        for part in (tr, va, te):
            part[c] = part[c].astype(str).map(maps[c]).fillna(0).astype("int64")
    med = tr[NUMERIC].median()
    mu, sd = tr[NUMERIC].mean(), tr[NUMERIC].std().replace(0, 1.0)
    for part in (tr, va, te):
        part[NUMERIC] = part[NUMERIC].fillna(med)
        part[NUMERIC] = (part[NUMERIC] - mu) / sd
    return tr, va, te, maps, sizes, {"median": med.to_dict(), "mean": mu.to_dict(), "std": sd.to_dict()}


def build_net(n_num, sizes, n_out=1):
    import torch
    from torch import nn

    class FraudNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(s, min(16, (s + 1) // 2)) for s in sizes.values()])
            emb_dim = sum(e.embedding_dim for e in self.embs)
            layers, prev = [], n_num + emb_dim
            for h in CFG["hidden"]:
                layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(CFG["dropout"])]
                prev = h
            layers += [nn.Linear(prev, n_out)]
            self.mlp = nn.Sequential(*layers)

        def forward(self, x_num, x_cat):
            e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
            return self.mlp(torch.cat([x_num] + ([torch.cat(e, dim=1)] if e else []), dim=1)).squeeze(-1)

    return FraudNet()


def main() -> int:
    import torch
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
    from torch import nn

    torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "transactions-fraud"))

    df = load()
    tr, va, te = split(df)
    tr, va, te, maps, sizes, scaler = encode(tr, va, te)

    Xn = lambda d: torch.tensor(d[NUMERIC].to_numpy(np.float32))
    Xc = lambda d: torch.tensor(d[CATEGORICAL].to_numpy(np.int64))
    y = lambda d: torch.tensor(d[TARGET].to_numpy(np.float32))

    net = build_net(len(NUMERIC), sizes)
    pos = float(tr[TARGET].mean())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - pos) / max(pos, 1e-9)]))
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])

    with mlflow.start_run(run_name="fraud-deep-mlp") as run:
        mlflow.log_params({**CFG, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                           "n_features_num": len(NUMERIC), "n_features_cat": len(CATEGORICAL),
                           "split": "grouped 70/15/15 by client_id", "calibration": "isotonic",
                           "selection_metric": "val pr_auc"})

        best, best_state, bad = -1.0, None, 0
        bs = CFG["batch_size"]
        for epoch in range(CFG["epochs"]):
            net.train()
            perm = torch.randperm(len(tr))
            tot = 0.0
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = crit(net(Xn(tr.iloc[idx.numpy()]), Xc(tr.iloc[idx.numpy()])), y(tr.iloc[idx.numpy()]))
                loss.backward(); opt.step()
                tot += float(loss) * len(idx)
            net.eval()
            with torch.no_grad():
                pv = torch.sigmoid(net(Xn(va), Xc(va))).numpy()
            ap = average_precision_score(va[TARGET], pv)
            mlflow.log_metrics({"train_loss": tot / len(tr), "val_pr_auc": ap, "val_roc_auc": roc_auc_score(va[TARGET], pv)}, step=epoch)
            print(f"[train] epoch {epoch+1} loss={tot/len(tr):.4f} val_pr_auc={ap:.4f}")
            if ap > best:
                best, best_state, bad = ap, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= CFG["patience"]:
                    print("[train] early stop"); break
        net.load_state_dict(best_state); net.eval()

        with torch.no_grad():
            pv = torch.sigmoid(net(Xn(va), Xc(va))).numpy().astype("float64")
            pt = torch.sigmoid(net(Xn(te), Xc(te))).numpy().astype("float64")

        iso = IsotonicRegression(out_of_bounds="clip").fit(pv, va[TARGET].to_numpy())
        pv_c, pt_c = iso.predict(pv), iso.predict(pt)

        # cost-derived threshold on the VALIDATION fold, applied unchanged to test
        grid = np.linspace(0.005, 0.9, 180)
        cost = [(CFG["cost_fn"] * ((pv_c < t) & (va[TARGET] == 1)).sum() +
                 CFG["cost_fp"] * ((pv_c >= t) & (va[TARGET] == 0)).sum(), t) for t in grid]
        thr = float(min(cost)[1])

        pred = (pt_c >= thr).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(te[TARGET], pred, average="binary", zero_division=0)
        metrics = {
            "test_pr_auc": float(average_precision_score(te[TARGET], pt_c)),
            "test_roc_auc": float(roc_auc_score(te[TARGET], pt_c)),
            "test_precision": float(prec), "test_recall": float(rec), "test_f1": float(f1),
            "test_threshold": thr,
            "test_cost_per_txn": float((CFG["cost_fn"] * ((pt_c < thr) & (te[TARGET] == 1)).sum() +
                                        CFG["cost_fp"] * ((pt_c >= thr) & (te[TARGET] == 0)).sum()) / len(te)),
            "base_rate": float(te[TARGET].mean()),
            "n_test_fraud": int(te[TARGET].sum()),
            "n_test": len(te),
        }
        # precision at a fixed review budget — the number an ops team actually plans against
        order = np.argsort(-pt_c)
        for k in (100, 500, 2000):
            top = order[:k]
            metrics[f"precision_at_{k}"] = float(te[TARGET].to_numpy()[top].mean())
        mlflow.log_metrics(metrics)
        print("[train] " + json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in metrics.items()}))

        ART.mkdir(parents=True, exist_ok=True)
        bundle = {
            "kind": "torch-mlp",
            "state_dict": best_state,
            "numeric": NUMERIC, "categorical": CATEGORICAL, "cat_maps": maps, "cat_sizes": sizes,
            "scaler": scaler, "hidden": CFG["hidden"], "dropout": CFG["dropout"],
            "threshold": thr, "isotonic_x": iso.X_thresholds_, "isotonic_y": iso.y_thresholds_,
            "metrics": metrics, "run_id": run.info.run_id,
        }
        joblib.dump(bundle, ART / "fraud_deep.joblib")
        mlflow.log_artifact(str(ART / "fraud_deep.joblib"), artifact_path="models/fraud-deep")
        (ROOT / "bundle.json").write_text(json.dumps({
            "model_slug": "fraud-deep", "task": "binary classification (fraud)",
            "run_id": run.info.run_id, "metrics": metrics, "threshold": thr,
            "features": NUMERIC + CATEGORICAL, "target": TARGET,
            "caveat": "0.15% base rate; PR-AUC and precision@k are the honest numbers, accuracy is not.",
        }, indent=2, default=float))
        print(f"[train] run {run.info.run_id} -> {ROOT/'bundle.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
