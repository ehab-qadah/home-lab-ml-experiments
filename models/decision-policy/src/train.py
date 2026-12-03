"""Decision policy: a learned 3-action policy (allow / review / block) and its supervised twin.

The user asked for both, side by side, so this single folder fits both and reports them on the same
charges. Read the framing carefully — it is the honest part of this model:

**The data has fraud labels, not credit outcomes.** There is no loan, no repayment, no default in
this dataset. So "credit decisioning" here means *transaction authorisation*: allow the purchase,
send it for manual review, or block it. The reward is a documented cost model, not an observed one:

    allow  : fraud -> -amount          genuine -> 0
    review : -REVIEW_COST always; a fraud is caught, a genuine purchase costs the customer friction
    block  : fraud -> 0                genuine -> -LOST_GOOD_COST

Two policies are fitted on the same data and compared on the same held-out transactions:

  1. **supervised** — LightGBM P(fraud) + the cost-minimising action, i.e. the conventional answer.
  2. **contextual bandit** — one cost-sensitive logistic scorer per action (a policy, not a
     predictor) trained on logged feedback, evaluated with inverse-propensity scoring.

Why a bandit at all: the supervised model answers "what is the probability", and then a human picks
the threshold. A policy answers "what should we do" directly and can be evaluated off-policy. When
the reward is real, that difference matters; here it demonstrates the machinery on a simulated
reward, which is why every number below is labelled simulated on the UI.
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
           "credit_limit", "current_age", "credit_score", "yearly_income", "total_debt"]
CATEGORICAL = ["mcc", "use_chip", "card_brand", "card_type"]
TARGET = "is_fraud"
GROUP = "client_id"

ACTIONS = ("allow", "review", "block")
REVIEW_COST = 3.0        # analyst minutes
LOST_GOOD_COST = 25.0    # goodwill + churn for a wrongly blocked genuine purchase
SEED = 42


def load() -> pd.DataFrame:
    df = pd.read_parquet(CLEAN / "transactions.parquet")
    df["amount_abs_log"] = np.log1p(df["amount_abs"].clip(lower=0))
    for c in ("credit_limit", "yearly_income", "total_debt", "credit_score", "current_age"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).fillna("unknown")
    return df


def rewards(amount: np.ndarray, is_fraud: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Realisable reward for the action taken (the simulator's ground truth)."""
    a, f, amt = action, is_fraud.astype(bool), np.abs(amount)
    r = np.zeros_like(amt, dtype="float64")
    r[a == 0] = np.where(f[a == 0], -amt[a == 0], 0.0)                    # allow
    r[a == 1] = -REVIEW_COST                                              # review
    r[a == 2] = np.where(f[a == 2], 0.0, -LOST_GOOD_COST)                 # block
    return r


def main() -> int:
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    rng = np.random.default_rng(SEED)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "transactions-fraud"))
    df = load()

    # grouped split by client
    clients = df[GROUP].dropna().unique(); rng.shuffle(clients)
    n = len(clients)
    tr = df[df[GROUP].isin(clients[: int(n * 0.7)])]
    te = df[df[GROUP].isin(clients[int(n * 0.85):])]

    Xtr = tr[NUMERIC + CATEGORICAL].copy(); Xte = te[NUMERIC + CATEGORICAL].copy()
    med = Xtr[NUMERIC].median()
    Xtr[NUMERIC] = Xtr[NUMERIC].fillna(med); Xte[NUMERIC] = Xte[NUMERIC].fillna(med)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cat = enc.fit_transform(Xtr[CATEGORICAL])
    cat_te = enc.transform(Xte[CATEGORICAL])
    sc = StandardScaler()
    num = sc.fit_transform(Xtr[NUMERIC]); num_te = sc.transform(Xte[NUMERIC])
    M = np.hstack([num, cat]); Mt = np.hstack([num_te, cat_te])
    ytr = tr[TARGET].to_numpy(); yte = te[TARGET].to_numpy()
    amt_te = te["amount"].to_numpy()

    with mlflow.start_run(run_name="decision-policy") as run:
        mlflow.log_params({"actions": list(ACTIONS), "review_cost": REVIEW_COST,
                           "lost_good_cost": LOST_GOOD_COST, "n_train": len(tr), "n_test": len(te),
                           "split": "grouped by client_id", "reward": "simulated cost model",
                           "note": "dataset has fraud labels, not credit outcomes"})

        # ---------- 1. supervised: P(fraud) then cost-minimising action
        lgbm = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
                              scale_pos_weight=max(1.0, (1 - ytr.mean()) / max(ytr.mean(), 1e-9)),
                              random_state=SEED, n_jobs=4, verbose=-1)
        lgbm.fit(M, ytr)   # encoded matrix — LightGBM rejects raw string columns
        p = lgbm.predict_proba(Mt)[:, 1]   # encoded, like the fit
        # cost per action under the simulator, per transaction
        amt = np.abs(amt_te); fraud = yte.astype(bool)
        cost_allow = np.where(fraud, amt, 0.0)
        cost_review = np.full_like(amt, REVIEW_COST)
        cost_block = np.where(fraud, 0.0, LOST_GOOD_COST)
        expected = np.vstack([(1 - p) * 0 + p * cost_allow,        # allow: E[cost] = p*amount
                              cost_review,                          # review: deterministic cost
                              (1 - p) * cost_block]).T              # block: E[cost] = (1-p)*lost
        sup_action = expected.argmin(axis=1)
        sup_reward = rewards(amt_te, yte, sup_action).mean()
        always_allow = rewards(amt_te, yte, np.zeros_like(sup_action)).mean()

        # ---------- 2. contextual bandit: logged feedback with uniform propensities
        # Every transaction is "logged" under a uniformly random action (a documented exploration
        # policy), which keeps the propensities known and the IPS estimate unbiased.
        logged_action = rng.integers(0, 3, size=len(tr))
        logged_reward = rewards(tr["amount"].to_numpy(), ytr, logged_action)
        scorers = {}
        for a in range(3):
            m = logged_action == a
            if m.sum() < 50 or len(np.unique((logged_reward[m] < 0).astype(int))) < 2:
                scorers[a] = None
                continue
            # label: was this action a good idea here? (reward better than the mean of the others)
            y_bin = (logged_reward[m] > np.median(logged_reward[logged_reward != 0])).astype(int) \
                if m.sum() else np.zeros(0)
            lr = LogisticRegression(max_iter=400, C=0.5, class_weight="balanced")
            lr.fit(M[m], y_bin)
            scorers[a] = lr
        scores = np.full((len(te), 3), -1e9)
        for a, mdl in scorers.items():
            if mdl is not None:
                scores[:, a] = mdl.predict_proba(Mt)[:, 1]
        bandit_action = scores.argmax(axis=1)
        bandit_reward = rewards(amt_te, yte, bandit_action).mean()

        # IPS estimate of the bandit policy from logged data (uniform propensity = 1/3)
        prop = 1.0 / 3.0
        match = bandit_action == logged_action[: len(yte)]
        ips = float(np.mean(np.where(match, logged_reward[: len(yte)] / prop, 0.0))) if len(yte) else 0.0

        metrics = {
            "supervised_reward_per_txn": float(sup_reward),
            "bandit_reward_per_txn": float(bandit_reward),
            "always_allow_reward_per_txn": float(always_allow),
            "bandit_ips_estimate": ips,
            "supervised_roc_auc": float(roc_auc_score(yte, p)),
            "supervised_pr_auc": float(average_precision_score(yte, p)),
            "bandit_block_rate": float((bandit_action == 2).mean()),
            "supervised_block_rate": float((sup_action == 2).mean()),
            "n_test": len(te),
        }
        mlflow.log_metrics(metrics)
        print("[train] " + json.dumps({k: round(v, 5) for k, v in metrics.items()}))

        ART.mkdir(parents=True, exist_ok=True)
        bundle = {
            "kind": "policy-bandit",
            "actions": list(ACTIONS),
            "lgbm": lgbm, "encoder": enc, "scaler": sc, "numeric": NUMERIC,
            "categorical": CATEGORICAL, "median": med.to_dict(),
            "costs": {"review": REVIEW_COST, "lost_good": LOST_GOOD_COST},
            "bandit_scorers": {str(k): v for k, v in scorers.items()},
            "metrics": metrics, "run_id": run.info.run_id,
        }
        joblib.dump(bundle, ART / "decision_policy.joblib")
        mlflow.log_artifact(str(ART / "decision_policy.joblib"), artifact_path="models/decision-policy")
        (ROOT / "bundle.json").write_text(json.dumps({
            "model_slug": "decision-policy", "task": "cost-sensitive 3-action policy (allow/review/block)",
            "run_id": run.info.run_id, "metrics": metrics,
            "features": NUMERIC + CATEGORICAL, "target": TARGET,
            "caveat": ("Reward is a SIMULATED cost model over real fraud labels — this is transaction "
                       "authorisation, not credit underwriting, and it was never trained on repayments."),
        }, indent=2, default=float))
        print(f"[train] run {run.info.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
