"""Preprocessing: one fitted ColumnTransformer, shared by both models and shipped inside the
model artifact.

Why a single object rather than per-model transforms: serving must apply the exact
impute -> scale -> encode the training run used. Re-implementing the transform in the
predictor is how silent drift appears — the endpoint keeps answering, just with slightly
wrong inputs and no error to notice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Money-like columns are right-skewed; log1p compresses the tail so a linear model is not
# dominated by the top 1%. Trees are indifferent, but using one transform keeps the two
# models comparable on identical inputs.
SKEWED_HINTS = ("income", "amount", "balance", "limit", "debt", "loan")


def split_columns(df: pd.DataFrame, target: str, drop: list[str]) -> tuple[list[str], list[str]]:
    """Feature columns = everything except the target and the explicit drop list."""
    features = [c for c in df.columns if c != target and c not in set(drop)]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str],
                       skew_log: dict[str, bool] | None = None) -> ColumnTransformer:
    skew_log = skew_log or {}
    num_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    log_cols = [c for c in numeric if skew_log.get(c)]
    if log_cols:
        num_steps.append(("log1p", _Log1P(log_cols)))
    num_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(num_steps)

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric:
        transformers.append(("num", numeric_pipe, numeric))
    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                          min_frequency=0.01)),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


class _Log1P:
    """Shift a column to be non-negative, then log1p. Fitted shift is kept for reuse."""

    def __init__(self, columns: list[str]):
        self.columns = list(columns)
        self.shift_: dict[str, float] = {}

    def fit(self, X, y=None):
        for i, col in enumerate(self.columns):
            values = np.asarray(X)[:, i] if not isinstance(X, pd.DataFrame) else X[col].to_numpy()
            values = values.astype(float)
            finite = values[np.isfinite(values)]
            low = finite.min() if finite.size else 0.0
            self.shift_[col] = float(max(0.0, -low) + 1e-6)
        return self

    def transform(self, X):
        out = np.asarray(X, dtype=float).copy()
        for i, col in enumerate(self.columns):
            shift = self.shift_.get(col, 0.0)
            out[:, i] = np.log1p(np.clip(out[:, i] + shift, 0, None))
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns, dtype=object)
