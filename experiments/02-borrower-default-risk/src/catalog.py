"""Dataset registry for this experiment.

Every dataset this experiment can train on is declared here, never in ad-hoc script
arguments, so the target column, the id column and — most importantly — the columns that
leak the outcome are reviewable in one place.

Rule enforced by `resolve()`: a dataset with `target=None` is *loadable and profilable but not
trainable*. That is deliberate. The shipped Kaggle file for this project has no outcome column,
and silently inventing one is how a "0.98 AUC" model that knows nothing gets deployed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DATA_ROOT = Path(__file__).resolve().parent.parent / "datasets"


class MissingTargetError(RuntimeError):
    """Raised when training is attempted on a dataset with no outcome column."""


@dataclass(frozen=True)
class Dataset:
    key: str
    ref: str                      # kaggle slug, or path relative to DATA_ROOT
    filename: str                 # expected file inside the dataset directory
    id_column: str | None
    target: str | None            # None -> profile only, never train
    positive_label: object = 1
    # Columns known only *after* the outcome is observed. Kept visible so the exclusion is
    # deliberate and reversible instead of accidental (see docs/02-approach-research.md).
    leaky: tuple[str, ...] = ()
    notes: str = ""
    extra_rules: dict = field(default_factory=dict)

    @property
    def local_dir(self) -> Path:
        return DATA_ROOT / self.key

    @property
    def local_path(self) -> Path:
        return self.local_dir / self.filename

    def require_target(self) -> str:
        if not self.target:
            raise MissingTargetError(
                f"dataset '{self.key}' has no target column.\n"
                "It can be profiled and cleaned, but a supervised default classifier cannot be "
                "trained on it. See docs/01-dataset-profile.md for the measured evidence and "
                "pick a label source before training."
            )
        return self.target


DATASETS: dict[str, Dataset] = {
    # The dataset named in the request. No outcome column, no inter-feature signal.
    "customer-transactions": Dataset(
        key="customer-transactions",
        ref="mohammedarfathr/customer-transactions-dataset",
        filename="unclean_customer_data.csv",
        id_column="Customer_ID",
        target=None,
        notes=(
            "10,200 x 6, no label. Feature correlations all |r| <= 0.02 — consistent with "
            "independent random draws per column. Usable for cleaning/EDA, not for supervision."
        ),
    ),
}


def get(key: str) -> Dataset:
    try:
        return DATASETS[key]
    except KeyError as exc:
        raise KeyError(f"unknown dataset '{key}'; known: {sorted(DATASETS)}") from exc


def available() -> list[str]:
    return sorted(DATASETS)


def trainable() -> list[str]:
    return sorted(k for k, d in DATASETS.items() if d.target)
