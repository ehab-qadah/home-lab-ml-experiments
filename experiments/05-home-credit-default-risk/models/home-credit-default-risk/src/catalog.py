"""Dataset registry for this experiment.

Home Credit Default Risk is a **competition with nine tables**, not one CSV: the application table
carries the label and the other eight are histories keyed by `SK_ID_CURR` / `SK_ID_BUREAU` /
`SK_ID_PREV`. So a dataset here is a *set* of files, and the target lives in exactly one of them.

Rule enforced by `require_target()`: a dataset declared with `target=None` is loadable and
profilable but not trainable. Silently inventing an outcome column is how a "0.98 AUC" model that
knows nothing gets deployed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[3] / "datasets"

# The nine files the competition ships. Order matters only for reading: application first, because
# every other table is a history that must be aggregated onto its rows.
FILES = (
    "application_train.csv",      # 307,511 rows — carries TARGET
    "application_test.csv",       # 48,744 rows — submission set, no TARGET
    "bureau.csv",                 # one row per prior credit at another institution
    "bureau_balance.csv",         # monthly status of each bureau credit
    "previous_application.csv",   # prior Home Credit applications
    "POS_CASH_balance.csv",       # monthly POS / cash loan snapshots
    "installments_payments.csv",  # installment repayment history
    "credit_card_balance.csv",    # monthly credit-card snapshots
    "sample_submission.csv",
    "HomeCredit_columns_description.csv",
)


class MissingTargetError(RuntimeError):
    """Raised when training is attempted on a dataset with no outcome column."""


@dataclass(frozen=True)
class Dataset:
    key: str
    ref: str                      # kaggle slug; a competition is bare, a dataset is owner/name
    source: str                   # "competition" | "dataset"
    filename: str                 # the table that carries the rows to train on
    id_column: str | None
    target: str | None            # None -> profile only, never train
    files: tuple[str, ...] = FILES
    positive_label: object = 1
    # Columns known only *after* the outcome is observed. Home Credit's application table is
    # captured at application time, so nothing here leaks by construction; the field stays because
    # feature aggregation can invent one (e.g. "days since last payment" measured at snapshot).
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
    "home-credit": Dataset(
        key="home-credit",
        ref="home-credit-default-risk",
        source="competition",
        filename="application_train.csv",
        id_column="SK_ID_CURR",
        target="TARGET",       # 1 = payment difficulties on the first installments of the loan
        notes=(
            "2.6 GB across 9 tables. application_train is 307,511 x 122 with TARGET at ~8.07% "
            "positive. Eight history tables keyed on SK_ID_CURR / SK_ID_BUREAU / SK_ID_PREV. "
            "DAYS_EMPLOYED=365243 is a sentinel for 'not employed', not a thousand years."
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
