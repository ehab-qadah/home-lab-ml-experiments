"""The Berka graph and its predictive query — one definition, used by every runner.

The eight tables and eight edges mirror NVIDIA's reference script
(``examples/kumo-example-notebooks/kumo-engine/fsi/sdk-code-examples/local_kumo_engine_financial_loan_risk.py``)
so the POC is measuring Kumo Engine, not a graph we hand-tuned to look good. The only
change is that the label expression is written the way this POC states it in prose:
default = STATUS in {B, D}, so the positive class is the *complement* of the example's
"good loan" query.
"""
from __future__ import annotations

from pathlib import Path

from kumo.engine import Edge, FileConnector, Graph, PredictiveQuery, Table

# Table -> primary key. DISTRICT gets its numeric codes cast to float below.
PRIMARY_KEYS = {
    "ACCOUNT": "ACCOUNT_ID",
    "CARD": "CARD_ID",
    "CLIENT": "CLIENT_ID",
    "DISP": "DISP_ID",
    "DISTRICT": "DISTRICT_ID",
    "LOAN": "LOAN_ID",
    "ORDERS": "ORDER_ID",
    "TRANS": "TRANS_ID",
}

# (src_table, foreign key, dst_table)
EDGES = [
    ("ACCOUNT", "DISTRICT_ID", "DISTRICT"),
    ("CLIENT", "DISTRICT_ID", "DISTRICT"),
    ("DISP", "ACCOUNT_ID", "ACCOUNT"),
    ("DISP", "CLIENT_ID", "CLIENT"),
    ("CARD", "DISP_ID", "DISP"),
    ("LOAN", "ACCOUNT_ID", "ACCOUNT"),
    ("ORDERS", "ACCOUNT_ID", "ACCOUNT"),
    ("TRANS", "ACCOUNT_ID", "ACCOUNT"),
]

# STATUS A=f finished ok, C=running ok; B=finished unpaid, D=running in debt.
DEFAULT_STATUSES = ("B", "D")

QUERY = (
    "PREDICT (LOAN.STATUS = 'B') OR (LOAN.STATUS = 'D') "
    "FOR EACH LOAN.LOAN_ID"
)

DISTRICT_NUMERIC = ["A4", "A5", "A6", "A7", "A8", "A9", "A11", "A14", "A16"]


def build(parquet_dir: Path) -> tuple[Graph, PredictiveQuery]:
    source = FileConnector(root_dir=str(parquet_dir))
    tables = {
        name: Table.from_source_table(source[name], primary_key=key)
        for name, key in PRIMARY_KEYS.items()
    }

    # District A-columns are ordinals (region codes), not quantities: float keeps the
    # model from treating them as 100k-way categories. Column names come from the
    # connector handle — a kumo Table exposes no ``.columns``.
    from kumoapi.typing import Dtype

    district_columns = {column.name for column in source["DISTRICT"].columns}
    for column in DISTRICT_NUMERIC:
        if column in district_columns:
            tables["DISTRICT"] = tables["DISTRICT"].with_column(column, dtype=Dtype.float)

    graph = Graph(tables, [Edge(*edge) for edge in EDGES])
    query = PredictiveQuery(graph, QUERY)
    return graph, query
