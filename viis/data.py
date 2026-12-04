"""Read-only SQLite access and the shared invoice-level training dataset."""

import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATABASE_ENV = "VIIS_DB_PATH"
SCHEMA = {
    "vendor_invoice": {
        "VendorNumber", "VendorName", "PONumber", "PODate", "InvoiceDate",
        "PayDate", "Dollars", "Quantity", "Freight",
    },
    "purchases": {
        "VendorNumber", "PONumber", "Brand", "Quantity", "Dollars",
        "ReceivingDate", "PODate",
    },
    "purchase_prices": {"Brand", "VendorNumber"},
    "begin_inventory": {"onHand"},
    "end_inventory": {"onHand"},
}


def database_path(path=None):
    location = path or os.environ.get(DATABASE_ENV)
    if not location:
        raise ValueError(f"Set {DATABASE_ENV} to the path of your SQLite database.")
    path = Path(location).expanduser().resolve()
    if not path.is_file():
        raise ValueError("The configured SQLite database file could not be found.")
    return path


@contextmanager
def open_database(path=None):
    uri = database_path(path).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only = ON")
        yield connection


def validate_schema(connection):
    for table, required in SCHEMA.items():
        columns = {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}
        missing = required - columns
        if missing:
            raise ValueError(f"SQLite schema is missing {table} columns: {', '.join(sorted(missing))}.")


INVOICE_SQL = """
WITH items AS (
    SELECT VendorNumber, PONumber, COUNT(DISTINCT Brand) AS total_brands,
           SUM(Quantity) AS total_item_quantity, SUM(Dollars) AS total_item_dollars,
           AVG(JULIANDAY(ReceivingDate) - JULIANDAY(PODate)) AS avg_receiving_delay
    FROM purchases
    GROUP BY VendorNumber, PONumber
)
SELECT i.VendorNumber, i.VendorName, i.PONumber,
       i.PODate, i.InvoiceDate, i.PayDate, i.Quantity AS invoice_quantity,
       i.Dollars AS invoice_dollars, i.Freight, items.total_brands,
       items.total_item_quantity, items.total_item_dollars, items.avg_receiving_delay
FROM vendor_invoice AS i
LEFT JOIN items USING (VendorNumber, PONumber)
ORDER BY i.InvoiceDate, i.VendorNumber, i.PONumber
"""

FREIGHT_COLUMNS = ["Quantity", "Dollars"]
INVOICE_COLUMNS = [
    "invoice_quantity", "invoice_dollars", "Freight", "total_brands",
    "days_po_to_invoice", "total_item_quantity", "total_item_dollars",
]


def read_portfolio(path):
    with open_database(path) as connection:
        validate_schema(connection)
        invoices = pd.read_sql_query(INVOICE_SQL, connection)
        coverage = {
            "Catalog entries": connection.execute("SELECT COUNT(*) FROM purchase_prices").fetchone()[0],
            "Opening stock units": connection.execute(
                "SELECT COALESCE(SUM(onHand), 0) FROM begin_inventory"
            ).fetchone()[0],
            "Closing stock units": connection.execute(
                "SELECT COALESCE(SUM(onHand), 0) FROM end_inventory"
            ).fetchone()[0],
        }
    for field in ("InvoiceDate", "PODate", "PayDate"):
        invoices[field] = pd.to_datetime(invoices[field], errors="coerce", format="%Y-%m-%d")
    invoices["days_po_to_invoice"] = (invoices["InvoiceDate"] - invoices["PODate"]).dt.days
    invoices["days_to_pay"] = (invoices["PayDate"] - invoices["InvoiceDate"]).dt.days
    for field in [*INVOICE_COLUMNS, "avg_receiving_delay"]:
        invoices[field] = pd.to_numeric(invoices[field], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    return invoices, coverage


def freight_rows(invoices):
    unique = ~invoices.duplicated(subset=["VendorNumber", "PONumber"], keep=False)
    return invoices.loc[
        unique
        & invoices[["VendorNumber", "PONumber", "InvoiceDate"]].notna().all(axis=1)
        & invoices[["invoice_quantity", "invoice_dollars"]].gt(0).all(axis=1)
        & invoices["Freight"].ge(0)
    ].copy()


def training_rows(invoices):
    freight = freight_rows(invoices)
    return freight.loc[
        freight[INVOICE_COLUMNS].ge(0).all(axis=1)
        & freight["avg_receiving_delay"].ge(0)
        & freight["total_brands"].mod(1).eq(0)
        & freight["days_po_to_invoice"].mod(1).eq(0)
    ].copy()
