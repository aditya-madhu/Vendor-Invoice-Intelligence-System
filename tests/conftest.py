from contextlib import closing
from datetime import date, timedelta
import sqlite3

import pytest

from viis.train import train


@pytest.fixture(scope="session")
def database(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "inventory.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("""
            CREATE TABLE vendor_invoice (
                VendorNumber INTEGER, VendorName TEXT, PONumber INTEGER, PODate TEXT,
                InvoiceDate TEXT, PayDate TEXT, Dollars REAL, Quantity INTEGER, Freight REAL
            );
            CREATE TABLE purchases (
                VendorNumber INTEGER, PONumber INTEGER, Brand INTEGER, Quantity INTEGER,
                Dollars REAL, ReceivingDate TEXT, PODate TEXT
            );
            CREATE TABLE purchase_prices (Brand INTEGER, VendorNumber INTEGER);
            CREATE TABLE begin_inventory (onHand INTEGER);
            CREATE TABLE end_inventory (onHand INTEGER);
            INSERT INTO purchase_prices VALUES (1, 1);
            INSERT INTO begin_inventory VALUES (12);
            INSERT INTO end_inventory VALUES (21);
        """)
        for index in range(160):
            vendor = 1 + index % 3
            po = date(2024, 1, 1) + timedelta(days=index)
            invoice = po + timedelta(days=15)
            quantity = 10 + index % 30
            dollars = 100 + index * 4
            freight = 10 + index % 17
            delay = 12 if index % 5 == 0 else 3
            gap = 8 if index % 7 == 0 else 0
            connection.execute(
                "INSERT INTO vendor_invoice VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (vendor, f"Vendor {vendor}", index, str(po), str(invoice),
                 str(invoice + timedelta(days=12)), dollars, quantity, freight),
            )
            connection.execute(
                "INSERT INTO purchases VALUES (?, ?, ?, ?, ?, ?, ?)",
                (vendor, index, index % 8, quantity, dollars - gap, str(po + timedelta(days=delay)), str(po)),
            )
        # Repeating the same PO number under another vendor must never inflate totals.
        connection.execute("INSERT INTO purchases VALUES (99, 1, 1, 99, 999, '2024-01-02', '2024-01-01')")
    return path


@pytest.fixture(scope="session")
def trained(database, tmp_path_factory):
    path = tmp_path_factory.mktemp("trained") / "v2.joblib"
    return path, train(database, path)
