from io import BytesIO
import sqlite3

import openpyxl
import pandas as pd
import pytest

from viis.analytics import csv_report, portfolio_rows, vendor_summary
from viis.data import FREIGHT_COLUMNS, INVOICE_COLUMNS, open_database, read_portfolio, training_rows
from viis.predict import discrepancy_rule, explain_risk, load_bundle, read_batch, score_freight, score_risk
from viis.train import sha256, train


def test_database_is_read_only_and_join_respects_vendor(database):
    original_hash = sha256(database)
    with open_database(database) as connection:
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM vendor_invoice")
    rows, totals = read_portfolio(database)
    assert sha256(database) == original_hash
    assert len(training_rows(rows)) == 160
    assert rows.loc[rows["PONumber"].eq(1), "total_item_dollars"].item() == 104
    assert totals["Closing stock units"] == 21
    with pytest.raises(ValueError, match="separate"):
        train(database, database)


def test_schema_error(database, tmp_path):
    bad = tmp_path / "wrong.sqlite"
    sqlite3.connect(bad).close()
    with pytest.raises(ValueError, match="vendor_invoice"):
        read_portfolio(bad)


def test_chronological_comparison_and_explanation(database, trained):
    path, report = trained
    periods = list(report["cohorts"].values())
    assert sum(group["rows"] for group in periods) == 160
    assert all(older["end"] < newer["start"] for older, newer in zip(periods, periods[1:]))
    candidates = report["risk"]["candidates"]
    assert set(candidates) == {"Decision tree", "CatBoost", "XGBoost", "Amount discrepancy rule"}
    assert report["risk"]["selected"] == max(
        ("Decision tree", "XGBoost", "CatBoost"),
        key=lambda name: candidates[name]["validation_average_precision"],
    )
    bundle = load_bundle(path)
    rows, _ = read_portfolio(database)
    row = rows[INVOICE_COLUMNS].iloc[[20]]
    score = score_risk(row, bundle).iloc[0]
    base, contributions = explain_risk(row, bundle)
    assert base + contributions.sum() == pytest.approx(score["review_policy_probability"])
    assert 0 <= score["review_policy_probability"] <= 1
    assert bool(score["anomaly_flag"]) == (score["anomaly_score"] > 0)


def test_reports_use_covered_invoices_and_safe_spreadsheet_text(database):
    rows, _ = read_portfolio(database)
    rows.loc[rows.index[0], "total_item_dollars"] = float("nan")
    report = vendor_summary(portfolio_rows(rows))
    assert report["invoice_count"].sum() == 160
    assert report["review_coverage"].sum() == 159
    assert b"'=1+1" in csv_report(pd.DataFrame({"vendor": ["=1+1"]}))


@pytest.mark.parametrize("filename", ["batch.csv", "batch.xlsx"])
def test_batch_formats_and_freight_predictions(filename, trained):
    source = BytesIO()
    if filename.endswith(".xlsx"):
        workbook = openpyxl.Workbook()
        workbook.active.append(FREIGHT_COLUMNS)
        workbook.active.append([10, 8200])
        workbook.active.append([20, 6400])
        workbook.save(source)
        source.seek(0)
    else:
        source = BytesIO(b"Quantity,Dollars\n10,8200\n20,6400\n")
    predictions = score_freight(read_batch(source, filename), load_bundle(trained[0]))
    assert list(predictions["Quantity"]) == [10, 20]
    assert predictions["v2_freight_estimate"].ge(0).all()
    assert predictions["Predicted_Freight_Cost"].notna().all()


@pytest.mark.parametrize("bad", ["NaN", "inf", "0", "-1", "missing"])
def test_input_rejection(bad):
    with pytest.raises(ValueError, match="Invalid input in data rows 2"):
        score_freight({"Quantity": [1, bad], "Dollars": [40, 40]})


def test_reject_duplicate_batch_headers():
    with pytest.raises(ValueError, match="unique"):
        read_batch(BytesIO(b"Quantity,Quantity,Dollars\n1,2,3"), "bad.csv")


def test_rule_threshold_is_strict():
    values = pd.DataFrame({"invoice_dollars": [105, 106], "total_item_dollars": [100, 100]})
    assert discrepancy_rule(values).tolist() == [False, True]
