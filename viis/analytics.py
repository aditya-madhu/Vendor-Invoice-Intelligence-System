"""Portfolio summaries and CSV reports used by the Streamlit dashboard."""

import pandas as pd

from viis.predict import review_policy


def portfolio_rows(invoices):
    required_for_review = ["invoice_dollars", "total_item_dollars", "avg_receiving_delay"]
    valid = invoices[required_for_review].ge(0).all(axis=1)
    rows = invoices.assign(review_required=review_policy(invoices).where(valid))
    rows["days_to_pay"] = rows["days_to_pay"].where(rows["days_to_pay"].ge(0))
    return rows


def vendor_summary(rows):
    report = rows.groupby("VendorNumber", dropna=False).agg(
        vendor=("VendorName", "first"),
        invoice_count=("PONumber", "size"),
        invoice_spend=("invoice_dollars", "sum"),
        freight_spend=("Freight", "sum"),
        median_days_to_pay=("days_to_pay", "median"),
        median_receiving_days=("avg_receiving_delay", "median"),
        review_coverage=("review_required", "count"),
        review_rate=("review_required", "mean"),
    ).reset_index()
    report["freight_share"] = report["freight_spend"].div(report["invoice_spend"].where(
        report["invoice_spend"].gt(0)
    ))
    report["review_rate"] = pd.to_numeric(report["review_rate"], errors="coerce")
    return report.sort_values("invoice_spend", ascending=False)


def csv_report(frame):
    # Prevent spreadsheet applications from interpreting text cells as formulas.
    safe = frame.copy()
    for column in safe.select_dtypes(include=["object", "string"]):
        safe[column] = safe[column].map(
            lambda value: "'" + value
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
            else value
        )
    return safe.to_csv(index=False).encode("utf-8-sig")
