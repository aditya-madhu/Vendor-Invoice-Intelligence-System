import sqlite3
from io import BytesIO

import pandas as pd
import plotly.express as px
import streamlit as st

from viis.analytics import csv_report, portfolio_rows, vendor_summary
from viis.data import FREIGHT_COLUMNS, INVOICE_COLUMNS, database_path, read_portfolio
from viis.predict import explain_risk, load_bundle, read_batch, score_freight, score_risk

st.set_page_config(page_title="Vendor Invoice Intelligence", page_icon="📦", layout="wide")
st.html("""
<style>
.block-container { max-width: 1360px; padding-top: 2.4rem; }
h1 { letter-spacing: -.035em; }
[data-testid="stMetric"] {
    border: 1px solid var(--border-color);
    border-radius: .8rem;
    padding: .9rem 1rem;
    background: var(--secondary-background-color);
}
</style>
""")


@st.cache_data(max_entries=2, show_spinner="Reading the procurement database…")
def cached_portfolio(path, revision):
    invoices, coverage = read_portfolio(path)
    return portfolio_rows(invoices), coverage


def download(frame, filename, label):
    st.download_button(label, csv_report(frame), filename, "text/csv", on_click="ignore")


def portfolio():
    st.title("Procurement overview")
    st.caption("Track invoice spend, freight costs and vendor review activity.")
    try:
        path = database_path()
        stat = path.stat()
        invoices, coverage = cached_portfolio(path, (stat.st_mtime_ns, stat.st_size))
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.info(str(exc))
        return
    dated = invoices.dropna(subset=["InvoiceDate"])
    if dated.empty:
        st.info("The database has no invoices with a valid invoice date.")
        return
    start = dated["InvoiceDate"].min().date()
    end = dated["InvoiceDate"].max().date()
    timing, vendors = st.columns([1, 2])
    period = timing.date_input("Invoice date range", (start, end), min_value=start, max_value=end)
    names = (
        dated.dropna(subset=["VendorNumber"])
        .drop_duplicates("VendorNumber").set_index("VendorNumber")["VendorName"].to_dict()
    )
    selected = vendors.multiselect(
        "Vendors", sorted(names), format_func=lambda number: f"{names[number]} · {number}",
        placeholder="All vendors",
    )
    if len(period) != 2:
        st.info("Select a start and an end date.")
        return
    rows = dated.loc[dated["InvoiceDate"].between(*map(pd.Timestamp, period))]
    if selected:
        rows = rows.loc[rows["VendorNumber"].isin(selected)]
    if rows.empty:
        st.info("No invoices match these filters.")
        return

    known = rows["review_required"].dropna()
    cards = st.columns(4)
    cards[0].metric("Invoice spend", f"${rows['invoice_dollars'].sum():,.0f}")
    cards[1].metric("Freight spend", f"${rows['Freight'].sum():,.0f}")
    cards[2].metric("Invoices", f"{len(rows):,}")
    cards[3].metric("Review policy flags", f"{int(known.sum()):,} / {len(known):,}")
    st.caption("Review policy uses an amount difference above $5 or a mean receiving time above 10 days.")

    timeline = rows.resample("MS", on="InvoiceDate")[["invoice_dollars", "Freight"]].sum()
    timeline = timeline.rename(columns={"invoice_dollars": "Invoice spend", "Freight": "Freight"})
    report = vendor_summary(rows)
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Monthly spend")
        chart = px.line(
            timeline, markers=True,
            labels={"InvoiceDate": "Month", "value": "Amount ($)", "variable": "Measure"},
        )
        chart.update_layout(legend_title_text=None)
        st.plotly_chart(chart, width="stretch")
    with right:
        st.subheader("Top vendors by invoice spend")
        top = report.head(10).iloc[::-1].assign(
            Vendor=lambda frame: frame["vendor"].fillna("Unknown").astype(str)
            + " · " + frame["VendorNumber"].astype(str)
        )
        chart = px.bar(
            top, x="invoice_spend", y="Vendor", orientation="h",
            labels={"invoice_spend": "Invoice spend ($)", "Vendor": ""},
            hover_data=["invoice_count", "freight_spend"],
        )
        st.plotly_chart(chart, width="stretch")

    st.subheader("Vendor performance")
    st.dataframe(
        report, hide_index=True, width="stretch",
        column_config={
            "VendorNumber": st.column_config.NumberColumn("Vendor ID", format="%d"),
            "invoice_spend": st.column_config.NumberColumn("Invoice spend", format="dollar"),
            "freight_spend": st.column_config.NumberColumn("Freight spend", format="dollar"),
            "freight_share": st.column_config.NumberColumn("Freight share", format="percent"),
            "review_rate": st.column_config.NumberColumn("Review rate", format="percent"),
            "review_coverage": st.column_config.NumberColumn("Invoices evaluated"),
        },
    )
    download(report, "vendor-performance.csv", "Download vendor performance")
    with st.expander("Catalog and inventory snapshots"):
        st.caption("These database totals cover the complete catalog and inventory snapshots.")
        for card, (label, value) in zip(st.columns(3), coverage.items()):
            card.metric(label, f"{value:,}")


def active_bundle():
    try:
        bundle = load_bundle()
    except (OSError, EOFError, ValueError, TypeError, KeyError, ImportError) as exc:
        st.warning(f"Could not load the local v2 model. {exc}")
        return None
    if bundle is None:
        st.caption("Run local training to enable the v2 model results.")
    return bundle


def freight_page():
    st.title("Freight cost prediction")
    st.caption("Estimate freight costs from shipment value and quantity.")
    bundle = active_bundle()
    with st.form("freight"):
        left, right = st.columns(2)
        dollars = left.number_input("Shipment value ($)", min_value=0.0, value=8200.0)
        quantity = right.number_input("Shipment quantity", min_value=0.0, value=10.0)
        submitted = st.form_submit_button("Predict freight cost", type="primary")
    if submitted:
        try:
            result = score_freight({"Dollars": [dollars], "Quantity": [quantity]}, bundle)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
            return
        row = result.iloc[0]
        columns = st.columns(2)
        columns[0].metric("Original freight estimate", f"${row['Predicted_Freight_Cost']:,.2f}")
        if bundle:
            columns[1].metric("Version 2 freight estimate", f"${row['v2_freight_estimate']:,.2f}")
        download(result, "freight-estimate.csv", "Download freight estimate")


INVOICE_FIELDS = {
    "invoice_quantity": ("Invoice quantity", 10.0),
    "invoice_dollars": ("Invoice amount ($)", 8200.0),
    "Freight": ("Freight cost ($)", 400.0),
    "total_brands": ("Total brands", 2),
    "days_po_to_invoice": ("Days from PO to invoice", 3),
    "total_item_quantity": ("Total item quantity", 10.0),
    "total_item_dollars": ("Total item amount ($)", 8200.0),
}


def invoice_page():
    st.title("Invoice risk detection")
    st.caption("Compare the discrepancy rule, original classifier and Version 2 review score.")
    bundle = active_bundle()
    with st.form("invoice"):
        columns = st.columns(2)
        values = {}
        for index, (field, (label, default)) in enumerate(INVOICE_FIELDS.items()):
            values[field] = [columns[index % 2].number_input(label, min_value=type(default)(0), value=default)]
        submitted = st.form_submit_button("Review invoice", type="primary")
    if submitted:
        st.session_state["invoice_inputs"] = values
    inputs = st.session_state.get("invoice_inputs")
    if inputs is not None:
        try:
            result = score_risk(inputs, bundle)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
            return
    else:
        return
    row = result.iloc[0]
    cards = st.columns(4 if "review_policy_probability" in row else 2)
    cards[0].metric("Amount discrepancy", "Review" if row["amount_rule_flag"] else "Within $5")
    cards[1].metric("Original classifier", str(row["legacy_flag"]))
    if "review_policy_probability" in row:
        cards[2].metric(
            "Review-policy probability", f"{row['review_policy_probability']:.1%}",
            "Review" if row["ml_review_flag"] else "Below threshold", delta_color="off",
        )
        cards[3].metric("Anomaly", "Unusual" if row["anomaly_flag"] else "Typical")
        st.caption("Probabilities measure agreement with the historical review policy. Anomaly scores reflect unusual input patterns.")
        if bundle and st.button("Explain probability"):
            with st.spinner("Computing SHAP contributions…"):
                base, contributions = explain_risk(result, bundle)
            st.caption(f"{bundle['risk_model_name']} calibrated baseline {base:.1%}")
            plot = contributions.sort_values().mul(100).reset_index()
            plot.columns = ["Feature", "Contribution (pp)"]
            st.plotly_chart(
                px.bar(plot, x="Contribution (pp)", y="Feature", orientation="h"),
                width="stretch",
            )
    download(result, "invoice-review.csv", "Download invoice review")


def batch_page():
    st.title("Batch predictions")
    st.caption("Upload a CSV or the first worksheet of an Excel .xlsx file. Up to 10,000 rows.")
    bundle = active_bundle()
    mode = st.radio(
        "Prediction", ["Invoice review", "Freight estimate"], horizontal=True, key="batch_prediction"
    )
    columns, scorer = (INVOICE_COLUMNS, score_risk) if mode == "Invoice review" else (
        FREIGHT_COLUMNS, score_freight
    )
    download(pd.DataFrame(columns=columns), "prediction-template.csv", "Download CSV template")
    file = st.file_uploader("Prediction file", type=["csv", "xlsx"])
    if file is None:
        return
    try:
        result = scorer(read_batch(BytesIO(file.getvalue()), file.name), bundle)
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return
    st.success(f"Processed {len(result):,} rows in upload order.")
    st.dataframe(result, hide_index=True, width="stretch")
    download(result, "batch-predictions.csv", "Download batch results")


PAGES = {
    "Overview": portfolio,
    "Freight prediction": freight_page,
    "Invoice risk detection": invoice_page,
    "Batch predictions": batch_page,
}

with st.sidebar:
    st.markdown("### Vendor Invoice Intelligence")
    st.caption("Version 2.0")
    page = st.radio("Workspace", PAGES)
    st.caption("Choose Light or Dark in the app menu under Settings.")

PAGES[page]()
