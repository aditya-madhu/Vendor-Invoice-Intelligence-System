from io import BytesIO

import openpyxl
from streamlit.testing.v1 import AppTest

from viis import predict
from viis.data import ROOT, FREIGHT_COLUMNS


def navigate(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    return app


def test_all_streamlit_pages_and_predictions(monkeypatch, database, trained):
    monkeypatch.setenv("VIIS_DB_PATH", str(database))
    load = predict.load_bundle
    monkeypatch.setattr(predict, "load_bundle", lambda: load(trained[0]))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2
    assert len(app.get("download_button")) == 1
    app.multiselect[0].set_value([1]).run()
    assert not app.exception
    assert app.dataframe[0].value["VendorNumber"].tolist() == [1]

    navigate(app, "Freight prediction").button[0].click().run()
    assert not app.exception
    assert [metric.label for metric in app.metric] == [
        "Original freight estimate", "Version 2 freight estimate"
    ]
    assert app.get("download_button")

    navigate(app, "Invoice risk detection").button[0].click().run()
    assert not app.exception
    assert any(metric.label == "Review-policy probability" for metric in app.metric)
    app.button[1].click().run()
    assert not app.exception
    assert app.get("plotly_chart")

    navigate(app, "Batch predictions")
    app.file_uploader[0].upload(
        "invoices.csv",
        b"invoice_quantity,invoice_dollars,Freight,total_brands,days_po_to_invoice,total_item_quantity,total_item_dollars\n10,8200,400,2,3,10,8200",
        "text/csv",
    ).run()
    assert not app.exception
    assert "review_policy_probability" in app.dataframe[0].value
    app.radio(key="batch_prediction").set_value("Freight estimate")
    workbook = openpyxl.Workbook()
    workbook.active.append(FREIGHT_COLUMNS)
    workbook.active.append([10, 8200])
    stream = BytesIO()
    workbook.save(stream)
    app.file_uploader[0].set_value((
        "shipments.xlsx", stream.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )).run()
    assert not app.exception
    assert "v2_freight_estimate" in app.dataframe[0].value
    assert len(app.get("download_button")) == 2


def test_start_without_private_data(monkeypatch):
    monkeypatch.delenv("VIIS_DB_PATH", raising=False)
    monkeypatch.setattr(predict, "load_bundle", lambda: None)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    assert "VIIS_DB_PATH" in app.info[0].value
    navigate(app, "Freight prediction").button[0].click().run()
    assert not app.exception
    assert app.metric[0].label == "Original freight estimate"
    app.number_input[0].set_value(0)
    app.button[0].click().run()
    assert "Invalid input" in app.error[0].value
