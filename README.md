# Vendor Invoice Intelligence System v2.0

A local Streamlit workspace for procurement analytics, freight estimates and invoice review. The overview reads from SQLite and supports filters by date and vendor, interactive Plotly charts, vendor performance metrics and CSV reports. Select Light or Dark in the Streamlit menu under **Settings**.

## Install, train, test and start

Use Python 3.14. From the repository root, pass the path to your existing database. The command uses the active virtual environment or creates a local one, installs the pinned dependencies, checks them, trains both model families, runs the test suite and launches Streamlit on loopback.

```powershell
python scripts/bootstrap.py --db "C:\data\inventory.db" --serve
```

Open the local URL printed by Streamlit. Omit `--serve` for setup, training and testing only. For individual commands in an activated environment, set `VIIS_DB_PATH` to your SQLite file and run:

```sh
python -m pip install -r requirements-dev.txt
python -m viis.train
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1
```

Training also accepts `--db PATH`. The two original training script paths forward to the shared command. Install `requirements-notebooks.txt` to work with the original notebooks.

## Data and application

- SQLite opens with `mode=ro` and `PRAGMA query_only`. The schema check covers `purchases`, `purchase_prices`, `vendor_invoice`, `begin_inventory` and `end_inventory`. Purchase lines are aggregated and joined on vendor and purchase-order IDs. Training checks the database's SHA-256 digest before saving the model bundle.
- The analytics view reports invoice and freight spend, receiving and payment timing, review rates with coverage counts, and catalog and inventory snapshot totals. Vendor downloads follow the active filters.
- Single-entry and batch predictions show the original models alongside trained v2 outputs. The original freight and invoice models work without private data. Training saves a separate local bundle to `artifacts/v2.joblib`. The repository retains the original models and notebooks.
- Batch predictions accept CSV or the first sheet of an Excel `.xlsx` file. Download a template for each predictor. A file can contain up to 10,000 data rows and 10 MB. Invalid rows are reported by one-based data-row number. Predictions and vendor reports export as CSV.
- Invoice review shows a dollar-discrepancy flag, a calibrated policy probability, SHAP probability contributions and a separate Isolation Forest anomaly flag. Anomalies describe unusual inputs relative to the fit data.
- Tests create temporary SQLite and Excel fixtures, train the candidates, verify SHAP additivity and exercise each app page with Streamlit AppTest. GitHub Actions runs the suite on Ubuntu and Windows. Databases, local model bundles, virtual environments and local secrets are ignored by Git.

## Evaluation

The database has no independently verified fraud labels. The classification target is the original review policy: an absolute difference above $5 between item and invoice totals, or a mean receiving time above 10 days. The online rule baseline uses the dollar check available to the scorer. Assess both approaches against independent review outcomes before treating the scores as estimates of fraud or loss.

The ML candidates use invoice value, quantity, freight, brand count, purchase-order-to-invoice days, and engineered freight share, invoice unit cost and quantity discrepancy share. The direct dollar-gap and receiving-delay inputs used to define the target are held out of the ML features. Use item totals and counts from the records available at reconciliation.

Risk uses four consecutive invoice-date cohorts for model fitting, sigmoid calibration, model and threshold selection, and final testing. The validation cohort selects the model by average precision and the review threshold by F1. Freight eligibility uses invoice fields alone. Its first two periods fit the candidates, validation selects by MAE, and the last period evaluates the selected model and alternatives. Freight predictions use a zero floor.

### Verified results on the original SQLite database

The risk pipeline used 4,207 of 5,543 invoices. The remaining 1,336 had no matching purchase lines on the vendor and purchase-order keys. Coverage fell sharply after September, so the risk results apply to invoices that could be reconciled.

| Risk cohort | Invoice dates | Invoices | Policy flags |
| --- | --- | ---: | ---: |
| Fit | 2024-01-04 to 2024-06-13 | 2,305 | 312 |
| Calibration | 2024-06-14 to 2024-07-20 | 634 | 53 |
| Validation | 2024-07-21 to 2024-09-01 | 630 | 77 |
| Test | 2024-09-02 to 2024-12-31 | 638 | 73 |

| Risk approach | Validation AP | Test AP | Test ROC AUC | Test F1 | Test Brier loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amount discrepancy rule | — | 0.114 | 0.500 | 0.000 | — |
| Decision tree (selected) | 0.276 | 0.320 | 0.769 | 0.355 | 0.090 |
| XGBoost | 0.257 | 0.307 | 0.742 | 0.282 | 0.093 |
| CatBoost | 0.257 | 0.339 | 0.736 | 0.285 | 0.091 |
| Isolation Forest | — | 0.146 | 0.562 | 0.087 | — |

The dollar rule flagged zero test invoices. The decision tree selected on validation flagged 130 invoices at a threshold of 0.08, including 36 of the 73 policy positives. Isolation Forest flagged 42 unusual invoices, including 5 policy positives.

Freight training used all 5,543 eligible invoices. The final test covered 833 invoices from 2024-11-15 through 2025-01-10.

| Freight approach | Validation MAE | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Linear regression | $22.28 | $22.64 | $53.95 | 0.996 |
| Decision tree | $25.18 | $39.54 | $216.49 | 0.933 |
| Random forest (selected) | $21.08 | $31.93 | $150.67 | 0.967 |

Random forest had the lowest validation MAE. Linear regression had the lowest MAE in the later test period. The bundle follows the pre-test selection criterion.
