"""Input validation, rule scoring, and inference for the v2 model bundle."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd

from viis.data import FREIGHT_COLUMNS, INVOICE_COLUMNS, ROOT

BUNDLE = ROOT / "artifacts" / "v2.joblib"
MAX_BATCH_ROWS = 10_000
MAX_BATCH_BYTES = 10 * 1024 * 1024
RISK_FEATURES = [
    "invoice_quantity", "invoice_dollars", "Freight", "total_brands",
    "days_po_to_invoice", "freight_share", "invoice_unit_cost", "quantity_gap_share",
]


def validated_inputs(frame, columns):
    frame = pd.DataFrame(frame)
    if frame.empty:
        raise ValueError("Provide at least one input row.")
    if not frame.columns.is_unique:
        raise ValueError("Input column names must be unique.")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}.")
    values = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce").astype(float)
    invalid = ~np.isfinite(values) | (values < 0)
    positive = [field for field in ("Dollars", "Quantity", "invoice_dollars", "invoice_quantity")
                if field in columns]
    invalid.loc[:, positive] |= values[positive].le(0)
    integer = [field for field in ("total_brands", "days_po_to_invoice") if field in columns]
    invalid.loc[:, integer] |= values[integer].mod(1).ne(0)
    if invalid.any(axis=None):
        positions = np.flatnonzero(invalid.any(axis=1).to_numpy()) + 1
        fields = ", ".join(invalid.columns[invalid.any(axis=0)])
        raise ValueError(
            f"Invalid input in data rows {', '.join(map(str, positions[:8]))} ({fields}). "
            "Use finite, nonnegative numbers, positive invoice/shipment amounts and quantities, "
            "and whole numbers for brand counts and days."
        )
    return values


def risk_features(frame):
    features = frame.assign(
        freight_share=frame["Freight"] / frame["invoice_dollars"],
        invoice_unit_cost=frame["invoice_dollars"] / frame["invoice_quantity"],
        quantity_gap_share=(frame["total_item_quantity"] - frame["invoice_quantity"])
        / frame["invoice_quantity"],
    )[RISK_FEATURES]
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Invoice values produce a ratio outside the supported numeric range.")
    return features


def discrepancy_rule(frame):
    return frame["invoice_dollars"].sub(frame["total_item_dollars"]).abs().gt(5)


def review_policy(frame):
    return discrepancy_rule(frame) | frame["avg_receiving_delay"].gt(10)


@lru_cache(maxsize=2)
def _load_bundle(path, revision):
    bundle = joblib.load(path)
    if bundle["version"] != 2:
        raise ValueError("The local model bundle must be trained with Version 2.")
    return bundle


def load_bundle(path=BUNDLE):
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    return _load_bundle(path, (stat.st_mtime_ns, stat.st_size))


def score_risk(frame, bundle=None):
    from inference.predict_invoice_flag import predict_invoice_flag

    inputs = validated_inputs(frame, INVOICE_COLUMNS)
    result = inputs.copy()
    result["amount_rule_flag"] = discrepancy_rule(inputs)
    result["legacy_flag"] = predict_invoice_flag(inputs)["Predicted_Invoice_Flag"]
    if bundle is not None:
        features = risk_features(inputs)
        probability = bundle["risk"].predict_proba(features)[:, 1]
        result["review_policy_probability"] = probability
        result["ml_review_flag"] = probability >= bundle["threshold"]
        result["anomaly_score"] = -bundle["anomaly"].decision_function(features)
        result["anomaly_flag"] = result["anomaly_score"].gt(0)
    return result


def score_freight(frame, bundle=None):
    from inference.predict_freight import predict_freight_cost

    inputs = validated_inputs(frame, FREIGHT_COLUMNS)
    result = predict_freight_cost(inputs)
    if bundle is not None:
        result["v2_freight_estimate"] = bundle["freight"].predict(inputs).clip(min=0)
    return result


def explain_risk(frame, bundle):
    import shap

    features = risk_features(validated_inputs(frame, INVOICE_COLUMNS))

    def probability(values):
        return bundle["risk"].predict_proba(pd.DataFrame(values, columns=RISK_FEATURES))[:, 1]

    explanation = shap.Explainer(
        probability, bundle["background"].to_numpy(), algorithm="exact"
    )(features.to_numpy(), silent=True)
    return float(explanation.base_values[0]), pd.Series(
        explanation.values[0], index=RISK_FEATURES, name="Probability contribution"
    )


def read_batch(file, filename):
    payload = file.read(MAX_BATCH_BYTES + 1)
    if len(payload) > MAX_BATCH_BYTES:
        raise ValueError("The upload exceeds 10 MB.")
    suffix = Path(filename).suffix.lower()
    if suffix == ".xlsx":
        reader = pd.read_excel
    elif suffix == ".csv":
        reader = pd.read_csv
    else:
        raise ValueError("Upload a CSV or an Excel .xlsx file.")
    try:
        header = reader(BytesIO(payload), header=None, nrows=1, keep_default_na=False)
        if header.empty or header.iloc[0].duplicated().any() or header.iloc[0].eq("").any():
            raise ValueError("The first row must contain unique, nonempty column names.")
        frame = reader(BytesIO(payload), nrows=MAX_BATCH_ROWS + 1)
    except (OSError, TypeError, ValueError, KeyError, BadZipFile, ParseError) as exc:
        raise ValueError(f"Could not read the upload. {exc}") from exc
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError(f"Use at most {MAX_BATCH_ROWS:,} data rows per upload.")
    return frame
