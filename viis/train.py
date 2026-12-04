"""Train and evaluate a local Version 2 bundle on chronological invoice cohorts."""

import argparse
import hashlib
import json
import os
import tempfile

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier

from viis.data import FREIGHT_COLUMNS, database_path, freight_rows, read_portfolio, training_rows
from viis.predict import BUNDLE, discrepancy_rule, review_policy, risk_features

SEED = 42


def cohorts(frame, *, risk=False):
    dates = frame["InvoiceDate"].sort_values().reset_index(drop=True)
    if dates.nunique() < 4:
        raise ValueError("Training needs at least four distinct invoice dates.")
    cutoffs = [dates.iloc[int(len(dates) * fraction)] for fraction in (0.55, 0.70, 0.85)]
    fit, calibration, validation = [
        frame.loc[mask] for mask in (
            frame["InvoiceDate"].lt(cutoffs[0]),
            frame["InvoiceDate"].ge(cutoffs[0]) & frame["InvoiceDate"].lt(cutoffs[1]),
            frame["InvoiceDate"].ge(cutoffs[1]) & frame["InvoiceDate"].lt(cutoffs[2]),
        )
    ]
    test = frame.loc[frame["InvoiceDate"].ge(cutoffs[2])]
    groups = {"fit": fit, "calibration": calibration, "validation": validation, "test": test}
    for name, rows in groups.items():
        if len(rows) < 2:
            raise ValueError(f"The {name} period has fewer than two eligible invoices.")
        if risk and review_policy(rows).nunique() < 2:
            raise ValueError(f"The {name} period must have both review policy classes.")
    return groups


def classification_metrics(y, scores, decisions, *, probability=False):
    result = {
        "average_precision": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "f1": f1_score(y, decisions, zero_division=0),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y, decisions, labels=[False, True]).ravel().tolist(),
    }
    if probability:
        result["brier_score"] = brier_score_loss(y, scores)
    return result


def train_risk(groups):
    x = {name: risk_features(rows) for name, rows in groups.items()}
    y = {name: review_policy(rows) for name, rows in groups.items()}
    models = {
        "Decision tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=12, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.06, random_state=SEED, n_jobs=2,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=250, depth=5, learning_rate=0.06, random_seed=SEED,
            thread_count=2, verbose=False, allow_writing_files=False,
        ),
    }
    validation_scores = {}
    calibrated = {}
    thresholds = {}
    for name, model in models.items():
        model.fit(x["fit"], y["fit"].astype(int))
        calibrated[name] = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
        calibrated[name].fit(x["calibration"], y["calibration"].astype(int))
        scores = calibrated[name].predict_proba(x["validation"])[:, 1]
        validation_scores[name] = average_precision_score(y["validation"], scores)
        thresholds[name] = float(max(
            np.linspace(0.05, 0.95, 91),
            key=lambda threshold: f1_score(y["validation"], scores >= threshold, zero_division=0),
        ))
    selected = max(validation_scores, key=validation_scores.get)
    rule = discrepancy_rule(groups["test"])
    results = {"Amount discrepancy rule": classification_metrics(y["test"], rule, rule)}
    for name, model in calibrated.items():
        scores = model.predict_proba(x["test"])[:, 1]
        results[name] = classification_metrics(
            y["test"], scores, scores >= thresholds[name], probability=True
        )
        results[name]["validation_average_precision"] = validation_scores[name]
        results[name]["validation_threshold"] = thresholds[name]

    anomaly = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED, n_jobs=2)
    anomaly.fit(x["fit"])
    anomaly_scores = -anomaly.decision_function(x["test"])
    anomaly_results = classification_metrics(y["test"], anomaly_scores, anomaly_scores > 0)
    anomaly_results["flagged"] = int(np.sum(anomaly_scores > 0))
    bundle = {
        "risk": calibrated[selected], "threshold": thresholds[selected], "anomaly": anomaly,
        "background": x["fit"].sample(n=min(24, len(x["fit"])), random_state=SEED),
        "risk_model_name": selected,
    }
    return bundle, {"candidates": results, "selected": selected, "isolation_forest": anomaly_results}


def train_freight(groups):
    x = {
        name: rows.rename(columns={"invoice_quantity": "Quantity", "invoice_dollars": "Dollars"})[
            FREIGHT_COLUMNS
        ]
        for name, rows in groups.items()
    }
    models = {
        "Linear regression": LinearRegression(),
        "Decision tree": DecisionTreeRegressor(max_depth=5, random_state=SEED),
        "Random forest": RandomForestRegressor(max_depth=6, random_state=SEED, n_jobs=2),
    }
    # Freight fitting uses the first two cohorts. Validation selects the estimator.
    fit_x = pd.concat([x["fit"], x["calibration"]])
    fit_y = pd.concat([groups["fit"]["Freight"], groups["calibration"]["Freight"]])
    results = {}
    for name, model in models.items():
        model.fit(fit_x, fit_y)
        validation = model.predict(x["validation"]).clip(min=0)
        predicted = model.predict(x["test"]).clip(min=0)
        y = groups["test"]["Freight"]
        results[name] = {
            "validation_mae": mean_absolute_error(groups["validation"]["Freight"], validation),
            "mae": mean_absolute_error(y, predicted),
            "rmse": root_mean_squared_error(y, predicted),
            "r2": r2_score(y, predicted),
        }
    selected = min(results, key=lambda name: results[name]["validation_mae"])
    return models[selected], {"selected": selected, "candidates": results}


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_bundle(bundle, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        staging = temporary.name
    try:
        joblib.dump(bundle, staging, compress=3)
        os.replace(staging, destination)
    finally:
        if os.path.exists(staging):
            os.unlink(staging)


def train(path=None, destination=BUNDLE):
    source = database_path(path)
    if destination.resolve() == source:
        raise ValueError("The model output must be separate from the original database.")
    before = sha256(source)
    invoices, _ = read_portfolio(source)
    rows = training_rows(invoices)
    groups = cohorts(rows, risk=True)
    freight_groups = cohorts(freight_rows(invoices))
    bundle, risk = train_risk(groups)
    freight, freight_results = train_freight(freight_groups)
    freight_results["rows"] = len(freight_rows(invoices))
    freight_results["test_rows"] = len(freight_groups["test"])
    freight_results["test_start"] = freight_groups["test"]["InvoiceDate"].min().date().isoformat()
    freight_results["test_end"] = freight_groups["test"]["InvoiceDate"].max().date().isoformat()
    if sha256(source) != before:
        raise ValueError("SQLite changed while training. Retry using a stable source.")
    evaluation = {
        "invoices": len(invoices), "excluded": len(invoices) - len(rows),
        "cohorts": {
            name: {
                "rows": len(group), "positives": int(review_policy(group).sum()),
                "start": group["InvoiceDate"].min().date().isoformat(),
                "end": group["InvoiceDate"].max().date().isoformat(),
            }
            for name, group in groups.items()
        },
        "risk": risk, "freight": freight_results,
    }
    bundle.update(version=2, freight=freight, evaluation=evaluation)
    save_bundle(bundle, destination)
    return evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", help="SQLite path, defaults to VIIS_DB_PATH")
    arguments = parser.parse_args()
    print(json.dumps(train(arguments.db), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
