"""Flask API for the store-level sales model.

Start locally:   python sales_prediction.py
Production:      gunicorn sales_prediction:app
"""
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from sales_forecasting import CATEGORICAL_FEATURE_COLUMNS, make_model_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "sales_model.pkl"))
metadata = joblib.load(os.path.join(BASE_DIR, "features.pkl"))

# Period the model was trained on (Jan 2018 - May 2019) and tested on (Jun - Jul 2019).
# Dates outside it still get a prediction, but with a warning: tree models cannot extrapolate.
SUPPORTED_START = pd.Timestamp(os.getenv("SUPPORTED_START", "2018-01-01"))
SUPPORTED_END = pd.Timestamp(os.getenv("SUPPORTED_END", "2019-07-31"))

# Allowed values are read from the fitted encoder, so they always match the training data.
_encoder = model.named_steps["preprocessor"].named_transformers_["categorical"]
KNOWN_VALUES = {
    column: {str(value) for value in categories}
    for column, categories in zip(CATEGORICAL_FEATURE_COLUMNS, _encoder.categories_)
}

# Known calendar (holiday and discount flags) for the 61-day test horizon, one row per store-day.
calendar = pd.read_csv(os.path.join(BASE_DIR, "data", "test_calendar.csv"), parse_dates=["Date"])
STORES = (
    calendar.drop_duplicates("Store_id")
    .sort_values("Store_id")[["Store_id", "Store_Type", "Location_Type", "Region_Code"]]
    .to_dict("records")
)

app = Flask(__name__)


class InputError(ValueError):
    """Raised for a bad request payload; returned to the caller as HTTP 400."""


def _normalise_store_id(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InputError("Store_id must be a whole number.")
    if isinstance(value, bool) or not number.is_integer():
        raise InputError("Store_id must be a whole number.")
    return int(number)


def validate_and_build_record(payload):
    required = metadata["required_input_columns"]
    missing = [column for column in required if column not in payload]
    if missing:
        raise InputError(f"Missing required fields: {', '.join(missing)}")

    record = {column: payload[column] for column in required}
    record["Store_id"] = _normalise_store_id(record["Store_id"])

    if record["Holiday"] not in (0, 1, True, False, "0", "1"):
        raise InputError("Holiday must be 0 or 1.")
    record["Holiday"] = int(record["Holiday"])

    for column, allowed in KNOWN_VALUES.items():
        if str(record[column]) not in allowed:
            if len(allowed) <= 10:
                raise InputError(f"{column} must be one of: {', '.join(sorted(allowed))}")
            raise InputError(f"Unknown {column}: {record[column]}")
    return record


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/info")
def api_info():
    return jsonify({
        "message": "Sales forecasting API",
        "model": metadata["selected_model"],
        "holdout_metrics": {k: round(float(v), 4) for k, v in metadata["validation_metrics"].items()},
        "endpoints": {
            "GET /": "interactive demo page",
            "GET /health": "service status",
            "GET /api/stores": "stores with their attributes and the supported date window",
            "GET /api/forecast?store_id=171": "61-day forecast for one store",
            "POST /predict": "predict sales for one store-day",
        },
    })


@app.route("/api/stores")
def api_stores():
    return jsonify({
        "stores": STORES,
        "date_min": str(SUPPORTED_START.date()),
        "date_max": str(SUPPORTED_END.date()),
        "forecast_start": str(calendar["Date"].min().date()),
        "forecast_end": str(calendar["Date"].max().date()),
        "model": metadata["selected_model"],
        "holdout_metrics": {k: round(float(v), 4) for k, v in metadata["validation_metrics"].items()},
    })


@app.route("/api/forecast")
def api_forecast():
    try:
        store_id = _normalise_store_id(request.args.get("store_id"))
    except InputError as error:
        return jsonify({"error": str(error)}), 400
    rows = calendar[calendar["Store_id"] == store_id]
    if rows.empty:
        return jsonify({"error": f"Unknown Store_id: {store_id}"}), 400

    predictions = model.predict(make_model_features(rows))
    days = [
        {
            "Date": date.strftime("%Y-%m-%d"),
            "Holiday": int(holiday),
            "Discount": discount,
            "Predicted_Sales": round(float(value), 2),
        }
        for date, holiday, discount, value in zip(rows["Date"], rows["Holiday"], rows["Discount"], predictions)
    ]
    values = [day["Predicted_Sales"] for day in days]
    best = max(days, key=lambda day: day["Predicted_Sales"])
    return jsonify({
        "store": rows.iloc[0][["Store_id", "Store_Type", "Location_Type", "Region_Code"]].to_dict(),
        "days": days,
        "summary": {
            "total": round(sum(values), 2),
            "daily_average": round(sum(values) / len(values), 2),
            "best_day": best["Date"],
            "best_day_sales": best["Predicted_Sales"],
        },
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": metadata["selected_model"]})


@app.route("/predict", methods=["POST"])
def predict_sales():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object (Content-Type: application/json)."}), 400

    try:
        record = validate_and_build_record(payload)
        features = make_model_features(pd.DataFrame([record]))
        prediction = float(model.predict(features)[0])
    except (InputError, TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400

    response = {"Predicted_Sales": round(prediction, 2)}
    date = pd.to_datetime(record["Date"], errors="coerce")
    if pd.notna(date) and not (SUPPORTED_START <= date <= SUPPORTED_END):
        response["warning"] = (
            f"Date is outside {SUPPORTED_START.date()} to {SUPPORTED_END.date()}, the period the "
            "model was trained and tested on; treat this prediction as unreliable."
        )
    return jsonify(response)


@app.errorhandler(HTTPException)
def handle_http_error(error):
    return jsonify({"error": error.description}), error.code


if __name__ == "__main__":
    app.run(debug=False, port=int(os.getenv("PORT", "5000")))
