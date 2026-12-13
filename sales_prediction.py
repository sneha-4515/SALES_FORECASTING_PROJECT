"""Flask API for the store-level sales model.

Start locally:   python sales_prediction.py
Production:      gunicorn sales_prediction:app
"""
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request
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
def index():
    return jsonify({
        "message": "Sales forecasting API",
        "model": metadata["selected_model"],
        "holdout_metrics": {k: round(float(v), 4) for k, v in metadata["validation_metrics"].items()},
        "endpoints": {"GET /health": "service status", "POST /predict": "predict sales for one store-day"},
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
