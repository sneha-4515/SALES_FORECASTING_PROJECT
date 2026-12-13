"""Shared feature engineering for sales model training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_FEATURE_COLUMNS = [
    "Store_id",
    "Store_Type",
    "Location_Type",
    "Region_Code",
    "Date",
    "Holiday",
    "Discount",
]
CATEGORICAL_FEATURE_COLUMNS = [
    "Store_id",
    "Store_Type",
    "Location_Type",
    "Region_Code",
    "Discount",
]
NUMERIC_FEATURE_COLUMNS = [
    "Holiday",
    "dow",
    "month",
    "day",
    "doy_sin",
    "doy_cos",
    "month_sin",
    "month_cos",
    "date_num",
]
MODEL_FEATURE_COLUMNS = CATEGORICAL_FEATURE_COLUMNS + NUMERIC_FEATURE_COLUMNS
DATE_ANCHOR = pd.Timestamp("2018-01-01")


def make_model_features(records: pd.DataFrame) -> pd.DataFrame:
    """Convert raw store/date inputs into the model's stable feature schema."""
    missing_columns = sorted(set(RAW_FEATURE_COLUMNS) - set(records.columns))
    if missing_columns:
        raise ValueError(f"Missing required input columns: {', '.join(missing_columns)}")

    features = records.loc[:, RAW_FEATURE_COLUMNS].copy()
    date_values = features["Date"]
    if pd.api.types.is_numeric_dtype(date_values):
        dates = pd.to_datetime(
            date_values, unit="D", origin="1899-12-30", errors="coerce"
        )
    else:
        dates = pd.to_datetime(date_values, errors="coerce")
    if dates.isna().any():
        raise ValueError("Date values must be valid dates or Excel serial dates.")

    features["Store_id"] = features["Store_id"].astype(str)
    for column in ["Store_Type", "Location_Type", "Region_Code", "Discount"]:
        if features[column].isna().any():
            raise ValueError(f"{column} values cannot be missing.")
        features[column] = features[column].astype(str)

    features["Holiday"] = pd.to_numeric(features["Holiday"], errors="raise")
    if features["Holiday"].isna().any():
        raise ValueError("Holiday values cannot be missing.")

    day_of_year = dates.dt.dayofyear
    features["dow"] = dates.dt.dayofweek
    features["month"] = dates.dt.month
    features["day"] = dates.dt.day
    features["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    features["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    features["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
    features["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)
    features["date_num"] = (dates - DATE_ANCHOR).dt.days

    return features.loc[:, MODEL_FEATURE_COLUMNS]
