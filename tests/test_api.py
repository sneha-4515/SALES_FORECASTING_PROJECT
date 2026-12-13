"""API tests. Run from the repository root:  python -m pytest -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sales_prediction import app  # noqa: E402

VALID = {
    "Store_id": 171,
    "Store_Type": "S4",
    "Location_Type": "L2",
    "Region_Code": "R3",
    "Date": "2019-06-01",
    "Holiday": 0,
    "Discount": "No",
}


@pytest.fixture()
def client():
    return app.test_client()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_valid_prediction(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.get_json()
    assert body["Predicted_Sales"] > 0
    assert "warning" not in body


def test_discount_changes_prediction(client):
    plain = client.post("/predict", json=VALID).get_json()["Predicted_Sales"]
    promo = client.post("/predict", json={**VALID, "Discount": "Yes"}).get_json()["Predicted_Sales"]
    assert plain != promo


def test_store_id_as_string_or_float_is_accepted(client):
    expected = client.post("/predict", json=VALID).get_json()["Predicted_Sales"]
    for store_id in ("171", 171.0):
        response = client.post("/predict", json={**VALID, "Store_id": store_id})
        assert response.get_json()["Predicted_Sales"] == expected


@pytest.mark.parametrize("field", list(VALID))
def test_missing_field_is_rejected(client, field):
    body = {k: v for k, v in VALID.items() if k != field}
    response = client.post("/predict", json=body)
    assert response.status_code == 400
    assert field in response.get_json()["error"]


@pytest.mark.parametrize("override", [
    {"Store_id": 99999},
    {"Store_id": "abc"},
    {"Store_id": 1.5},
    {"Store_Type": "S9"},
    {"Location_Type": "L9"},
    {"Region_Code": "R9"},
    {"Discount": "maybe"},
    {"Holiday": 5},
    {"Date": "not-a-date"},
])
def test_bad_values_are_rejected(client, override):
    response = client.post("/predict", json={**VALID, **override})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_non_object_and_non_json_bodies(client):
    assert client.post("/predict", json=[VALID]).status_code == 400
    response = client.post("/predict", data="not json", content_type="text/plain")
    assert response.status_code == 400
    assert response.is_json
    response = client.post("/predict", data="{bad", content_type="application/json")
    assert response.status_code == 400
    assert response.is_json


def test_out_of_range_date_returns_warning(client):
    for date in ("2025-01-01", "2010-01-01"):
        response = client.post("/predict", json={**VALID, "Date": date})
        assert response.status_code == 200
        assert "warning" in response.get_json()


def test_unknown_route_returns_json(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.is_json


def test_home_page_is_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.content_type
    assert b"Store Sales Forecaster" in response.data


def test_api_info(client):
    body = client.get("/api/info").get_json()
    assert body["model"] == "Extra Trees"
    assert "R2" in body["holdout_metrics"]


def test_api_stores(client):
    body = client.get("/api/stores").get_json()
    assert len(body["stores"]) == 365
    assert {"Store_id", "Store_Type", "Location_Type", "Region_Code"} <= set(body["stores"][0])
    assert body["date_min"] == "2018-01-01" and body["date_max"] == "2019-07-31"


def test_forecast_for_a_store(client):
    body = client.get("/api/forecast?store_id=171").get_json()
    assert len(body["days"]) == 61
    assert body["days"][0]["Date"] == "2019-06-01"
    assert all(day["Predicted_Sales"] > 0 for day in body["days"])
    assert body["summary"]["total"] > 0


def test_forecast_matches_predict_endpoint(client):
    day = client.get("/api/forecast?store_id=171").get_json()["days"][0]
    store = client.get("/api/stores").get_json()["stores"]
    attrs = next(s for s in store if s["Store_id"] == 171)
    single = client.post("/predict", json={**attrs, "Date": day["Date"], "Holiday": day["Holiday"],
                                           "Discount": day["Discount"]}).get_json()
    assert single["Predicted_Sales"] == day["Predicted_Sales"]


@pytest.mark.parametrize("query", ["", "?store_id=abc", "?store_id=99999"])
def test_forecast_rejects_bad_store(client, query):
    response = client.get("/api/forecast" + query)
    assert response.status_code == 400
    assert "error" in response.get_json()
