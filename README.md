# Store-level Sales Forecasting

An end-to-end sales prediction project built on a daily store panel (365 stores, Jan 2018 – Jul 2019). The notebook validates the data, compares models on a **chronological holdout**, refits the best one on all labelled rows, and saves the artifacts served by a Flask API.

**Live demo:** https://sales-forecasting-api-izcc.onrender.com  ·  **Model:** Extra Trees  ·  **Stack:** Python, pandas, scikit-learn, Flask, gunicorn

## Results

Final 61 labelled days (1 Apr – 31 May 2019) held out, mirroring the 61-day test horizon. Metrics use the original, un-clipped sales values.

| Model | MAE | RMSE | R² | WAPE |
|---|---:|---:|---:|---:|
| Store + weekday median (baseline) | 10,833.13 | 15,940.46 | 0.4353 | 23.85% |
| HistGradientBoosting | 10,547.30 | 15,345.51 | 0.4767 | 23.22% |
| **Extra Trees (selected)** | **9,674.33** | **14,452.33** | **0.5358** | **21.29%** |

The selected model beats the naive baseline by about 10 points of MAE-based error (WAPE 21.3% vs 23.9%) and lifts R² from 0.44 to 0.54. This is a single backtest, not a guarantee of future performance.

## Project structure

```
├── Sales_Forecasting.ipynb   # data checks, EDA, holdout comparison, final fit, artifact export
├── sales_forecasting.py      # shared feature engineering (used by notebook AND API)
├── sales_prediction.py       # Flask app: demo page + JSON API
├── templates/index.html      # interactive demo page (form + 61-day forecast chart)
├── sales_model.pkl           # fitted preprocessing + Extra Trees pipeline
├── features.pkl              # input schema + holdout metrics metadata
├── data/                     # TRAIN.xlsx, TEST_FINAL.xlsx, test_calendar.csv
├── scripts/make_test_calendar.py  # builds data/test_calendar.csv from TEST_FINAL.xlsx
├── tests/test_api.py         # API tests (pytest)
├── requirements.txt          # runtime dependencies (used for deployment)
├── requirements-dev.txt      # + notebook and test dependencies
├── Procfile, render.yaml     # deployment config
└── .python-version           # Python 3.12
```

## Data

- `data/TRAIN.xlsx` — 188,340 labelled store-day rows, 1 Jan 2018 – 31 May 2019.
- `data/TEST_FINAL.xlsx` — 22,265 unlabelled rows, 1 Jun – 31 Jul 2019.

Each date has one row per store. `Sales` is the target. `#Order` exists only in training data, so it is **excluded** to avoid training-serving skew, and the row `ID` is excluded as an identifier. No clipping or imputation is applied to the target.

## Approach

- **Features:** store ID and store attributes (type, location type, region) as categories, discount and holiday flags, and calendar features (day of week, month, day of month, cyclical day-of-year and month encodings, days since 2018-01-01). The same function builds features in the notebook and the API.
- **Validation:** chronological split, never a random one; the holdout is not used for fitting.
- **Models compared:** store-and-weekday median baseline, HistGradientBoosting (ordinal-encoded categories), Extra Trees (one-hot categories). Selection is by holdout MAE; the winner is then refit on all labelled rows.

## Setup and run

Python 3.11+ (3.12 recommended). From the repository root:

```bash
# macOS / Linux
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Open `Sales_Forecasting.ipynb` and run all cells (about 6–7 minutes on a single CPU core). This regenerates `sales_model.pkl` and `features.pkl`.

## Interactive demo

Open the live URL (or run the app locally) to get a web page where you can:

- pick one of the 365 stores (type, location and region fill in automatically),
- choose a date, holiday flag and discount flag, and get a predicted sales figure,
- see the model's 61-day forecast for the selected store (1 Jun – 31 Jul 2019) as a chart, with discount days shaded and holidays marked.

The page is a single HTML file (`templates/index.html`) that calls the JSON API below, so it needs no extra build step.

## Prediction API

```bash
python sales_prediction.py          # local, http://127.0.0.1:5000
gunicorn sales_prediction:app       # production-style (Linux/macOS)
```

| Endpoint | Purpose |
|---|---|
| `GET /` | interactive demo page |
| `GET /health` | health check |
| `GET /api/info` | model name, holdout metrics, endpoint list |
| `GET /api/stores` | stores with their attributes and the supported date window |
| `GET /api/forecast?store_id=171` | 61-day forecast for one store |
| `POST /predict` | predict sales for one store-day |

Example request:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"Store_id": 171, "Store_Type": "S4", "Location_Type": "L2", "Region_Code": "R3", "Date": "2019-06-01", "Holiday": 0, "Discount": "No"}'
```

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method Post -ContentType "application/json" `
  -Body '{"Store_id":171,"Store_Type":"S4","Location_Type":"L2","Region_Code":"R3","Date":"2019-06-01","Holiday":0,"Discount":"No"}'
```

Response:

```json
{"Predicted_Sales": 67020.4}
```

Input rules, enforced with HTTP 400 and a JSON `error` message: all seven fields are required; `Store_id`, `Store_Type`, `Location_Type`, `Region_Code` and `Discount` must be values seen in training; `Holiday` must be 0 or 1; `Date` must be a valid date (ISO string such as `2019-06-01`). Dates outside 2018-01-01 to 2019-07-31 still return a prediction with a `warning` field, because the model cannot extrapolate beyond the period it was trained and tested on.

## Tests

```bash
python -m pytest -q
```

## Deploy on Render

1. Push this repository to GitHub.
2. In Render choose **New → Blueprint** and select the repository (it reads `render.yaml`), or create a **Web Service** manually with build command `pip install -r requirements.txt`, start command `gunicorn sales_prediction:app --workers 1 --threads 2 --timeout 60`, and health check path `/health`.
3. After the first deploy, test `GET <url>/health` and `POST <url>/predict`, then paste the URL into the **Live demo** line above. On the free plan the first request after idle can take about a minute.

## Limitations

- Single future-period backtest; model ranking can change across periods.
- R² of about 0.54 reflects noisy store-level sales; the model uses store identity, calendar, holiday and discount information only, since actual order counts are not available at prediction time.
- No prediction intervals are produced.
- Predictions are meaningful only for dates close to the training and test period.

## Reproducibility and compatibility

`scikit-learn` is pinned to **1.8.0** because the saved model was created with that version; other versions may emit warnings or change the HistGradientBoosting numbers above. Pickle files can execute code when loaded, so only load artifacts from a trusted source.
