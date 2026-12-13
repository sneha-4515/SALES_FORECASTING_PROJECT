"""Create data/test_calendar.csv from data/TEST_FINAL.xlsx.

The API reads this small CSV (no Excel dependency needed in production) to
power the store dropdown and the 61-day forecast chart.
Run from the repository root:  python scripts/make_test_calendar.py
"""
import pandas as pd

COLUMNS = ["Store_id", "Store_Type", "Location_Type", "Region_Code", "Date", "Holiday", "Discount"]

test = pd.read_excel("data/TEST_FINAL.xlsx")
test["Date"] = pd.to_datetime(test["Date"]).dt.strftime("%Y-%m-%d")
test[COLUMNS].sort_values(["Store_id", "Date"]).to_csv("data/test_calendar.csv", index=False)
print(f"Wrote data/test_calendar.csv with {len(test):,} rows")
