import pandas as pd
from pathlib import Path

# Load dataset
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "train.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# Combine sales from all stores and products for each day
daily_sales = df.groupby("date")["sales"].sum()

# Extract weekday and month
analysis = daily_sales.reset_index()

analysis["day_name"] = analysis["date"].dt.day_name()
analysis["month"] = analysis["date"].dt.month_name()
analysis["year"] = analysis["date"].dt.year

# 1. Average sales by weekday
weekday_sales = analysis.groupby("day_name")["sales"].mean()

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

print("\n--- AVERAGE SALES BY WEEKDAY ---")
print(weekday_sales.reindex(weekday_order))

# 2. Average sales by month across all years
monthly_sales = analysis.groupby("month")["sales"].mean()

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

print("\n--- AVERAGE DAILY SALES BY MONTH ---")
print(monthly_sales.reindex(month_order))

# 3. Average sales by year
yearly_sales = analysis.groupby("year")["sales"].mean()

print("\n--- AVERAGE DAILY SALES BY YEAR ---")
print(yearly_sales)
