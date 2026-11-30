import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dataset
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "train.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# Calculate total sales for each day
daily_sales = df.groupby("date")["sales"].sum()

# Calculate a 30-day rolling average
rolling_sales = daily_sales.rolling(window=30).mean()

# Visualisation 1: Daily sales
plt.figure(figsize=(12, 5))

plt.plot(daily_sales.index, daily_sales.values, alpha=0.35, label="Daily sales")
plt.plot(rolling_sales.index, rolling_sales.values, label="30-day average")

plt.title("Daily Sales Across All Stores")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("outputs/figures/daily_sales.png")
plt.show()

# Visualisation 2: Monthly sales
monthly_sales = daily_sales.resample("MS").sum()

plt.figure(figsize=(12, 5))

plt.plot(monthly_sales.index, monthly_sales.values, marker="o")

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Units Sold")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("outputs/figures/monthly_sales.png")
plt.show()
