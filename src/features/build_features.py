import pandas as pd
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_DIR / "data" / "raw" / "train.csv"
OUTPUT_PATH = PROJECT_DIR / "data" / "processed" / "train_features.csv"

# Load data
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# Sort records by store, item, and date
df = df.sort_values(["store", "item", "date"]).copy()

# Calendar features
df["day_of_week"] = df["date"].dt.day_of_week
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.day_of_year

# Group sales by each store-product combination
grouped = df.groupby(["store", "item"])["sales"]

# Historical sales features
df["lag_1"] = grouped.shift(1)
df["lag_7"] = grouped.shift(7)
df["lag_14"] = grouped.shift(14)
df["lag_28"] = grouped.shift(28)

# Average sales during previous 7 days
df["rolling_mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(window=7).mean()
)

# Remove rows without sufficient historical information
df = df.dropna().copy()

# Save processed dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\n--- FEATURE ENGINEERING COMPLETE ---")
print("Processed dataset shape:", df.shape)

print("\n--- GENERATED FEATURES ---")
print(df.columns.tolist())

print("\n--- SAMPLE DATA ---")
print(df.head())

print("\nSaved to:", OUTPUT_PATH)
