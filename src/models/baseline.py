import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_DIR / "data" / "processed" / "train_features.csv"

# Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# Separate training and validation data
split_date = "2017-01-01"

train_df = df[df["date"] < split_date].copy()
validation_df = df[df["date"] >= split_date].copy()

# Actual sales
actual = validation_df["sales"]

# Predict using sales from the same weekday last week
predictions = validation_df["lag_7"]

# Evaluate model
mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))

print("\n--- BASELINE MODEL RESULTS ---")

print("Training rows:", len(train_df))
print("Validation rows:", len(validation_df))

print("\nMAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

print("\n--- SAMPLE PREDICTIONS ---")

results = validation_df[["date", "store", "item", "sales", "lag_7"]].head(10).copy()

results = results.rename(columns={
    "sales": "actual_sales",
    "lag_7": "predicted_sales"
})

print(results.to_string(index=False))
