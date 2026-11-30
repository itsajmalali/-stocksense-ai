import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_DIR / "data" / "raw" / "train.csv"
MODEL_PATH = PROJECT_DIR / "artifacts" / "models" / "stocksense_hgb.joblib"

OUTPUT_PATH = PROJECT_DIR / "outputs" / "forecasts" / "recursive_2017_forecast.csv"

# Load saved model
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["features"]

# Load original sales data
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# Separate historical data and future evaluation period
cutoff_date = pd.Timestamp("2017-01-01")

history_df = df[df["date"] < cutoff_date]
actual_df = df[df["date"] >= cutoff_date]

# Store historical sales for every store-item combination
history = {}

for (store, item), group in history_df.groupby(["store", "item"]):
    history[(int(store), int(item))] = (
        group.sort_values("date")["sales"].astype(float).tolist()
    )

store_items = sorted(history.keys())

forecast_dates = pd.date_range(
    start=cutoff_date,
    end=actual_df["date"].max(),
    freq="D"
)

forecast_results = []

print("\nStarting recursive forecasting...")

# Forecast one day at a time
for date in forecast_dates:

    daily_features = []

    for store, item in store_items:

        previous_sales = history[(store, item)]

        row = {
            "store": store,
            "item": item,
            "day_of_week": date.day_of_week,
            "month": date.month,
            "day_of_year": date.day_of_year,
            "lag_1": previous_sales[-1],
            "lag_7": previous_sales[-7],
            "lag_14": previous_sales[-14],
            "lag_28": previous_sales[-28],
            "rolling_mean_7": np.mean(previous_sales[-7:])
        }

        daily_features.append(row)

    # Prepare features for all 500 combinations
    X = pd.DataFrame(daily_features, columns=features)

    # Predict today's sales
    predictions = model.predict(X)

    # Sales cannot be negative
    predictions = np.maximum(predictions, 0)

    # Save predictions and update history
    for (store, item), prediction in zip(store_items, predictions):

        history[(store, item)].append(float(prediction))

        forecast_results.append({
            "date": date,
            "store": store,
            "item": item,
            "predicted_sales": prediction
        })

# Convert predictions into a DataFrame
forecast_df = pd.DataFrame(forecast_results)

# Compare predictions against actual sales
comparison_df = actual_df.merge(
    forecast_df,
    on=["date", "store", "item"]
)

# Evaluate forecasting performance
mae = mean_absolute_error(
    comparison_df["sales"],
    comparison_df["predicted_sales"]
)

rmse = np.sqrt(mean_squared_error(
    comparison_df["sales"],
    comparison_df["predicted_sales"]
))

# Save forecast results
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
comparison_df.to_csv(OUTPUT_PATH, index=False)

print("\n--- RECURSIVE FORECAST RESULTS ---")

print("Forecast days:", len(forecast_dates))
print("Store-item combinations:", len(store_items))
print("Total predictions:", len(forecast_df))

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

print("\n--- SAMPLE PREDICTIONS ---")

print(
    comparison_df[
        ["date", "store", "item", "sales", "predicted_sales"]
    ].head(10).to_string(index=False)
)

print("\nForecast saved to:", OUTPUT_PATH)
