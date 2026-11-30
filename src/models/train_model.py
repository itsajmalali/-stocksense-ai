
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_DIR / "data" / "processed" / "train_features.csv"
MODEL_PATH = PROJECT_DIR / "artifacts" / "models" / "stocksense_hgb.joblib"

PLOT_DIR = PROJECT_DIR / "artifacts" / "plots"
PREDICTION_DIR = PROJECT_DIR / "artifacts" / "predictions"

PLOT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=["date"])


# 2. Chronological split
split_date = "2017-01-01"

train_df = df[df["date"] < split_date].copy()
validation_df = df[df["date"] >= split_date].copy()


# 3. Select features
features = [
    "store",
    "item",
    "day_of_week",
    "month",
    "day_of_year",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7"
]

target = "sales"


X_train = train_df[features]
y_train = train_df[target]

X_validation = validation_df[features]
y_validation = validation_df[target]


# 4. Create model
model = HistGradientBoostingRegressor(
    max_iter=100,
    learning_rate=0.1,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    random_state=42
)


# 5. Train model
print("\nTraining HistGradientBoosting model...")

model.fit(X_train, y_train)

print("Training complete.")


# 6. Make predictions
predictions = model.predict(X_validation)


# 7. Evaluate model
mae = mean_absolute_error(y_validation, predictions)

rmse = np.sqrt(
    mean_squared_error(y_validation, predictions)
)

print("\n--- MACHINE LEARNING MODEL RESULTS ---")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_validation))

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))


# 8. Save validation predictions
results = validation_df[
    ["date", "store", "item", "sales"]
].copy()

results["predicted_sales"] = predictions

results = results.rename(
    columns={"sales": "actual_sales"}
)

prediction_path = PREDICTION_DIR / "validation_predictions.csv"

results.to_csv(prediction_path, index=False)

print("\nPredictions saved:", prediction_path)


# 9. Display sample predictions
print("\n--- SAMPLE PREDICTIONS ---")

print(
    results.head(10).to_string(index=False)
)


# 10. Actual vs Predicted visualization
plt.figure(figsize=(10, 6))

plt.scatter(
    y_validation,
    predictions,
    alpha=0.3
)

min_value = min(y_validation.min(), predictions.min())
max_value = max(y_validation.max(), predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()


# 11. Prediction error distribution
errors = y_validation.to_numpy() - predictions

plt.figure(figsize=(10, 6))

plt.hist(
    errors,
    bins=50
)

plt.xlabel("Prediction Error (Actual - Predicted)")
plt.ylabel("Frequency")

plt.title("Prediction Error Distribution")

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "prediction_errors.png",
    dpi=300
)

plt.close()


# 12. Permutation feature importance
print("\nCalculating permutation feature importance...")

importance = permutation_importance(
    model,
    X_validation,
    y_validation,
    n_repeats=3,
    random_state=42,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "feature": features,
    "importance": importance.importances_mean
}).sort_values(
    by="importance",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["feature"],
    importance_df["importance"]
)

plt.xlabel("Importance (MAE score decrease)")
plt.ylabel("Features")

plt.title("Permutation Feature Importance")

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

print("\nFeature importance:")
print(importance_df.sort_values(
    by="importance",
    ascending=False
).to_string(index=False))


# 13. Save trained model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": features
    },
    MODEL_PATH
)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)


print("\n--- VISUALIZATION FILES GENERATED ---")

print("Actual vs Predicted: actual_vs_predicted.png")
print("Prediction Errors: prediction_errors.png")
print("Feature Importance: feature_importance.png")

print("\nStockSense AI training pipeline completed!")
