import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["date"])
test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["date"])

print("\n--- TRAIN DATASET ---")
print("Shape:", train.shape)
print("Start date:", train["date"].min())
print("End date:", train["date"].max())

print("\n--- TEST DATASET ---")
print("Shape:", test.shape)
print("Start date:", test["date"].min())
print("End date:", test["date"].max())

print("\n--- TEST DATA SAMPLE ---")
print(test.head())

print("\n--- TEST DATA INFORMATION ---")
print(test.info())

print("\n--- STORE AND ITEM COUNTS ---")
print("Training stores:", train["store"].nunique())
print("Test stores:", test["store"].nunique())
print("Training items:", train["item"].nunique())
print("Test items:", test["item"].nunique())
