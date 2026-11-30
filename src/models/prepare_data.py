import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_DIR / "data" / "processed" / "train_features.csv"

# Load processed dataset
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# Define the cutoff date
split_date = "2017-01-01"

# Split into training and validation datasets
train_df = df[df["date"] < split_date].copy()

validation_df = df[df["date"] >= split_date].copy()

print("\n--- DATASET SPLIT ---")

print("\nTraining dataset:")
print("Shape:", train_df.shape)
print("From:", train_df["date"].min())
print("To:", train_df["date"].max())

print("\nValidation dataset:")
print("Shape:", validation_df.shape)
print("From:", validation_df["date"].min())
print("To:", validation_df["date"].max())

print("\n--- SPLIT COMPLETE ---")
