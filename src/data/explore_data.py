import pandas as pd
from pathlib import Path

# Locate the training dataset
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "train.csv"

# Load the dataset
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# 1. Dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# 2. Column information
print("\n--- DATASET INFORMATION ---")
df.info()

# 3. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 4. Duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# 5. Date range
print("\n--- DATE RANGE ---")
print("Start date:", df["date"].min())
print("End date:", df["date"].max())

# 6. Number of stores and products
print("\n--- STORES AND PRODUCTS ---")
print("Number of stores:", df["store"].nunique())
print("Number of products:", df["item"].nunique())

# 7. Sales statistics
print("\n--- SALES STATISTICS ---")
print(df["sales"].describe())

# 8. Total daily sales across all stores and products

daily_sales = df.groupby("date")["sales"].sum()

print("\n--- DAILY BUSINESS SALES ---")
print("Average daily sales:", daily_sales.mean())
print("Minimum daily sales:", daily_sales.min())
print("Maximum daily sales:", daily_sales.max())

# 9. Average sales by store

store_sales = df.groupby("store")["sales"].mean()

print("\n--- AVERAGE SALES BY STORE ---")
print(store_sales)

# 10. Average sales by product

item_sales = df.groupby("item")["sales"].mean()

print("\n--- TOP 5 PRODUCTS BY AVERAGE SALES ---")
print(item_sales.sort_values(ascending=False).head(5))
