
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_DIR
    / "artifacts"
    / "models"
    / "stocksense_hgb.joblib"
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]
features = model_bundle["features"]


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="StockSense AI API",
    description="Retail sales forecasting API powered by machine learning.",
    version="1.0.0"
)


# --------------------------------------------------
# REQUEST DATA VALIDATION
# --------------------------------------------------

class PredictionRequest(BaseModel):

    # Store and item IDs
    store: int = Field(ge=1, le=10)
    item: int = Field(ge=1, le=50)

    # Calendar features
    day_of_week: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    day_of_year: int = Field(ge=1, le=366)

    # Historical sales features
    lag_1: float = Field(ge=0)
    lag_7: float = Field(ge=0)
    lag_14: float = Field(ge=0)
    lag_28: float = Field(ge=0)

    rolling_mean_7: float = Field(ge=0)


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to StockSense AI API",
        "status": "running"
    }


# --------------------------------------------------
# HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": type(model).__name__,
        "model_loaded": model is not None
    }


# --------------------------------------------------
# SALES PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_sales(request: PredictionRequest):

    # Convert request into a dictionary
    input_data = request.model_dump()

    # Convert dictionary into a DataFrame
    input_df = pd.DataFrame([input_data])

    # Maintain the exact feature order used during training
    input_df = input_df[features]

    # Generate prediction
    prediction = model.predict(input_df)[0]

    # Sales cannot be negative
    prediction = max(0, float(prediction))

    return {
        "store": request.store,
        "item": request.item,
        "predicted_sales": round(prediction, 2),
        "unit": "sales units"
    }
