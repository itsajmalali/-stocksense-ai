
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_DIR / "artifacts" / "models" / "stocksense_hgb.joblib"

DATA_PATH = PROJECT_DIR / "data" / "processed" / "train_features.csv"

PREDICTION_PATH = PROJECT_DIR / "artifacts" / "predictions" / "validation_predictions.csv"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="StockSense AI",
    page_icon="📈",
    layout="wide"
)


# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


@st.cache_data
def load_predictions():
    return pd.read_csv(PREDICTION_PATH, parse_dates=["date"])


model_data = load_model()
df = load_data()
predictions_df = load_predictions()

model = model_data["model"]
features = model_data["features"]


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📈 StockSense AI")

st.sidebar.write("AI-Powered Sales Forecasting")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Sales Forecasting",
        "Model Performance",
        "Feature Importance",
        "Dataset Explorer"
    ]
)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("📊 Sales Forecasting Dashboard")

    st.write(
        "Analyze historical sales and explore "
        "machine learning-based sales predictions."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Stores", df["store"].nunique())

    with col2:
        st.metric("Total Products", df["item"].nunique())

    with col3:
        st.metric(
            "Model MAE",
            f"{mean_absolute_error(predictions_df['actual_sales'], predictions_df['predicted_sales']):.2f}"
        )

    with col4:
        rmse = np.sqrt(
            mean_squared_error(
                predictions_df["actual_sales"],
                predictions_df["predicted_sales"]
            )
        )

        st.metric("Model RMSE", f"{rmse:.2f}")

    st.divider()

    st.subheader("Historical Sales Trend")

    daily_sales = (
        df.groupby("date")["sales"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        daily_sales,
        x="date",
        y="sales",
        title="Daily Total Sales"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Sales")

    monthly_sales = (
        df.groupby("month")["sales"]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        monthly_sales,
        x="month",
        y="sales",
        title="Average Sales by Month"
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# SALES FORECASTING
# --------------------------------------------------

elif page == "Sales Forecasting":

    st.title("🔮 Sales Forecasting")

    st.write(
        "Generate a historical next-day sales prediction "
        "using the latest available data."
    )

    store = st.selectbox(
        "Select Store",
        sorted(df["store"].unique())
    )

    item = st.selectbox(
        "Select Product",
        sorted(df["item"].unique())
    )

    history = df[
        (df["store"] == store) &
        (df["item"] == item)
    ].sort_values("date")

    if st.button("Predict Next-Day Sales"):

        if len(history) < 28:

            st.error(
                "Not enough historical data to generate a prediction."
            )

        else:

            latest = history.iloc[-1]

            forecast_date = (
                latest["date"] + pd.Timedelta(days=1)
            )

            st.info(
                f"Forecast date: {forecast_date.strftime('%d %B %Y')}"
            )

            input_data = pd.DataFrame([{
                "store": store,
                "item": item,
                "day_of_week": forecast_date.dayofweek,
                "month": forecast_date.month,
                "day_of_year": forecast_date.dayofyear,
                "lag_1": history.iloc[-1]["sales"],
                "lag_7": history.iloc[-7]["sales"],
                "lag_14": history.iloc[-14]["sales"],
                "lag_28": history.iloc[-28]["sales"],
                "rolling_mean_7": history.tail(7)["sales"].mean()
            }])

            input_data = input_data[features]

            prediction = model.predict(input_data)[0]

            prediction = max(0, prediction)

            st.success(
                f"Predicted next-day sales: {prediction:.2f} units"
            )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("📉 Model Performance")

    actual = predictions_df["actual_sales"]
    predicted = predictions_df["predicted_sales"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Mean Absolute Error",
        f"{mae:.2f}"
    )

    col2.metric(
        "Root Mean Squared Error",
        f"{rmse:.2f}"
    )

    st.subheader("Actual vs Predicted Sales")

    fig = px.scatter(
        predictions_df,
        x="actual_sales",
        y="predicted_sales",
        opacity=0.4,
        title="Actual vs Predicted Sales"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Prediction Error Distribution")

    error_df = predictions_df.copy()

    error_df["error"] = (
        error_df["actual_sales"] -
        error_df["predicted_sales"]
    )

    fig = px.histogram(
        error_df,
        x="error",
        nbins=50,
        title="Prediction Error Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

elif page == "Feature Importance":

    st.title("🧠 Feature Importance")

    st.write(
        "Understand which features contribute most "
        "to model prediction performance."
    )

    validation_df = df[
        df["date"] >= "2017-01-01"
    ].copy()

    sample_df = validation_df.sample(
        n=min(5000, len(validation_df)),
        random_state=42
    )

    X_sample = sample_df[features]
    y_sample = sample_df["sales"]

    with st.spinner("Calculating feature importance..."):

        importance = permutation_importance(
            model,
            X_sample,
            y_sample,
            n_repeats=3,
            random_state=42,
            scoring="neg_mean_absolute_error"
        )

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance.importances_mean
    }).sort_values(
        "Importance",
        ascending=True
    )

    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Permutation Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# DATASET EXPLORER
# --------------------------------------------------

elif page == "Dataset Explorer":

    st.title("🗂 Dataset Explorer")

    st.write("Explore historical sales records.")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.write("Dataset Shape:", df.shape)

    st.write("Dataset Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )
