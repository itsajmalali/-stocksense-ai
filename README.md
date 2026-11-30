# StockSense AI 📊

**AI-powered Retail Sales Forecasting using Machine Learning**

StockSense AI is a machine learning project designed to analyze historical retail sales data and forecast future product demand. It uses historical sales patterns, time-based features, and lag-based features to train a forecasting model and visualize its performance through an interactive Streamlit dashboard.

The project also provides a REST API built with FastAPI to serve predictions from the trained machine learning model.

## 🎯 Project Objectives

- Analyze historical retail sales patterns.
- Identify trends across stores, products, weekdays, and months.
- Engineer time-series features for machine learning.
- Train a machine learning model for sales forecasting.
- Evaluate model performance using regression metrics.
- Visualize insights and predictions through an interactive dashboard.
- Expose model predictions through a REST API.

## 🗂️ Project Structure

```text
stocksense-ai/
├── api/
│   └── main.py
├── artifacts/
│   ├── models/
│   ├── plots/
│   └── predictions/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── outputs/
├── src/
│   ├── data/
│   ├── features/
│   └── models/
├── tests/
│   └── test_features.py
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## 📊 Dataset

The project uses a historical retail sales dataset containing daily sales information for multiple stores and products.

| Dataset | Description |
|---|---|
| Training data | 913,000 records |
| Testing data | 45,000 records |
| Historical period | January 2013 – December 2017 |
| Test period | January 2018 – March 2018 |
| Stores | 10 |
| Products | 50 |

Main columns include:

- `date` – Sales date
- `store` – Store identifier
- `item` – Product identifier
- `sales` – Number of units sold

*Dataset files are not included in this repository.*

## ⚙️ Machine Learning Workflow

### 1. Data Exploration

Analyzed sales patterns across weekdays, months, stores, and products.

### 2. Feature Engineering

Created time-based and historical sales features:

- Day of week
- Month
- Day of year
- Lag features (1, 7, 14, and 28 days)
- 7-day rolling average

### 3. Model Training

Trained a `HistGradientBoostingRegressor` using a chronological training and validation split.

### 4. Model Evaluation

The model was evaluated using:

| Metric | Result |
|---|---:|
| MAE | 6.33 |
| RMSE | 8.23 |

These metrics represent the current validation results and may change with future model improvements.

## 📈 Visualizations

The project includes:

- Actual vs. predicted sales
- Prediction error distribution
- Feature importance analysis

Visualizations are available in `artifacts/plots/`.

## 🖥️ Interactive Dashboard

The Streamlit dashboard provides:

- Sales overview
- Next-day sales forecasting demonstration
- Model performance analysis
- Feature importance visualization
- Dataset exploration

## 🚀 REST API

StockSense AI provides a REST API built with **FastAPI** to serve predictions using the trained machine learning model.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Check API and model status |
| POST | `/predict` | Generate a sales prediction |

### API Documentation

FastAPI automatically generates interactive API documentation using Swagger UI.

After starting the API server, visit:

`http://127.0.0.1:8000/docs`

### Prediction Request

The `/predict` endpoint accepts the following features:

```json
{
  "store": 1,
  "item": 1,
  "day_of_week": 0,
  "month": 1,
  "day_of_year": 1,
  "lag_1": 13,
  "lag_7": 12,
  "lag_14": 15,
  "lag_28": 11,
  "rolling_mean_7": 14
}
```

### Example Response

```json
{
  "store": 1,
  "item": 1,
  "predicted_sales": 11.98,
  "unit": "sales units"
}
```

The prediction endpoint validates input values before passing them to the trained model.

**Note:** The current API expects the user to supply the historical and calendar features. It does not automatically calculate features from a requested forecast date.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib
- Plotly
- Streamlit
- FastAPI
- Uvicorn
- Pytest
- Git and GitHub

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone git@github.com:itsajmalali/-stocksense-ai.git stocksense-ai
cd stocksense-ai
```

### 2. Create and activate the Conda environment

```bash
conda create -n stocksense python=3.12
conda activate stocksense
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the required dataset files inside:

```text
data/raw/
```

Expected files:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

### 5. Run feature engineering

```bash
python src/features/build_features.py
```

### 6. Train the model

```bash
python src/models/train_model.py
```

This generates the trained model artifact required by the dashboard and API.

### 7. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

### 8. Start the REST API

Open another terminal, activate the same Conda environment, and navigate to the project directory.

```bash
conda activate stocksense
cd stocksense-ai
uvicorn api.main:app --reload
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

### 9. Run automated tests

```bash
pytest
```

*Note: The dashboard and API require the dataset and trained model artifacts to be generated locally. The trained model and dataset files are not included in this repository.*

## 👨‍💻 Author

**Ajmal P.**

Computer Science and Engineering Student

GitHub: [@itsajmalali](https://github.com/itsajmalali)

---

⭐ If you find this project interesting, consider giving it a star!
