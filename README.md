# StockSense AI 📊

**AI-powered Retail Sales Forecasting using Machine Learning**

StockSense AI is a machine learning project designed to analyze historical retail sales data and forecast future product demand. It uses historical sales patterns, time-based features, and lag-based features to train a forecasting model and visualize its performance through an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Analyze historical retail sales patterns.
- Identify trends across stores, products, weekdays, and months.
- Engineer time-series features for machine learning.
- Train a machine learning model for sales forecasting.
- Evaluate model performance using regression metrics.
- Visualize insights and predictions through an interactive dashboard.

## 🗂️ Project Structure

```text
stocksense-ai/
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
├── src/
│   ├── data/
│   ├── features/
│   └── models/
├── tests/
├── .gitignore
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

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Plotly
- Streamlit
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
pip install numpy pandas scikit-learn matplotlib plotly streamlit joblib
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

### 7. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

*Note: The dashboard and model require the dataset and trained model artifacts to be generated locally.*

## 👨‍💻 Author

**Ajmal P.**

Computer Science and Engineering Student

GitHub: [@itsajmalali](https://github.com/itsajmalali)

---

⭐ If you find this project interesting, consider giving it a star!
