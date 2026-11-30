
import pandas as pd

from src.features.build_features import build_features


def create_sample_data():
    """Create 40 days of sample sales data."""

    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=40),
        "store": [1] * 40,
        "item": [1] * 40,
        "sales": list(range(1, 41)),
    })


def test_feature_columns():
    """Check whether all expected features are generated."""

    df = create_sample_data()
    result = build_features(df)

    expected_columns = [
        "date",
        "store",
        "item",
        "sales",
        "day_of_week",
        "month",
        "day_of_year",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
    ]

    assert list(result.columns) == expected_columns


def test_lag_features():
    """Check whether historical sales values are correct."""

    df = create_sample_data()
    result = build_features(df)

    first_row = result.iloc[0]

    assert first_row["sales"] == 29
    assert first_row["lag_1"] == 28
    assert first_row["lag_7"] == 22
    assert first_row["lag_14"] == 15
    assert first_row["lag_28"] == 1


def test_rolling_mean():
    """Check whether the previous 7-day average is correct."""

    df = create_sample_data()
    result = build_features(df)

    first_row = result.iloc[0]

    expected_mean = sum(range(22, 29)) / 7

    assert first_row["rolling_mean_7"] == expected_mean


def test_missing_history_is_removed():
    """Check whether rows without sufficient history are removed."""

    df = create_sample_data()
    result = build_features(df)

    assert len(result) == 12
    assert result.isnull().sum().sum() == 0

def test_lag_features_do_not_mix_items():
    """Check that historical sales from different items stay separate."""

    df1 = create_sample_data()

    df2 = create_sample_data()
    df2["item"] = 2
    df2["sales"] = df2["sales"] + 100

    combined_df = pd.concat([df2, df1], ignore_index=True)

    result = build_features(combined_df)

    # Find item 2's record for January 29
    row = result[
        (result["item"] == 2) &
        (result["date"] == "2024-01-29")
    ].iloc[0]

    assert row["sales"] == 129
    assert row["lag_1"] == 128
    assert row["lag_7"] == 122
    assert row["rolling_mean_7"] == 125