import io

import numpy as np
import pandas as pd
import pytest

import aqi_core as core


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    pm = rng.uniform(10, 300, 200)
    df = pd.DataFrame({
        "City": ["A", "B"] * 100,
        "Date": pd.date_range("2020-01-01", periods=200),
        "PM2.5": pm,
        "PM10": pm * 1.5,
        "AQI": pm * 1.2,
    })
    df.loc[::10, "PM10"] = np.nan
    df.loc[::7, "AQI"] = np.nan
    return df


@pytest.mark.parametrize("value,name", [
    (0, "Good"), (50, "Good"), (51, "Satisfactory"), (200, "Moderate"),
    (201, "Poor"), (400, "Very Poor"), (401, "Severe"), (2049, "Severe"),
])
def test_categorize_boundaries(value, name):
    assert core.categorize(value)[0] == name
    assert core.category_series(pd.Series([value]))[0] == name


def test_missing_aqi_has_no_category():
    assert core.categorize(np.nan) is None


def test_load_data_rejects_missing_columns():
    with pytest.raises(ValueError, match="Date"):
        core.load_data(io.StringIO("City,AQI\nA,1\n"))


def test_load_data_coerces_bad_values():
    df = core.load_data(io.StringIO("City,Date,AQI\nA,2020-01-01,x\nA,nope,5\n"))
    assert len(df) == 1 and pd.isna(df["AQI"][0])


def test_city_summary_ignores_missing(frame):
    assert core.city_summary(frame)["Days"].sum() == frame["AQI"].notna().sum()


@pytest.mark.parametrize("name", list(core.MODELS))
def test_every_model_trains_and_predicts_with_blanks(frame, name):
    result = core.train_model(frame, name)
    assert result["n_train"] + result["n_test"] == frame["AQI"].notna().sum()
    assert result["metrics"]["R²"] > 0.8
    assert core.predict(result, pd.DataFrame([{"PM2.5": 100}]))[0] >= 0


def test_time_split_tests_on_latest_rows(frame):
    result = core.train_model(frame, "Linear Regression", split="time")
    latest = frame.dropna(subset=["AQI"]).tail(result["n_test"])["AQI"]
    np.testing.assert_allclose(result["actual_vs_pred"]["Actual"], latest)


def test_too_little_data(frame):
    with pytest.raises(ValueError):
        core.train_model(frame.head(10), "Linear Regression")
