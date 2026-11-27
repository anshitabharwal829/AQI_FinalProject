"""Data loading, AQI categories and model training (no Streamlit code here)."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

POLLUTANTS = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene",
]

# India CPCB National AQI bands: (upper bound, name, icon, health advice)
CATEGORIES = [
    (50, "Good", "🟢", "Minimal impact. Enjoy outdoor activities."),
    (100, "Satisfactory", "🟡", "Minor breathing discomfort possible for sensitive people."),
    (200, "Moderate", "🟠", "People with asthma, lung or heart disease should limit heavy exertion outdoors."),
    (300, "Poor", "🔴", "Breathing discomfort likely on prolonged exposure. Reduce outdoor exercise."),
    (400, "Very Poor", "🟣", "Risk of respiratory illness. Avoid outdoor exertion and consider a mask."),
    (float("inf"), "Severe", "🟤", "Affects healthy people too. Stay indoors and use air purification if possible."),
]
CATEGORY_NAMES = [c[1] for c in CATEGORIES]

MODELS = {
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=42
    ),
    "Gradient Boosting": lambda: HistGradientBoostingRegressor(random_state=42),
    "Linear Regression": lambda: LinearRegression(),
    "K-Nearest Neighbours": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor()),
    "Decision Tree": lambda: DecisionTreeRegressor(min_samples_leaf=5, random_state=42),
}


def categorize(aqi):
    """Return (name, icon, advice) for an AQI value, or None if it is missing."""
    if aqi is None or pd.isna(aqi):
        return None
    value = round(float(aqi))
    for upper, name, icon, advice in CATEGORIES:
        if value <= upper:
            return name, icon, advice


def category_series(aqi):
    """Vectorised category names; missing AQI stays missing."""
    bins = [-np.inf] + [c[0] for c in CATEGORIES]
    return pd.cut(aqi.round(), bins=bins, labels=CATEGORY_NAMES)


def load_data(source):
    """Read a CSV and normalise it. Raises ValueError for unusable files."""
    df = pd.read_csv(source)
    missing = {"City", "Date"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}")
    value_cols = [c for c in POLLUTANTS + ["AQI"] if c in df.columns]
    if not value_cols:
        raise ValueError("CSV needs an AQI column or at least one pollutant column.")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in value_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "City"])
    if df.empty:
        raise ValueError("No rows with both a valid City and Date.")
    return df.sort_values(["City", "Date"]).reset_index(drop=True)


def city_summary(df):
    """Per-city AQI statistics, worst average first."""
    valid = df.dropna(subset=["AQI"])
    summary = valid.groupby("City")["AQI"].agg(
        Days="count", Average="mean", Median="median", Worst="max"
    )
    unhealthy = (valid["AQI"] > 200).groupby(valid["City"]).mean() * 100
    summary["Poor or worse (%)"] = unhealthy
    return summary.round(1).sort_values("Average", ascending=False)


def trend(df, column, freq):
    """Mean of `column` per city per period. Periods without data stay as gaps."""
    return (
        df.set_index("Date")
        .groupby("City")[column]
        .resample(freq)
        .mean()
        .reset_index()
    )


def train_model(df, name, split="random"):
    """Train on rows with a measured AQI and score on a held-out 20%.

    split="random" shuffles rows; split="time" tests on the most recent dates.
    Missing pollutants are imputed from the training set only.
    """
    features = [c for c in POLLUTANTS if c in df.columns and df[c].notna().any()]
    data = df.dropna(subset=["AQI"]) if "AQI" in df.columns else df.iloc[0:0]
    if features:
        data = data.dropna(subset=features, how="all")
    if not features or len(data) < 50:
        raise ValueError("Need at least 50 rows with a measured AQI and some pollutant data.")

    if split == "time":
        data = data.sort_values("Date")
        cut = int(len(data) * 0.8)
        train, test = data.iloc[:cut], data.iloc[cut:]
    else:
        train, test = train_test_split(data, test_size=0.2, random_state=42)

    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), MODELS[name]()
    )
    model.fit(train[features], train["AQI"])
    pred = model.predict(test[features])

    sample = test.sample(min(len(test), 1000), random_state=42)
    importance = permutation_importance(
        model, sample[features], sample["AQI"], n_repeats=3, random_state=42
    )

    return {
        "model": model,
        "features": features,
        "metrics": {
            "R²": r2_score(test["AQI"], pred),
            "MAE": mean_absolute_error(test["AQI"], pred),
            "RMSE": float(np.sqrt(mean_squared_error(test["AQI"], pred))),
        },
        "n_train": len(train),
        "n_test": len(test),
        "actual_vs_pred": pd.DataFrame({"Actual": test["AQI"].to_numpy(), "Predicted": pred}),
        "importance": pd.Series(importance.importances_mean, index=features).sort_values(),
    }


def predict(result, frame):
    """Predict AQI for a frame that may lack some features or contain blanks."""
    X = frame.reindex(columns=result["features"]).apply(pd.to_numeric, errors="coerce")
    return np.clip(result["model"].predict(X), 0, None)
