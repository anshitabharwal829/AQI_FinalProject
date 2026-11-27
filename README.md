# Air Quality Index (AQI) Project

Analysis and dashboard for daily air quality in 26 Indian cities (2015–2020).

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Then open the URL it prints (usually http://localhost:8501).

## Features

- Loads the bundled `air_quality.csv` automatically, or your own CSV (needs `City` and `Date`)
- City and date filters
- **Overview:** key figures and days per AQI category, with health advice
- **Trends:** daily to yearly averages for up to 5 cities, plus a month-by-year heatmap
- **City comparison:** ranking and statistics per city
- **Pollutants:** distributions, highest cities and correlation heatmap
- **Predict AQI:** five models, random or time-based testing, feature importance, single and batch prediction
- **Data:** table, statistics, missing values and CSV download

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit interface |
| `aqi_core.py` | Data loading, AQI categories, model training |
| `AQI.ipynb` | Original exploratory notebook |
| `tests/` | Unit tests |

The app's model scores are not comparable with the notebook's. The app trains only on rows with a
measured AQI, fills missing pollutants from the training data, keeps extreme values, and reports
errors in AQI units. The notebook fills missing AQI with the mean and scales the target.

## Test

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
```
