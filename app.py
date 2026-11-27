from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import aqi_core as core

DEFAULT_CSV = Path(__file__).parent / "air_quality.csv"
MAX_CITIES = 5

st.set_page_config(page_title="AQI Dashboard", page_icon="🌫️", layout="wide")

DARK = st.context.theme.type == "dark"
SERIES = (
    ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
    if DARK
    else ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
)
BLUE = SERIES[0]
DIVERGING = ["#257de0", "#383838" if DARK else "#efefef", "#dc3c3d"]
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


@st.cache_data(show_spinner="Loading data…")
def load(source):
    return core.load_data(source)


@st.cache_resource(show_spinner="Training model…", max_entries=12)
def train(df, name, split):
    return core.train_model(df, name, split)


def show(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")


def download(label, frame, filename, index=False):
    st.download_button(label, frame.to_csv(index=index).encode(), filename, "text/csv")


# ---------- Sidebar: data source and filters ----------
st.title("Air Quality Index (AQI) Dashboard")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload your own CSV (optional)", type=["csv"])

try:
    df = load(uploaded if uploaded else DEFAULT_CSV)
except Exception as exc:
    st.error(f"Could not load the data: {exc}")
    st.stop()

with st.sidebar:
    st.caption("Using your upload." if uploaded else "Using the bundled air_quality.csv.")
    st.header("Filters")
    all_cities = sorted(df["City"].unique())
    cities = st.multiselect("Cities (empty = all)", all_cities)
    first, last = df["Date"].min().date(), df["Date"].max().date()
    dates = st.date_input("Date range", (first, last), min_value=first, max_value=last)

# While a range is half-picked the widget returns a single date.
start, end = (dates[0], dates[-1]) if dates else (first, last)
view = df[df["Date"].dt.date.between(start, end)]
if cities:
    view = view[view["City"].isin(cities)]
if view.empty:
    st.warning("No data matches these filters.")
    st.stop()

has_aqi = "AQI" in view.columns and view["AQI"].notna().any()
numeric_cols = [c for c in core.POLLUTANTS + ["AQI"] if c in view.columns and view[c].notna().any()]
if not numeric_cols:
    st.warning("The selected rows contain no measurements.")
    st.stop()

tabs = st.tabs(["Overview", "Trends", "City comparison", "Pollutants", "Predict AQI", "Data"])

# ---------- Overview ----------
with tabs[0]:
    if not has_aqi:
        st.info("No AQI values in this selection.")
    else:
        valid = view.dropna(subset=["AQI"])
        by_city = core.city_summary(view)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Average AQI", f"{valid['AQI'].mean():.0f}")
        c2.metric("Poor or worse days", f"{(valid['AQI'] > 200).mean():.1%}")
        c3.metric("Most polluted city", by_city.index[0])
        c3.caption(f"Average AQI {by_city['Average'].iloc[0]:.0f}")
        c4.metric("Cleanest city", by_city.index[-1])
        c4.caption(f"Average AQI {by_city['Average'].iloc[-1]:.0f}")

        worst = valid.loc[valid["AQI"].idxmax()]
        st.caption(
            f"Highest reading: **{worst['AQI']:.0f}** in {worst['City']} on {worst['Date']:%d %b %Y}. "
            f"{len(valid):,} of {len(view):,} rows have a measured AQI."
        )

        counts = (
            core.category_series(valid["AQI"])
            .value_counts()
            .reindex(core.CATEGORY_NAMES)
            .rename_axis("Category")
            .reset_index(name="Days")
        )
        fig = px.bar(counts, x="Category", y="Days", title="City-days by AQI category",
                     color_discrete_sequence=[BLUE], text_auto=",")
        show(fig)

        with st.expander("What do the categories mean?"):
            low = 0
            for upper, name, icon, advice in core.CATEGORIES:
                band = f"{low}+" if upper == float("inf") else f"{low}–{upper}"
                st.markdown(f"{icon} **{name}** ({band}): {advice}")
                low = upper + 1 if upper != float("inf") else low

# ---------- Trends ----------
with tabs[1]:
    c1, c2, c3 = st.columns([1, 1, 2])
    metric = c1.selectbox("Measure", numeric_cols, index=len(numeric_cols) - 1)
    period = c2.selectbox("Average by", ["Month", "Week", "Day", "Year"])
    freq = {"Day": "D", "Week": "W", "Month": "MS", "Year": "YS"}[period]
    ranked = view.groupby("City")[metric].mean().dropna().sort_values(ascending=False)
    picked = c3.multiselect(
        f"Cities to plot (up to {MAX_CITIES})",
        sorted(ranked.index),
        default=list(ranked.index[:3]),
        max_selections=MAX_CITIES,
        key=f"trend_{'|'.join(cities)}",
    )
    if picked:
        series = core.trend(view[view["City"].isin(picked)], metric, freq)
        fig = px.line(series, x="Date", y=metric, color="City", color_discrete_sequence=SERIES,
                      category_orders={"City": picked}, title=f"{metric} by {period.lower()}")
        fig.update_traces(line_width=2, connectgaps=False)
        fig.update_layout(hovermode="x unified")
        show(fig, 430)
        download("Download trend data", series, "trend.csv")
    else:
        st.info("Pick at least one city.")

    st.subheader("Seasonal pattern")
    monthly = view.groupby([view["Date"].dt.year, view["Date"].dt.month])[metric].mean().unstack()
    monthly.columns = [pd.Timestamp(2000, m, 1).strftime("%b") for m in monthly.columns]
    monthly.index = monthly.index.astype(str)
    fig = px.imshow(monthly, aspect="auto", color_continuous_scale=SEQUENTIAL,
                    labels=dict(x="Month", y="Year", color=metric), text_auto=".1f",
                    title=f"Average {metric} by month and year (all cities in the sidebar filter)")
    show(fig, 360)

# ---------- City comparison ----------
with tabs[2]:
    if not has_aqi:
        st.info("No AQI values in this selection.")
    else:
        summary = core.city_summary(view)
        fig = px.bar(summary.reset_index(), x="Average", y="City", orientation="h",
                     color_discrete_sequence=[BLUE], title="Average AQI by city",
                     hover_data=["Median", "Worst", "Days"])
        fig.update_yaxes(autorange="reversed", title=None)
        show(fig, max(300, 24 * len(summary) + 90))
        st.dataframe(summary, width="stretch")
        download("Download city summary", summary, "city_summary.csv", index=True)

# ---------- Pollutants ----------
with tabs[3]:
    left, right = st.columns(2)
    pollutant = left.selectbox("Pollutant", numeric_cols)
    log_y = right.toggle("Log scale for counts", value=True, help="Reveals the rare, extreme days.")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(view, x=pollutant, nbins=60, log_y=log_y,
                           color_discrete_sequence=[BLUE], title=f"Distribution of {pollutant}")
        show(fig)
    with c2:
        top = view.groupby("City")[pollutant].median().dropna().nlargest(10).reset_index()
        fig = px.bar(top, x=pollutant, y="City", orientation="h",
                     color_discrete_sequence=[BLUE], title=f"Highest median {pollutant}")
        fig.update_yaxes(autorange="reversed", title=None)
        show(fig)

    if len(numeric_cols) > 1:
        corr = view[numeric_cols].corr().round(2)
        fig = px.imshow(corr, text_auto=True, zmin=-1, zmax=1, color_continuous_scale=DIVERGING,
                        title="Correlation heatmap", aspect="auto")
        show(fig, 560)

# ---------- Prediction ----------
with tabs[4]:
    st.write(
        "Models learn from **all cities and dates** (sidebar filters do not apply) and only from rows "
        "with a measured AQI."
    )
    c1, c2 = st.columns(2)
    model_name = c1.selectbox("Model", list(core.MODELS))
    split_label = c2.radio(
        "How to test", ["Random 20%", "Most recent 20%"], horizontal=True,
        help="'Most recent' tests on a period the model never saw. Scores can differ because that period has its own pollution levels.",
    )
    split = "time" if split_label == "Most recent 20%" else "random"

    try:
        result = train(df, model_name, split)
    except ValueError as exc:
        st.info(str(exc))
        result = None

    if result:
        m = result["metrics"]
        c1, c2, c3 = st.columns(3)
        c1.metric("R² (1.0 is perfect)", f"{m['R²']:.3f}")
        c2.metric("Mean absolute error", f"{m['MAE']:.1f} AQI")
        c3.metric("RMSE", f"{m['RMSE']:.1f} AQI")
        st.caption(f"Trained on {result['n_train']:,} rows, tested on {result['n_test']:,}.")

        st.subheader("Estimate AQI from readings")
        source_city = st.selectbox("Start from typical values for", ["All cities"] + all_cities)
        reference = df if source_city == "All cities" else df[df["City"] == source_city]
        defaults = reference[result["features"]].median().fillna(df[result["features"]].median())

        with st.form("predict"):
            cols = st.columns(4)
            values = {
                f: cols[i % 4].number_input(
                    f, min_value=0.0, value=round(float(defaults[f]), 2), key=f"in_{source_city}_{f}"
                )
                for i, f in enumerate(result["features"])
            }
            submitted = st.form_submit_button("Predict AQI", type="primary")
        if submitted:
            estimate = float(core.predict(result, pd.DataFrame([values]))[0])
            name, icon, advice = core.categorize(estimate)
            st.metric("Estimated AQI", f"{estimate:.0f}")
            st.info(f"{icon} **{name}**: {advice}")

        c1, c2 = st.columns(2)
        with c1:
            pairs = result["actual_vs_pred"]
            fig = px.scatter(pairs, x="Actual", y="Predicted", opacity=0.35,
                             color_discrete_sequence=[BLUE], title="Actual vs predicted (test set)")
            limit = float(pairs.max().max())
            fig.add_trace(go.Scatter(x=[0, limit], y=[0, limit], mode="lines", name="Perfect",
                                     line=dict(dash="dash", color="#888888", width=1)))
            fig.update_layout(showlegend=False)
            show(fig)
        with c2:
            imp = result["importance"]
            fig = px.bar(x=imp.values, y=imp.index, orientation="h", color_discrete_sequence=[BLUE],
                         labels={"x": "Drop in R² when shuffled", "y": ""},
                         title="Which pollutants matter most")
            show(fig)

        if st.toggle("Compare all models (trains each one)"):
            rows = []
            for name in core.MODELS:
                rows.append({"Model": name, **train(df, name, split)["metrics"]})
            table = pd.DataFrame(rows).sort_values("RMSE")
            st.dataframe(table.round(3), hide_index=True, width="stretch")

        st.subheader("Batch prediction")
        batch_file = st.file_uploader("CSV with pollutant columns", type=["csv"], key="batch")
        if batch_file:
            try:
                batch = pd.read_csv(batch_file)
                if not set(batch.columns) & set(result["features"]):
                    raise ValueError(f"No pollutant columns found. Expected any of: {', '.join(result['features'])}")
                batch["Predicted_AQI"] = core.predict(result, batch).round(1)
                batch["Predicted_Category"] = core.category_series(batch["Predicted_AQI"])
                absent = [f for f in result["features"] if f not in batch.columns]
                if absent:
                    st.warning(f"Columns not in the file were filled with typical values: {', '.join(absent)}")
                st.dataframe(batch, width="stretch")
                download("Download predictions", batch, "predictions.csv")
            except ValueError as exc:
                st.error(str(exc))

# ---------- Data ----------
with tabs[5]:
    st.subheader("Filtered data")
    st.caption(f"{len(view):,} rows × {view.shape[1]} columns")
    st.dataframe(view, width="stretch", hide_index=True)
    download("Download filtered data", view, "air_quality_filtered.csv")

    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Basic statistics")
        st.dataframe(view[numeric_cols].describe().T.round(2), width="stretch")
    with c2:
        st.subheader("Missing values")
        missing = pd.DataFrame({"Missing": view.isnull().sum()})
        missing["%"] = (missing["Missing"] / len(view) * 100).round(1)
        st.dataframe(missing.sort_values("Missing", ascending=False), width="stretch")
