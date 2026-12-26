import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
STEP_MINUTES = 10

HORIZONS = {
    "10 min": 1,
    "1 hour": 6,
    "3 hours": 18,
}

# Parameters found by time-series grid search in the notebook.
GB_PARAMS = {
    "10 min": {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200},
    "1 hour": {"learning_rate": 0.05, "max_depth": 5, "max_iter": 200},
    "3 hours": {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200},
}

GB = "Gradient Boosting (tuned)"
RF = "Random Forest"
RIDGE = "Ridge (autoregressive)"
PERSIST = "Persistence"

MODEL_OPTIONS = [GB, RF, RIDGE, PERSIST]

st.set_page_config(
    page_title="Wind Turbine AI | Power Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #08111f 0%, #0d1728 55%, #101d32 100%);
        color: #e5e7eb;
    }
    section[data-testid="stSidebar"] {
        background: #101a2b;
        border-right: 1px solid #26364d;
    }
    section[data-testid="stSidebar"] * {
        color: #e5e7eb;
    }
    .hero {
        padding: 30px 34px;
        border-radius: 20px;
        border: 1px solid #2b4260;
        margin-bottom: 24px;
        background:
            radial-gradient(circle at 90% 10%, rgba(14,165,233,.20), transparent 35%),
            linear-gradient(135deg, #142238, #172b4b 55%, #101a2b);
    }
    .hero-title {
        font-size: clamp(26px, 3vw, 40px);
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 8px;
    }
    .hero-subtitle {
        font-size: 15px;
        color: #a9bad0;
        line-height: 1.65;
    }
    .section-title {
        font-size: 23px;
        font-weight: 750;
        color: #f8fafc;
        margin: 22px 0 12px 0;
    }
    .metric-card {
        background: linear-gradient(145deg, #17263b, #111d2e);
        border: 1px solid #2a3d56;
        border-radius: 16px;
        padding: 18px 20px;
        min-height: 118px;
    }
    .metric-title {
        color: #9fb1c8;
        font-size: 12px;
        letter-spacing: .07em;
        font-weight: 700;
        margin-bottom: 9px;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 27px;
        font-weight: 800;
        overflow-wrap: anywhere;
    }
    .metric-description {
        color: #8ca0b8;
        font-size: 12px;
        margin-top: 5px;
    }
    div[data-testid="stMetric"] {
        background: #142238;
        border: 1px solid #2a3d56;
        padding: 14px 16px;
        border-radius: 14px;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #26364d;
        border-radius: 12px;
        overflow: hidden;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


def section(title):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )


def metric_card(title, value, description=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_theme(fig, height=420, hover="x unified"):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,29,46,0.65)",
        font=dict(color="#dbe7f5"),
        margin=dict(l=25, r=25, t=65, b=25),
        legend=dict(orientation="h", y=1.12),
        hovermode=hover,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,.12)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,.12)")
    return fig


def evaluate(horizon, model_name, y_true, y_pred):
    return {
        "Horizon": horizon,
        "Model": model_name,
        "MAE (kW)": mean_absolute_error(y_true, y_pred),
        "RMSE (kW)": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R²": r2_score(y_true, y_pred),
    }


# ============================================================
# FEATURE ENGINEERING AND TIME SPLIT
# ============================================================

def make_features(full, horizon):
    """
    Predict power at t + horizon using information available at time t.
    The feature table is indexed by prediction-origin time t.
    """
    power = full["ActivePower"]
    wind = full["WindSpeed"]
    idx = full.index

    X = pd.DataFrame(index=idx)

    for lag in [0, 1, 2, 3, 6, 12, 36]:
        X[f"Power_lag{lag}"] = power.shift(lag)

    for lag in [0, 1, 2, 6]:
        X[f"Wind_lag{lag}"] = wind.shift(lag)

    X["Wind_mean_1h"] = wind.rolling(6, min_periods=6).mean()
    X["Wind_std_1h"] = wind.rolling(6, min_periods=6).std()
    X["Wind_mean_3h"] = wind.rolling(18, min_periods=18).mean()
    X["Power_mean_1h"] = power.rolling(6, min_periods=6).mean()

    if "AmbientTemperatue" in full.columns:
        X["Ambient_temp"] = full["AmbientTemperatue"]
    elif "AmbientTemperature" in full.columns:
        X["Ambient_temp"] = full["AmbientTemperature"]

    X["Dir_sin"] = np.sin(np.deg2rad(full["WindDirection"]))
    X["Dir_cos"] = np.cos(np.deg2rad(full["WindDirection"]))

    hour = idx.hour + idx.minute / 60.0
    X["Hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["Hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["Month_sin"] = np.sin(2 * np.pi * idx.month / 12)
    X["Month_cos"] = np.cos(2 * np.pi * idx.month / 12)

    target = power.shift(-horizon).rename("target")
    return pd.concat([X, target], axis=1).replace([np.inf, -np.inf], np.nan).dropna()


def time_split(data, horizon, test_fraction=0.20):
    if len(data) < 20:
        raise ValueError("Not enough usable rows to create a train/test split.")

    cutoff_position = int(len(data) * (1 - test_fraction))
    cutoff = data.index[cutoff_position]
    gap = pd.Timedelta(minutes=STEP_MINUTES * horizon)

    # A gap equal to the horizon keeps training labels out of the test period.
    train = data[data.index <= cutoff - gap]
    test = data[data.index > cutoff]

    if train.empty or test.empty:
        raise ValueError("The train/test split produced an empty partition.")

    return train, test


# ============================================================
# DATA LOADING AND MODEL TRAINING
# ============================================================

def find_data_file():
    """Look for Turbine_Data.csv next to the app, then in a data/ folder."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "Turbine_Data.csv"),
        os.path.join(here, "data", "Turbine_Data.csv"),
        os.path.join(here, "..", "data", "Turbine_Data.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Turbine_Data.csv was not found. Keep it in the same folder as "
        f"{os.path.basename(__file__)} or in a data/ folder."
    )


@st.cache_resource(show_spinner="Loading data and training forecasting models...")
def prepare():
    raw = pd.read_csv(find_data_file())

    # Support the common Kaggle format (timestamp in Unnamed: 0)
    # and files where the timestamp column is explicitly named Timestamp.
    if "Timestamp" in raw.columns:
        timestamp_col = "Timestamp"
    elif "Unnamed: 0" in raw.columns:
        timestamp_col = "Unnamed: 0"
    else:
        raise ValueError(
            "Could not find a timestamp column. Expected 'Timestamp' or 'Unnamed: 0'."
        )

    required = ["ActivePower", "WindSpeed", "WindDirection"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"Missing required dataset columns: {', '.join(missing)}")

    raw["Timestamp"] = pd.to_datetime(raw[timestamp_col], errors="coerce")
    raw = raw.dropna(subset=["Timestamp"])

    numeric_cols = required.copy()
    if "AmbientTemperatue" in raw.columns:
        numeric_cols.append("AmbientTemperatue")
    elif "AmbientTemperature" in raw.columns:
        numeric_cols.append("AmbientTemperature")

    for col in numeric_cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    series = (
        raw[["Timestamp"] + numeric_cols]
        .drop_duplicates("Timestamp")
        .set_index("Timestamp")
        .sort_index()
    )

    if series.empty:
        raise ValueError("No valid timestamped records were found in the CSV.")

    # A regular 10-minute grid ensures lag 1 always means 10 minutes.
    regular_index = pd.date_range(
        start=series.index.min(),
        end=series.index.max(),
        freq=f"{STEP_MINUTES}min",
    )
    full = series.reindex(regular_index)
    full.index.name = "Timestamp"

    output = {
        "full": full,
        "raw_rows": len(raw),
        "tests": {},
        "preds": {},
        "models": {},
        "results": [],
        "scenario_b": [],
    }

    for horizon_label, horizon_steps in HORIZONS.items():
        data = make_features(full, horizon_steps)
        train, test = time_split(data, horizon_steps)

        X_train = train.drop(columns="target")
        y_train = train["target"]
        X_test = test.drop(columns="target")
        y_test = test["target"]

        models = {
            RIDGE: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=1.0)),
                ]
            ),
            RF: RandomForestRegressor(
                n_estimators=60,
                min_samples_leaf=10,
                max_features=0.5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            GB: HistGradientBoostingRegressor(
                random_state=RANDOM_STATE,
                **GB_PARAMS[horizon_label],
            ),
        }

        predictions = {
            PERSIST: X_test["Power_lag0"].to_numpy(),
        }

        for model_name, model in models.items():
            model.fit(X_train, y_train)
            predictions[model_name] = model.predict(X_test)
            output["models"][(horizon_label, model_name)] = model

        output["preds"][horizon_label] = predictions
        output["tests"][horizon_label] = test

        for model_name, prediction in predictions.items():
            output["results"].append(
                evaluate(horizon_label, model_name, y_test, prediction)
            )

        # Scenario B: future wind speed is supplied as an input.
        # This is an optimistic upper-bound experiment, not a deployable
        # forecast unless a genuine wind-speed forecast is available.
        data_b = make_features(full, horizon_steps)
        data_b["Wind_forecast_actual"] = full["WindSpeed"].shift(-horizon_steps)
        data_b = data_b.dropna()

        train_b, test_b = time_split(data_b, horizon_steps)
        X_train_b = train_b.drop(columns="target")
        y_train_b = train_b["target"]
        X_test_b = test_b.drop(columns="target")
        y_test_b = test_b["target"]

        model_b = HistGradientBoostingRegressor(
            random_state=RANDOM_STATE,
            **GB_PARAMS[horizon_label],
        )
        model_b.fit(X_train_b, y_train_b)
        pred_b = model_b.predict(X_test_b)

        output["scenario_b"].append(
            evaluate(
                horizon_label,
                "Gradient Boosting + actual future wind speed",
                y_test_b,
                pred_b,
            )
        )

    results = pd.DataFrame(output["results"])
    persistence_rmse = (
        results[results["Model"] == PERSIST]
        .set_index("Horizon")["RMSE (kW)"]
    )

    results["Skill vs persistence (%)"] = results.apply(
        lambda row: 100
        * (
            1
            - row["RMSE (kW)"] / persistence_rmse.loc[row["Horizon"]]
        ),
        axis=1,
    )

    output["results"] = results
    output["scenario_b"] = pd.DataFrame(output["scenario_b"])

    # Feature importance for the 1-hour Gradient Boosting model.
    test_1h = output["tests"]["1 hour"]
    X_test_1h = test_1h.drop(columns="target")
    y_test_1h = test_1h["target"]

    sample_size = min(3000, len(X_test_1h))
    sample = X_test_1h.sample(n=sample_size, random_state=RANDOM_STATE)

    permutation = permutation_importance(
        output["models"][("1 hour", GB)],
        sample,
        y_test_1h.loc[sample.index],
        n_repeats=3,
        random_state=RANDOM_STATE,
        scoring="r2",
    )

    output["importance"] = (
        pd.Series(permutation.importances_mean, index=X_test_1h.columns)
        .sort_values()
        .tail(12)
    )

    output["data_1h"] = make_features(full, HORIZONS["1 hour"])
    return output


# ============================================================
# PREPARE APP DATA
# ============================================================

try:
    S = prepare()
except Exception as error:
    st.error(f"Unable to prepare the dashboard: {error}")
    st.info(
        "Check that Turbine_Data.csv is next to this app (or in a data/ folder) "
        "and that its column names match the expected dataset."
    )
    st.stop()

full = S["full"]
res = S["results"]

if full.empty or res.empty:
    st.error("The dataset did not produce enough usable forecasting data.")
    st.stop()

horizon_order = list(HORIZONS.keys())

# Best non-persistence model for each horizon, in horizon order.
non_persistence = res[res["Model"] != PERSIST]
best_models = (
    non_persistence.loc[non_persistence.groupby("Horizon")["RMSE (kW)"].idxmin()]
    .set_index("Horizon")
    .reindex(horizon_order)
    .reset_index()
)

best_1h = best_models[best_models["Horizon"] == "1 hour"].iloc[0]

fmt = {
    "MAE (kW)": "{:.2f}",
    "RMSE (kW)": "{:.2f}",
    "R²": "{:.3f}",
    "Skill vs persistence (%)": "{:.1f}",
}

res_sorted = res.copy()
res_sorted["Horizon"] = pd.Categorical(
    res_sorted["Horizon"],
    categories=horizon_order,
    ordered=True,
)
res_sorted = res_sorted.sort_values(
    ["Horizon", "RMSE (kW)"]
).reset_index(drop=True)


# ============================================================
# SIDEBAR AND HEADER
# ============================================================

st.sidebar.markdown(
    """
    <div style="font-size:24px;font-weight:800;color:#f8fafc;">
        ⚡ Wind Turbine AI
    </div>
    <div style="color:#94a3b8;font-size:12px;margin:5px 0 22px 0;">
        POWER FORECASTING & ANALYTICS
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live Monitor",
        "Forecast Explorer",
        "Model Intelligence",
        "Data Explorer",
    ],
)

if st.sidebar.button("↻ Reload data and retrain models"):
    prepare.clear()
    st.rerun()

st.sidebar.caption(
    "Data mode: Historical dataset / simulation. "
    "No live turbine sensor is connected."
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">⚡ Wind Turbine Power Forecasting</div>
        <div class="hero-subtitle">
            Predictive analytics for wind turbine active power.
            Compare 10-minute, 1-hour and 3-hour forecasts using
            autoregressive features, machine-learning models and a
            persistence baseline.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":
    section("System Overview")

    valid_readings = full.dropna(subset=["ActivePower", "WindSpeed"])
    latest = valid_readings.iloc[-1]
    latest_time = valid_readings.index[-1]

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "LATEST RECORDED POWER",
            f"{latest['ActivePower']:,.1f} kW",
            f"Recorded: {latest_time:%d %b %Y, %H:%M}",
        )
    with c2:
        metric_card(
            "LATEST WIND SPEED",
            f"{latest['WindSpeed']:.2f} m/s",
            "Latest available dataset reading",
        )
    with c3:
        metric_card(
            "BEST 1-HOUR MODEL",
            best_1h["Model"],
            f"R² = {best_1h['R²']:.3f}",
        )
    with c4:
        metric_card(
            "1-HOUR RMSE SKILL",
            f"{best_1h['Skill vs persistence (%)']:.1f}%",
            "Compared with persistence baseline",
        )

    section("Power Generation Trend")

    # The last 7 calendar days up to the latest reading (gaps stay visible).
    recent = full.loc[latest_time - pd.Timedelta(days=7):latest_time, ["ActivePower"]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["ActivePower"],
            mode="lines",
            name="Active Power",
            line=dict(color="#38bdf8", width=2),
        )
    )
    fig.update_layout(
        title="Active Power: Last 7 Days of Recorded Data",
        xaxis_title="Timestamp",
        yaxis_title="Active Power (kW)",
    )
    st.plotly_chart(plotly_theme(fig, 400))

    section("Forecast Accuracy by Horizon")

    left, right = st.columns([1.05, 1.4])

    with left:
        st.dataframe(
            res_sorted.style.format(fmt),
            hide_index=True,
        )

    with right:
        pivot = res.pivot(
            index="Horizon",
            columns="Model",
            values="RMSE (kW)",
        ).reindex(horizon_order)

        fig = px.bar(
            pivot.reset_index().melt(
                id_vars="Horizon",
                var_name="Model",
                value_name="RMSE (kW)",
            ),
            x="Horizon",
            y="RMSE (kW)",
            color="Model",
            barmode="group",
            title="Model Comparison (lower RMSE is better)",
        )
        st.plotly_chart(plotly_theme(fig, 390, hover="closest"))

    with st.expander("Methodology and limitations"):
        st.markdown(
            """
            - Data is placed on a regular 10-minute time grid.
            - Features include past power, past wind speed, rolling statistics,
              wind direction and cyclic time features.
            - The split is chronological: earlier observations train the models
              and later observations test them.
            - The persistence baseline predicts that future power equals
              the latest observed power.
            - Scenario B uses the actual future wind speed. It is an optimistic
              upper-bound experiment, not a real operational forecast.
            - This application uses historical CSV data. It is not connected
              to a live turbine sensor or SCADA system.
            """
        )


# ============================================================
# PAGE 2: LIVE MONITOR (HISTORICAL REPLAY)
# ============================================================

elif page == "Live Monitor":
    section("Turbine Monitoring Center")

    monitor = full.dropna(subset=["ActivePower", "WindSpeed"]).copy()

    if monitor.empty:
        st.warning("No valid power and wind-speed readings are available.")
    else:
        position = st.slider(
            "Move through historical readings",
            min_value=0,
            max_value=len(monitor) - 1,
            value=len(monitor) - 1,
            help="This is a historical replay control, not a live sensor feed.",
        )

        reading = monitor.iloc[position]
        reading_time = monitor.index[position]

        c1, c2, c3 = st.columns(3)

        c1.metric("Active Power", f"{reading['ActivePower']:,.2f} kW")
        c2.metric("Wind Speed", f"{reading['WindSpeed']:.2f} m/s")

        direction = reading["WindDirection"]
        c3.metric(
            "Wind Direction",
            "n/a" if pd.isna(direction) else f"{direction:.1f}°",
        )

        st.caption(
            f"Selected historical reading: {reading_time:%d %B %Y, %H:%M}"
        )

        # The previous 24 hours of time (not the previous 144 valid rows).
        history = (
            full.loc[
                reading_time - pd.Timedelta(hours=24):reading_time,
                ["ActivePower", "WindSpeed"],
            ]
            .reset_index()
        )

        section("Recent Power Generation")
        fig = px.line(
            history,
            x="Timestamp",
            y="ActivePower",
            title="Active Power: Selected Reading and Previous 24 Hours",
            labels={"ActivePower": "Power (kW)"},
        )
        fig.update_traces(line_color="#38bdf8", line_width=2)
        st.plotly_chart(plotly_theme(fig, 390))

        section("Recent Wind Speed")
        fig = px.area(
            history,
            x="Timestamp",
            y="WindSpeed",
            title="Wind Speed: Selected Reading and Previous 24 Hours",
            labels={"WindSpeed": "Wind Speed (m/s)"},
        )
        fig.update_traces(line_color="#34d399", fillcolor="rgba(52,211,153,.16)")
        st.plotly_chart(plotly_theme(fig, 360))

        st.info(
            "This page replays historical CSV readings. To display genuinely "
            "live measurements, connect a turbine API, SCADA feed, or IoT sensor."
        )


# ============================================================
# PAGE 3: FORECAST EXPLORER
# ============================================================

elif page == "Forecast Explorer":
    section("Forecast Explorer")

    c1, c2, c3, c4 = st.columns([1, 1.25, 1.2, 1])

    with c1:
        horizon_label = st.selectbox(
            "Forecast horizon",
            list(HORIZONS.keys()),
            index=1,
        )

    with c2:
        model_name = st.selectbox(
            "Forecasting model",
            MODEL_OPTIONS,
            index=0,
        )

    horizon_steps = HORIZONS[horizon_label]
    test = S["tests"][horizon_label]

    target_times = test.index + pd.Timedelta(
        minutes=STEP_MINUTES * horizon_steps
    )

    frame = pd.DataFrame(
        {
            "Actual": test["target"].to_numpy(),
            "Selected model": S["preds"][horizon_label][model_name],
            "Persistence": S["preds"][horizon_label][PERSIST],
        },
        index=target_times,
    ).sort_index()

    frame.index.name = "Forecast timestamp"

    min_date = frame.index.min().date()
    max_date = frame.index.max().date()

    with c3:
        selected_date = st.date_input(
            "Start date",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
        )

    with c4:
        days = st.slider("Window (days)", 1, 7, 3)

    # The data index is timezone-aware (UTC), so the window start must be too.
    start_time = pd.Timestamp(selected_date)
    if frame.index.tz is not None:
        start_time = start_time.tz_localize(frame.index.tz)
    end_time = start_time + pd.Timedelta(days=days)

    window = frame.loc[
        (frame.index >= start_time) & (frame.index < end_time)
    ].copy()

    if window.empty:
        st.warning("No test observations exist in this date window. Choose another date.")
    else:
        # Put the window on the full 10-minute grid so data gaps show as breaks
        # instead of misleading straight lines.
        plot_window = window.reindex(
            pd.date_range(
                start_time, end_time, freq=f"{STEP_MINUTES}min", inclusive="left"
            )
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=plot_window.index,
                y=plot_window["Actual"],
                name="Actual Power",
                line=dict(color="#38bdf8", width=2.3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=plot_window.index,
                y=plot_window["Selected model"],
                name=model_name,
                line=dict(color="#a78bfa", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=plot_window.index,
                y=plot_window["Persistence"],
                name="Persistence Baseline",
                line=dict(color="#f59e0b", width=1.5, dash="dot"),
            )
        )

        fig.update_layout(
            title=f"Actual vs Predicted Power: {horizon_label} ahead",
            xaxis_title="Forecast timestamp",
            yaxis_title="Active Power (kW)",
        )
        st.plotly_chart(plotly_theme(fig, 470))

        selected_mae = mean_absolute_error(
            window["Actual"], window["Selected model"]
        )
        selected_rmse = np.sqrt(
            mean_squared_error(window["Actual"], window["Selected model"])
        )
        persistence_mae = mean_absolute_error(
            window["Actual"], window["Persistence"]
        )

        m1, m2, m3 = st.columns(3)
        m1.metric(f"{model_name} MAE", f"{selected_mae:.2f} kW")
        m2.metric(f"{model_name} RMSE", f"{selected_rmse:.2f} kW")
        m3.metric("Persistence MAE", f"{persistence_mae:.2f} kW")

        with st.expander("View forecast values"):
            st.dataframe(
                window.rename(
                    columns={
                        "Selected model": model_name,
                        "Persistence": "Persistence baseline",
                    }
                ).style.format("{:.2f}"),
            )

        csv_data = window.to_csv(index=True).encode("utf-8")
        st.download_button(
            "Download forecast window as CSV",
            data=csv_data,
            file_name=f"wind_forecast_{horizon_label.replace(' ', '_')}.csv",
            mime="text/csv",
        )


# ============================================================
# PAGE 4: MODEL INTELLIGENCE
# ============================================================

elif page == "Model Intelligence":
    section("Model Performance")

    st.dataframe(
        res_sorted.style.format(fmt),
        hide_index=True,
    )

    section("Best Model by Forecast Horizon")

    best_display = best_models[
        ["Horizon", "Model", "MAE (kW)", "RMSE (kW)", "R²", "Skill vs persistence (%)"]
    ]
    st.dataframe(
        best_display.style.format(fmt),
        hide_index=True,
    )

    section("Scenario B: Actual Future Wind Speed")
    st.caption(
        "This experiment supplies the actual future wind speed to the model. "
        "It represents an optimistic upper bound and must not be interpreted "
        "as a deployable forecast using information available at prediction time."
    )
    st.dataframe(
        S["scenario_b"].style.format(
            {"MAE (kW)": "{:.2f}", "RMSE (kW)": "{:.2f}", "R²": "{:.3f}"}
        ),
        hide_index=True,
    )

    left, right = st.columns(2)

    with left:
        section("Important Features: 1-Hour Model")
        importance = S["importance"].sort_values()
        fig = px.bar(
            x=importance.values,
            y=importance.index,
            orientation="h",
            labels={"x": "Mean decrease in R²", "y": "Feature"},
            title="Permutation Feature Importance",
        )
        fig.update_traces(marker_color="#38bdf8")
        st.plotly_chart(plotly_theme(fig, 470, hover="closest"))

    with right:
        section("Actual vs Predicted: 1-Hour Model")
        y_true = S["tests"]["1 hour"]["target"]
        y_pred = S["preds"]["1 hour"][GB]

        scatter = pd.DataFrame(
            {"Actual": y_true.to_numpy(), "Predicted": y_pred}
        )
        fig = px.scatter(
            scatter,
            x="Actual",
            y="Predicted",
            opacity=0.35,
            title="Gradient Boosting: Actual vs Predicted",
        )
        lower = min(scatter["Actual"].min(), scatter["Predicted"].min())
        upper = max(scatter["Actual"].max(), scatter["Predicted"].max())
        fig.add_trace(
            go.Scatter(
                x=[lower, upper],
                y=[lower, upper],
                mode="lines",
                name="Ideal prediction",
                line=dict(color="#f87171", dash="dash"),
            )
        )
        st.plotly_chart(plotly_theme(fig, 470, hover="closest"))

    section("Model Metric Guide")
    with st.expander("How should I interpret these metrics?"):
        st.markdown(
            """
            - **MAE:** average absolute prediction error, measured in kW.
            - **RMSE:** gives larger errors more weight; lower is better.
            - **R²:** measures how much target variation is explained by the model.
              It can be negative when predictions are worse than predicting the
              test-set mean.
            - **Skill vs persistence:** positive values mean the model's RMSE is
              lower than the persistence baseline; negative values mean it is worse.
            """
        )


# ============================================================
# PAGE 5: DATA EXPLORER
# ============================================================

elif page == "Data Explorer":
    section("Forecasting Dataset")

    data = S["data_1h"].copy()
    data.index.name = "Feature timestamp"

    st.caption(
        f"{len(data):,} usable feature rows for the 1-hour forecasting horizon."
    )

    default_columns = [
        col for col in ["Power_lag0", "Wind_lag0", "Wind_mean_1h", "target"]
        if col in data.columns
    ]

    selected_columns = st.multiselect(
        "Select columns to display",
        options=data.columns.tolist(),
        default=default_columns,
    )

    if selected_columns:
        st.dataframe(
            data[selected_columns],
            height=430,
        )
    else:
        st.info("Select at least one column to display.")

    section("Statistical Summary")
    st.dataframe(
        data.describe().T.style.format("{:.3f}"),
    )

    section("Dataset Quality")
    quality = pd.DataFrame(
        {
            "Missing values": full.isna().sum(),
            "Missing (%)": (full.isna().mean() * 100).round(2),
        }
    )
    st.dataframe(quality)


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div style="
        text-align:center;
        color:#71839b;
        padding:22px 10px;
        margin-top:30px;
        border-top:1px solid #26364d;
        font-size:12px;">
        Wind Turbine Power Forecasting · Machine Learning & Time Series Analytics
    </div>
    """,
    unsafe_allow_html=True,
)
