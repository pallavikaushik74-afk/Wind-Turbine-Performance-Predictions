import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Wind Turbine AI Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

    /* Main background */
    .stApp {
        background-color: #0b1120;
        color: #e5e7eb;
    }

    /* Main content */
    .main {
        background-color: #0b1120;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263244;
    }

    section[data-testid="stSidebar"] * {
        color: #e5e7eb;
    }

    /* Header */
    .hero {
        padding: 30px;
        border-radius: 18px;
        background: linear-gradient(
            135deg,
            #111827,
            #172554,
            #0f172a
        );
        border: 1px solid #263244;
        margin-bottom: 25px;
    }

    .hero-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 8px;
        color: #f8fafc;
    }

    .hero-subtitle {
        font-size: 17px;
        color: #94a3b8;
        line-height: 1.6;
    }

    /* Cards */
    .metric-card {
        background: linear-gradient(
            145deg,
            #111827,
            #172033
        );
        border: 1px solid #263244;
        border-radius: 15px;
        padding: 20px;
        min-height: 130px;
    }

    .metric-title {
        color: #94a3b8;
        font-size: 14px;
        margin-bottom: 8px;
    }

    .metric-value {
        color: #f8fafc;
        font-size: 28px;
        font-weight: 750;
    }

    .metric-description {
        color: #64748b;
        font-size: 12px;
        margin-top: 5px;
    }

    /* Section headings */
    .section-title {
        font-size: 25px;
        font-weight: 750;
        color: #f8fafc;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    /* Prediction card */
    .prediction-card {
        padding: 30px;
        border-radius: 18px;
        background: linear-gradient(
            135deg,
            #172554,
            #1e293b
        );
        border: 1px solid #334155;
        text-align: center;
        margin-top: 20px;
    }

    .prediction-label {
        color: #94a3b8;
        font-size: 15px;
    }

    .prediction-value {
        color: #f8fafc;
        font-size: 42px;
        font-weight: 800;
        margin-top: 8px;
    }

    /* Info box */
    .info-box {
        padding: 18px;
        border-radius: 14px;
        background-color: #111827;
        border: 1px solid #263244;
        color: #cbd5e1;
        line-height: 1.6;
    }

    /* Hide Streamlit branding */
    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    """
    <div style="
        font-size:25px;
        font-weight:800;
        color:#f8fafc;
        margin-bottom:5px;">
        ⚡ Wind Turbine AI
    </div>

    <div style="
        color:#94a3b8;
        font-size:13px;
        margin-bottom:25px;">
        Machine Learning Analytics
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Analysis",
        "Model Analysis",
        "Prediction",
        "Dataset Explorer"
    ]
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    file_path = os.path.join(
        os.path.dirname(
            os.path.abspath(__file__)
        ),
        "Turbine_Data.csv"
    )

    data = pd.read_csv(file_path)

    # Convert timestamp
    data["Unnamed: 0"] = pd.to_datetime(
        data["Unnamed: 0"],
        errors="coerce"
    )

    # Time features
    data["Hour"] = data["Unnamed: 0"].dt.hour
    data["Month"] = data["Unnamed: 0"].dt.month

    # Keep timestamp separately
    data["Timestamp"] = data["Unnamed: 0"]

    data.drop(
        columns=["Unnamed: 0"],
        inplace=True
    )

    return data


df = load_data()


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

FEATURE_COLUMNS = [
    "WindSpeed",
    "WindDirection",
    "RotorRPM",
    "GeneratorRPM",
    "ReactivePower",
    "AmbientTemperatue",
    "BearingShaftTemperature",
    "GearboxBearingTemperature",
    "GearboxOilTemperature",
    "HubTemperature",
    "MainBoxTemperature",
    "Hour",
    "Month"
]

TARGET_COLUMN = "ActivePower"


# ============================================================
# DATA CLEANING
# ============================================================

df = df[
    FEATURE_COLUMNS +
    [TARGET_COLUMN] +
    ["Timestamp"]
]

df.dropna(inplace=True)

df.drop_duplicates(inplace=True)


# ============================================================
# OUTLIER REMOVAL
# ============================================================

numeric_columns = FEATURE_COLUMNS + [
    TARGET_COLUMN
]

Q1 = df[numeric_columns].quantile(0.25)

Q3 = df[numeric_columns].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR

upper_bound = Q3 + 1.5 * IQR

df_clean = df[
    ~(
        (
            df[numeric_columns] < lower_bound
        )
        |
        (
            df[numeric_columns] > upper_bound
        )
    ).any(axis=1)
].copy()


# ============================================================
# TRAINING DATA
# ============================================================

X = df_clean[FEATURE_COLUMNS]

y = df_clean[TARGET_COLUMN]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ============================================================
# MODELS
# ============================================================

linear_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        LinearRegression()
    )
])


polynomial_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "poly",
        PolynomialFeatures(
            degree=2,
            include_bias=False
        )
    ),
    (
        "model",
        LinearRegression()
    )
])


random_forest_model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)


# ============================================================
# TRAIN
# ============================================================

@st.cache_resource
def train_models(X_train, y_train):

    linear = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LinearRegression()
        )
    ])

    polynomial = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "poly",
            PolynomialFeatures(
                degree=2,
                include_bias=False
            )
        ),
        (
            "model",
            LinearRegression()
        )
    ])

    forest = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )

    linear.fit(
        X_train,
        y_train
    )

    polynomial.fit(
        X_train,
        y_train
    )

    forest.fit(
        X_train,
        y_train
    )

    return linear, polynomial, forest


linear_model, polynomial_model, random_forest_model = train_models(
    X_train,
    y_train
)


# ============================================================
# PREDICTIONS
# ============================================================

linear_prediction = linear_model.predict(X_test)

polynomial_prediction = polynomial_model.predict(X_test)

random_forest_prediction = random_forest_model.predict(X_test)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        actual,
        predicted
    )

    return mae, rmse, r2


linear_mae, linear_rmse, linear_r2 = calculate_metrics(
    y_test,
    linear_prediction
)

poly_mae, poly_rmse, poly_r2 = calculate_metrics(
    y_test,
    polynomial_prediction
)

rf_mae, rf_rmse, rf_r2 = calculate_metrics(
    y_test,
    random_forest_prediction
)


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">

        <div class="hero-title">
            ⚡ Wind Turbine AI Analytics
        </div>

        <div class="hero-subtitle">
            Machine Learning dashboard for analyzing turbine
            sensor data and predicting Active Power generation.
            Compare regression models, explore sensor relationships,
            and generate real-time predictions.
        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    DATASET RECORDS
                </div>

                <div class="metric-value">
                    {len(df_clean):,}
                </div>

                <div class="metric-description">
                    After preprocessing
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    INPUT FEATURES
                </div>

                <div class="metric-value">
                    {len(FEATURE_COLUMNS)}
                </div>

                <div class="metric-description">
                    Turbine sensor variables
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    RANDOM FOREST R²
                </div>

                <div class="metric-value">
                    {rf_r2:.3f}
                </div>

                <div class="metric-description">
                    Test set performance
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    RMSE
                </div>

                <div class="metric-value">
                    {rf_rmse:.2f}
                </div>

                <div class="metric-description">
                    Prediction error
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    results = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Polynomial Regression",
            "Random Forest"
        ],
        "MAE": [
            linear_mae,
            poly_mae,
            rf_mae
        ],
        "RMSE": [
            linear_rmse,
            poly_rmse,
            rf_rmse
        ],
        "R²": [
            linear_r2,
            poly_r2,
            rf_r2
        ]
    })

    col1, col2 = st.columns(2)

    with col1:

        st.dataframe(
            results.style.format({
                "MAE": "{:.2f}",
                "RMSE": "{:.2f}",
                "R²": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

    with col2:

        fig, ax = plt.subplots(
            figsize=(7, 4)
        )

        ax.bar(
            results["Model"],
            results["R²"]
        )

        ax.set_ylabel("R² Score")

        ax.set_title(
            "Model Comparison"
        )

        plt.xticks(
            rotation=15
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    # --------------------------------------------------------
    # ACTUAL VS PREDICTED
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Actual vs Predicted Power</div>',
        unsafe_allow_html=True
    )

    comparison = pd.DataFrame({
        "Actual": y_test.values[:200],
        "Predicted": random_forest_prediction[:200]
    })

    st.line_chart(
        comparison,
        height=400
    )


# ============================================================
# DATA ANALYSIS
# ============================================================

elif page == "Data Analysis":

    st.markdown(
        '<div class="section-title">Sensor Analysis</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # WIND SPEED VS POWER
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            df_clean["WindSpeed"],
            df_clean["ActivePower"],
            alpha=0.25
        )

        ax.set_xlabel(
            "Wind Speed"
        )

        ax.set_ylabel(
            "Active Power"
        )

        ax.set_title(
            "Wind Speed vs Active Power"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    # --------------------------------------------------------
    # WIND DIRECTION VS POWER
    # --------------------------------------------------------

    with col2:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            df_clean["WindDirection"],
            df_clean["ActivePower"],
            alpha=0.25
        )

        ax.set_xlabel(
            "Wind Direction"
        )

        ax.set_ylabel(
            "Active Power"
        )

        ax.set_title(
            "Wind Direction vs Active Power"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    # --------------------------------------------------------
    # ROTOR RPM VS POWER
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            df_clean["RotorRPM"],
            df_clean["ActivePower"],
            alpha=0.25
        )

        ax.set_xlabel(
            "Rotor RPM"
        )

        ax.set_ylabel(
            "Active Power"
        )

        ax.set_title(
            "Rotor RPM vs Active Power"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    # --------------------------------------------------------
    # GENERATOR RPM VS POWER
    # --------------------------------------------------------

    with col2:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            df_clean["GeneratorRPM"],
            df_clean["ActivePower"],
            alpha=0.25
        )

        ax.set_xlabel(
            "Generator RPM"
        )

        ax.set_ylabel(
            "Active Power"
        )

        ax.set_title(
            "Generator RPM vs Active Power"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    # --------------------------------------------------------
    # TEMPERATURE VS POWER
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            df_clean["GearboxOilTemperature"],
            df_clean["ActivePower"],
            alpha=0.25
        )

        ax.set_xlabel(
            "Gearbox Oil Temperature"
        )

        ax.set_ylabel(
            "Active Power"
        )

        ax.set_title(
            "Gearbox Oil Temperature vs Power"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    with col2:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            df_clean["HubTemperature"],
            df_clean["ActivePower"],
            alpha=0.25
        )

        ax.set_xlabel(
            "Hub Temperature"
        )

        ax.set_ylabel(
            "Active Power"
        )

        ax.set_title(
            "Hub Temperature vs Power"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    # --------------------------------------------------------
    # CORRELATION
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Feature Correlation</div>',
        unsafe_allow_html=True
    )

    correlation = df_clean[
        FEATURE_COLUMNS +
        [TARGET_COLUMN]
    ].corr()

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    image = ax.imshow(
        correlation,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(correlation.columns))
    )

    ax.set_yticks(
        range(len(correlation.columns))
    )

    ax.set_xticklabels(
        correlation.columns,
        rotation=90
    )

    ax.set_yticklabels(
        correlation.columns
    )

    fig.colorbar(
        image,
        ax=ax
    )

    ax.set_title(
        "Feature Correlation Matrix"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# MODEL ANALYSIS
# ============================================================

elif page == "Model Analysis":

    st.markdown(
        '<div class="section-title">Machine Learning Models</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    results = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Polynomial Regression",
            "Random Forest"
        ],
        "MAE": [
            linear_mae,
            poly_mae,
            rf_mae
        ],
        "RMSE": [
            linear_rmse,
            poly_rmse,
            rf_rmse
        ],
        "R²": [
            linear_r2,
            poly_r2,
            rf_r2
        ]
    })


    st.dataframe(
        results.style.format({
            "MAE": "{:.3f}",
            "RMSE": "{:.3f}",
            "R²": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Random Forest Feature Importance</div>',
        unsafe_allow_html=True
    )

    importance = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Importance": random_forest_model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=True
    )


    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(
        importance["Feature"],
        importance["Importance"]
    )

    ax.set_xlabel(
        "Importance"
    )

    ax.set_title(
        "Feature Importance"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


    # --------------------------------------------------------
    # RESIDUAL ANALYSIS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Residual Analysis</div>',
        unsafe_allow_html=True
    )

    residuals = (
        y_test.values -
        random_forest_prediction
    )


    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.scatter(
        random_forest_prediction,
        residuals,
        alpha=0.35
    )

    ax.axhline(
        y=0,
        linestyle="--"
    )

    ax.set_xlabel(
        "Predicted Active Power"
    )

    ax.set_ylabel(
        "Residual"
    )

    ax.set_title(
        "Random Forest Residual Plot"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


    # --------------------------------------------------------
    # ACTUAL VS PREDICTED
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Actual vs Predicted</div>',
        unsafe_allow_html=True
    )


    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.scatter(
        y_test,
        random_forest_prediction,
        alpha=0.35
    )

    minimum = min(
        y_test.min(),
        random_forest_prediction.min()
    )

    maximum = max(
        y_test.max(),
        random_forest_prediction.max()
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    ax.set_xlabel(
        "Actual Active Power"
    )

    ax.set_ylabel(
        "Predicted Active Power"
    )

    ax.set_title(
        "Random Forest: Actual vs Predicted"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# PREDICTION
# ============================================================

elif page == "Prediction":

    st.markdown(
        '<div class="section-title">Predict Active Power</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-box">

        Enter turbine sensor measurements below.
        The trained Random Forest model will estimate
        the Active Power generated by the turbine.

        </div>
        """,
        unsafe_allow_html=True
    )


    st.write("")


    # --------------------------------------------------------
    # INPUTS
    # --------------------------------------------------------

    input_data = {}

    col1, col2, col3 = st.columns(3)


    with col1:

        input_data["WindSpeed"] = st.number_input(
            "Wind Speed",
            value=float(
                df_clean["WindSpeed"].median()
            )
        )

        input_data["WindDirection"] = st.number_input(
            "Wind Direction",
            value=float(
                df_clean["WindDirection"].median()
            )
        )

        input_data["RotorRPM"] = st.number_input(
            "Rotor RPM",
            value=float(
                df_clean["RotorRPM"].median()
            )
        )

        input_data["GeneratorRPM"] = st.number_input(
            "Generator RPM",
            value=float(
                df_clean["GeneratorRPM"].median()
            )
        )

        input_data["ReactivePower"] = st.number_input(
            "Reactive Power",
            value=float(
                df_clean["ReactivePower"].median()
            )
        )


    with col2:

        input_data["AmbientTemperatue"] = st.number_input(
            "Ambient Temperature",
            value=float(
                df_clean["AmbientTemperatue"].median()
            )
        )

        input_data["BearingShaftTemperature"] = st.number_input(
            "Bearing Shaft Temperature",
            value=float(
                df_clean[
                    "BearingShaftTemperature"
                ].median()
            )
        )

        input_data["GearboxBearingTemperature"] = st.number_input(
            "Gearbox Bearing Temperature",
            value=float(
                df_clean[
                    "GearboxBearingTemperature"
                ].median()
            )
        )

        input_data["GearboxOilTemperature"] = st.number_input(
            "Gearbox Oil Temperature",
            value=float(
                df_clean[
                    "GearboxOilTemperature"
                ].median()
            )
        )


    with col3:

        input_data["HubTemperature"] = st.number_input(
            "Hub Temperature",
            value=float(
                df_clean["HubTemperature"].median()
            )
        )

        input_data["MainBoxTemperature"] = st.number_input(
            "Main Box Temperature",
            value=float(
                df_clean["MainBoxTemperature"].median()
            )
        )

        input_data["Hour"] = st.slider(
            "Hour",
            0,
            23,
            12
        )

        input_data["Month"] = st.slider(
            "Month",
            1,
            12,
            6
        )


    st.write("")


    if st.button(
        "⚡ Generate Prediction",
        use_container_width=True
    ):

        input_df = pd.DataFrame(
            [input_data]
        )

        prediction = random_forest_model.predict(
            input_df
        )[0]


        st.markdown(
            f"""
            <div class="prediction-card">

                <div class="prediction-label">
                    PREDICTED ACTIVE POWER
                </div>

                <div class="prediction-value">
                    {prediction:,.2f} kW
                </div>

                <div class="prediction-label">
                    Random Forest Regression
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":

    st.markdown(
        '<div class="section-title">Dataset Explorer</div>',
        unsafe_allow_html=True
    )


    st.write(
        "Explore the cleaned wind turbine dataset."
    )


    # --------------------------------------------------------
    # FILTER
    # --------------------------------------------------------

    selected_columns = st.multiselect(
        "Select columns to display",
        df_clean.columns.tolist(),
        default=[
            "Timestamp",
            "WindSpeed",
            "WindDirection",
            "ActivePower"
        ]
    )


    if selected_columns:

        st.dataframe(
            df_clean[selected_columns],
            use_container_width=True,
            height=500
        )


    # --------------------------------------------------------
    # SUMMARY STATISTICS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Statistical Summary</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        df_clean[
            FEATURE_COLUMNS +
            [TARGET_COLUMN]
        ].describe().T,
        use_container_width=True
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <br><br>

    <div style="
        text-align:center;
        color:#64748b;
        padding:20px;
        border-top:1px solid #1e293b;">

        Wind Turbine Active Power Prediction
        • Machine Learning Project

    </div>
    """,
    unsafe_allow_html=True
)

