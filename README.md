# Wind Turbine Performance Prediction Using Machine Learning

## Project Overview

This project focuses on predicting the electrical power output of wind turbines using Machine Learning regression techniques. It analyzes operational parameters such as wind speed, wind direction, theoretical power and timestamp information to understand turbine performance and estimate actual power generation.

The primary objective is to develop predictive models that can estimate **LV ActivePower (kW)** based on available turbine operating conditions.

The project demonstrates the application of data preprocessing, exploratory data analysis, feature analysis, regression modelling and model evaluation in the renewable energy domain.

## Objectives

- Analyze wind turbine operational data to identify patterns affecting power generation.
- Perform data preprocessing and exploratory data analysis.
- Investigate relationships between wind speed and actual power output.
- Develop and compare multiple Machine Learning regression models.
- Evaluate predictive performance using standard regression metrics.
- Build an interactive interface to visualize predictions and model performance.

## Dataset Description

The project uses a wind turbine performance dataset containing approximately 118K+ records and 25 attributes.

Important variables include:

| Feature | Description |
|---|---|
| DateTime | Date and time of turbine observation |
| WindSpeed | Recorded wind speed |
| TheoreticalPower | Theoretical power generated under given conditions |
| WindDirection | Wind direction |
| LV ActivePower | Actual electrical power output (target variable) |

**Target Variable:** LV ActivePower (kW)

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Application Development:** Streamlit
- **Development Environment:** Jupyter Notebook

## Machine Learning Models

The following regression approaches are explored:

1. Linear Regression
2. Polynomial Regression
3. Random Forest Regression

The models are used to investigate how different regression techniques capture relationships between turbine operating conditions and actual power generation.

## Model Evaluation

The models are evaluated using:

- **Mean Absolute Error (MAE):** Measures the average absolute prediction error.
- **Root Mean Squared Error (RMSE):** Measures prediction error while penalizing larger errors.
- **R² Score:** Measures the proportion of variance explained by the model.

These metrics help compare model performance and understand predictive accuracy.

## Project Workflow

1. Dataset collection and loading.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Feature analysis and selection.
5. Training and testing regression models.
6. Model evaluation and comparison.
7. Interactive visualization using Streamlit.

## Interactive Dashboard

The project includes a Streamlit-based application to present wind turbine performance analysis and prediction results in an interactive format.

## Applications

- Wind energy production analysis.
- Turbine performance monitoring.
- Understanding wind speed and power generation relationships.
- Supporting data-driven renewable energy analysis.

## Future Improvements

- Incorporate time-series forecasting techniques.
- Explore advanced ensemble learning algorithms.
- Perform hyperparameter optimization.
- Investigate turbine efficiency and anomaly detection.
- Integrate real-time turbine monitoring data.

## Author

**Pallavi Kaushik**

M.Sc. Industrial Mathematics and Computer Applications

**Areas of Interest:** Machine Learning | Data Science | Predictive Analytics | Renewable Energy

---

*This project is developed for academic and practical exploration of Machine Learning applications in renewable energy systems.*
