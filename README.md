# ⚡ Wind Turbine Power Forecasting (Time Series)

Forecasts a wind turbine's active power (kW) **10 minutes, 1 hour and 3 hours ahead** from 10-minute SCADA readings. The project uses lag features, rolling statistics and walk-forward validation, and compares every model against a persistence baseline.

## Contents

[Problem](#problem) · [Key findings](#key-findings) · [Results](#results) · [Method](#method) · [Data leakage fixed](#data-leakage-found-and-fixed) · [Limitations](#limitations) · [Project structure](#project-structure) · [Run it](#run-it) · [Next steps](#next-steps)

## Problem

Wind farms need to know how much power a turbine will produce soon, to plan grid supply and maintenance. This project asks: **given the last few hours of readings, how well can we forecast the next 10 minutes, 1 hour and 3 hours of output?**

**Key terms**
- **Forecast horizon:** how far ahead we predict.
- **Persistence baseline:** the simplest forecast, "power later = power now". A model is only useful if it beats this.
- **Walk-forward validation:** train on a growing slice of the past, test on the next slice, and repeat.

## Key findings

- Forecasting gets harder as the horizon grows, and models help most at longer horizons.
- At 10 minutes, persistence is almost as good as any model.
- At 3 hours, the best model cuts RMSE by about 35% compared with persistence.
- A wind-speed forecast as an extra input lifts R² to about 0.98 at every horizon, which shows how valuable weather forecasts are.
- An early version scored R² of 0.999 because of **data leakage**. Finding and fixing it was the most important lesson of the project.

## Results

Test set = the last 20% of the timeline (roughly the last four months, ending March 2020). Scenario A is a pure forecast.

| Horizon | Persistence R² | Best model | Best R² | RMSE reduction vs persistence |
|---|---|---|---|---|
| 10 min | 0.936 | Random Forest | 0.941 | about 4% |
| 1 hour | 0.683 | Gradient Boosting (tuned) | 0.767 | about 14% |
| 3 hours | 0.064 | Random Forest | 0.602 | about 35% |

**Scenario B** adds a wind-speed forecast for the target time as an input and reaches R² of about 0.98 at every horizon. This is an **upper bound**: the actual future wind speed stands in for a real weather forecast.

## Figures

"C:\Users\palla\OneDrive\Pictures\Screenshots\Screenshot 2026-12-15 121031.png"
"C:\Users\palla\OneDrive\Pictures\Screenshots\Screenshot 2026-12-16 180044.png"
"C:\Users\palla\OneDrive\Pictures\Screenshots\Screenshot 2026-12-16 180154.png"
"C:\Users\palla\OneDrive\Pictures\Screenshots\Screenshot 2026-12-16 180214.png"
"C:\Users\palla\OneDrive\Pictures\Screenshots\Screenshot 2026-12-16 180234.png"
"C:\Users\palla\OneDrive\Pictures\Screenshots\Screenshot 2026-12-16 180258.png"
"C:\Users\palla\OneDrive\Pictures\Screenshots\Screenshot 2026-12-16 180312.png"
"C:\Users\palla\OneDrive\Pictures\Screenshots\Screenshot 2026-12-16 180342.png"

## Method

1. **Regular time grid:** the data is reindexed to exact 10-minute steps. Missing readings stay as gaps, so a lag always means exactly 10 minutes.
2. **Features** (all use data up to time *t* only):
   - lags of power (0, 1, 2, 3, 6, 12 and 36 steps) and of wind speed (0, 1, 2 and 6 steps)
   - rolling wind speed mean (1 h and 3 h), wind speed standard deviation (1 h) and rolling power mean (1 h)
   - ambient temperature, plus sine/cosine encodings of wind direction, hour of day and month
3. **Target:** active power at *t* + horizon.
4. **Chronological split:** first 80% for training, last 20% for testing, with a gap equal to the horizon so no training label overlaps the test period.
5. **Models:** Ridge (autoregressive), Random Forest and Gradient Boosting, the last tuned with `GridSearchCV` and `TimeSeriesSplit`.
6. **Evaluation:** MAE, RMSE and R² on the untouched test set, plus walk-forward validation on the training period.

## Data leakage: found and fixed

An early version of this project scored R² of about 0.999. It used sensor readings (rotor and generator RPM, reactive power, gearbox and bearing temperatures) that are *effects* of power generation, together with a random train/test split. A real forecaster cannot know those values in advance, so the score was inflated.

The final pipeline uses only information that is available at forecast time, and splits the data in time order.

## Limitations

- In walk-forward validation at the 1-hour horizon, the model beats persistence on RMSE in 4 of 5 folds, but only by a small margin, and not on MAE. The data covers about two years with strong seasons, so short-horizon gains are not consistent.
- The data comes from a single turbine, so the results may not carry over to other sites.
- Scenario B assumes a perfect wind forecast, so its scores are optimistic.

## Project structure

```
wind-turbine-power-forecasting/
├── app/streamlit_app.py                       # interactive dashboard
├── data/Turbine_Data.csv                      # 10-minute SCADA readings
├── notebooks/
│   ├── 01_wind_power_forecasting.ipynb        # full analysis, outputs included
│   └── 02_simple_version_for_learning.ipynb   # shorter step-by-step version
├── assets/                                    # figures used in this README
├── docs/index.html                            # animated showcase page
├── models/                                    # saved models (git-ignored)
├── requirements.txt
└── LICENSE
```

The dashboard has five pages: Dashboard, Forecast Explorer (pick a horizon, model and date range), Data Analysis, Model Analysis and Dataset Explorer.

## Run it

```bash
git clone https://github.com/pallavikaushik74-afk/wind-turbine-power-forecasting.git
cd wind-turbine-power-forecasting

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app/streamlit_app.py   # the first load trains the models, about 1 minute

pip install jupyter                  # then open the notebooks folder
jupyter notebook
```

## Data

`data/Turbine_Data.csv` contains 10-minute turbine readings from January 2018 to March 2020 (about 118K rows before cleaning), including active power, wind speed, wind direction and ambient temperature.

<!-- TODO: add the dataset source link and licence here, for example: Source: [name](URL), licence: ... -->

## Tech stack

Python · Pandas · NumPy · scikit-learn · Matplotlib · Streamlit

## Next steps

- Add lagged turbine sensor readings as inputs (valid for forecasting, unlike same-time sensors)
- Replace the actual future wind speed in Scenario B with a real numerical weather forecast
- Train on more years of data to capture seasonality better
- Add prediction intervals to show forecast uncertainty

## Author

**Pallavi Kaushik** · MSc Industrial Mathematics and Computer Applications, SPPU · [GitHub](https://github.com/pallavikaushik74-afk)
