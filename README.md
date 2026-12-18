# Day-Ahead Electricity Demand Forecasting, Tetouan City

**24-hour-ahead forecast of city power load at 10-minute resolution: on Nov–Dec 2017, XGBoost reaches 943.3 kW MAE (3.43% MAPE), 3.5% lower than a same-time-yesterday baseline, but a same-time-last-week baseline is still best at 891.2 kW MAE (3.16% MAPE).**

A grid operator plans tomorrow's supply today. This project forecasts the load of one Tetouan distribution zone **24 hours ahead** and checks honestly whether machine learning beats the simplest rule an operator could use: "tomorrow will look like today".

## Data
- **Power Consumption of Tetouan City**, UCI Machine Learning Repository (id 849). 52,416 records at 10-minute steps for 2017: three zone loads plus temperature, humidity, wind speed and two solar diffuse-flow measurements.
- Salam, A. & El Hibaoui, A. (2018). *Power Consumption of Tetouan City* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5B034
- **Licence: CC BY 4.0.** The raw CSV is not committed. Download it from https://archive.ics.uci.edu/dataset/849 into `data/`, or let the script fetch it with `ucimlrepo`.

## Method
- **Target:** Zone 1 load (`--target` also accepts zone2, zone3, total).
- **No leakage:** every feature is at least 24 h old at prediction time. That means load lags (1 day, 1 day + 10 min, 2 days, 1 week), the previous day's mean/max/std, weather from 24 h earlier, and calendar features (time of day, weekday, weekend, day of year as sine/cosine).
- **Chronological split:** train Jan–Sep, validation Oct (XGBoost early stopping), test Nov–Dec. No shuffling.
- **Baselines first:** same time yesterday, and same time last week.
- **Models:** Random Forest (300 trees) and XGBoost (histogram trees, early stopping on validation MAE).
- **Metrics:** MAE, RMSE and MAPE on the untouched test period.

## Results (from `results/metrics.json`)
| Model (test: Nov–Dec 2017) | MAE (kW) | RMSE (kW) | MAPE |
|---|---|---|---|
| Same time yesterday | 977.3 | 1468.2 | 3.42% |
| **Same time last week** | **891.2** | **1229.0** | **3.16%** |
| Random Forest | 956.4 | 1276.3 | 3.52% |
| XGBoost | 943.3 | 1251.7 | 3.43% |

![First test week](results/test_week.png)
![Feature importance](results/feature_importance.png)

**What I learned:** Checking the baselines first was the most useful step. XGBoost beats "same time yesterday", but the even simpler "same time last week" rule beats both tree models on all three metrics (891.2 vs 943.3 kW MAE). So most of what this load does tomorrow is already in last week's curve. The feature importances tell the same story: the load lags (1 day, 1 week, 2 days, 1 day + 10 min) carry almost all the gain, and weather from 24 h earlier adds very little. In the first test week the model follows the daily shape well, but it mostly sits above the actual load, and its largest misses come around the switch from Sunday to Monday. My next steps would be to predict the difference from last week's value instead of the raw load, and to add holiday flags and weather forecasts rather than yesterday's weather.

## How to run
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
python -m src.forecast --csv "data/Tetuan City power consumption.csv" --target zone1
```
Runs on CPU in about a minute. Offline pipeline check: `python tests/make_synthetic.py data/_synthetic.csv`, then `--csv data/_synthetic.csv` (meaningless numbers by design).

## Limitations
- One city, one year. The test covers only Nov–Dec, so summer peaks are not tested.
- Real day-ahead planning would use **weather forecasts** for tomorrow. Here, weather from 24 h earlier stands in, which is a conservative choice.
- No holiday calendar (Moroccan public holidays and Ramadan shift the daily load shape). This is the clearest next improvement.
- Point forecasts only, with no prediction intervals.
