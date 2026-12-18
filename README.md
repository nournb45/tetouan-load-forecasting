# Day-Ahead Electricity Demand Forecasting, Tetouan City

**On the Nov–Dec 2017 test period, the best model chosen on validation (a tuned XGBoost) did not beat the "same time last week" baseline: skill −0.9% (899.6 vs 891.2 kW MAE). Across three rolling test windows (Sep, Oct, Nov–Dec), the same model averages +21.9% ± 19.8 skill, so whether it wins depends strongly on the period.**

A grid operator plans tomorrow's supply today. This project forecasts the load of one Tetouan distribution zone (Zone 1) **24 hours ahead at 10-minute resolution** and checks honestly whether machine learning beats the simplest rules an operator could use: "tomorrow looks like today" and "tomorrow looks like the same day last week".

![First test week: actual load, same time last week, and the model selected on validation](results/test_week.png)

## Data
- **Power Consumption of Tetouan City**, UCI Machine Learning Repository (id 849). 52,416 records at 10-minute steps for 2017: three zone loads plus temperature, humidity, wind speed and two solar diffuse-flow measurements.
- Salam, A. & El Hibaoui, A. (2018). *Power Consumption of Tetouan City* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5B034
- **Licence: CC BY 4.0.** The raw CSV is not committed. Download it from https://archive.ics.uci.edu/dataset/849 into `data/`, or let the script fetch it with `ucimlrepo`.

## Method
- **Target:** Zone 1 load (`--target` also accepts zone2, zone3, total).
- **Chronological split:** train Jan–Sep, validation Oct, test Nov–Dec. No shuffling.
- **Skill score (headline metric):** % MAE improvement over "same time last week", `100 × (1 − MAE_model / MAE_last_week)`. Positive = better than the baseline.
- **Every choice is made on validation only:** feature set, direct vs residual target, XGBoost `max_depth` (4, 6, 8) and `learning_rate` (0.03, 0.1), number of trees (early stopping, up to 3,000), and the blend weight. The test period is scored once, at the end, for every model, and all of them are reported.

### Features (no leakage)
- **Load lags:** 1 day, 1 day + 10 min, 2 days, 1 week; the previous day's mean, max and std (window ending 24 h before the target).
- **Weather from 24 h earlier** (temperature, humidity, wind, two diffuse flows).
- **Calendar of the target time:** time of day and hour (sin/cos), minute of day, day of week (integer and sin/cos), weekend flag, day of year (sin/cos).
- **Holidays:** holiday flag, day before / day after a holiday, and whether the day 1 day ago and 1 week ago (where the lags come from) was a holiday.
- **Leakage check:** every load and weather input is at least 144 steps (24 h) old. The pipeline asserts this on every run, and `tests/check_leakage.py` also verifies it empirically: a shock injected at one time step changes no feature before 144 steps later. Calendar and holiday flags describe the target date itself, which is known in advance.

Moroccan public holidays used (2017). Religious holidays follow the lunar calendar and the official announcement, so their dates are **approximate (± 1 day)**:

| Date | Holiday | Type |
|---|---|---|
| 1 Jan | New Year's Day | fixed |
| 11 Jan | Proclamation of Independence Manifesto | fixed |
| 1 May | Labour Day | fixed |
| 26–27 Jun | Eid al-Fitr | religious, approximate |
| 30 Jul | Throne Day | fixed |
| 14 Aug | Oued Ed-Dahab Day | fixed |
| 20 Aug | Revolution of the King and the People | fixed |
| 21 Aug | Youth Day | fixed |
| 1–2 Sep | Eid al-Adha | religious, approximate |
| 22 Sep | Islamic New Year 1439 | religious, approximate |
| 6 Nov | Green March | fixed |
| 18 Nov | Independence Day | fixed |
| 1 Dec | Mawlid (Prophet's birthday) | religious, approximate |

### Models
- **Baselines:** same time yesterday; same time last week (the reference).
- **Random Forest** and **XGBoost** with the original settings of this project (not tuned, original features), kept for comparison.
- **XGBoost direct, tuned:** predicts the load.
- **XGBoost residual, tuned:** predicts *load − same time last week*, then adds last week's value back.
- **Blend:** `w × best tuned XGBoost + (1 − w) × same time last week`, with `w` from 0.0 to 1.0 in steps of 0.1, chosen on validation.

## Results
All numbers are copied from [`results/metrics.json`](results/metrics.json). MAE and RMSE in kW. Validation = Oct 2017 (4,464 points), test = Nov–Dec 2017 (8,640 points).

| Model | Val MAE | Val RMSE | Val MAPE | Val skill | Test MAE | Test RMSE | Test MAPE | **Test skill** |
|---|---|---|---|---|---|---|---|---|
| Same time yesterday | 1115.9 | 1546.8 | 3.50% | +27.1% | 977.3 | 1468.2 | 3.42% | **-9.7%** |
| Same time last week (reference) | 1529.8 | 2063.6 | 4.80% | +0.0% | 891.2 | 1229.0 | 3.16% | **+0.0%** |
| Random Forest (original settings) | 989.6 | 1337.2 | 3.03% | +35.3% | 956.4 | 1276.3 | 3.52% | **-7.3%** |
| XGBoost (original settings) | 979.5 | 1315.7 | 3.02% | +36.0% | 943.3 | 1251.7 | 3.43% | **-5.8%** |
| **XGBoost direct, tuned** (selected on validation) | 964.4 | 1300.8 | 2.98% | +37.0% | 899.6 | 1189.1 | 3.21% | **-0.9%** |
| XGBoost residual, tuned | 1092.1 | 1459.8 | 3.39% | +28.6% | 955.6 | 1241.7 | 3.47% | **-7.2%** |
| Blend (XGBoost + last week) | 964.4 | 1300.8 | 2.98% | +37.0% | 899.6 | 1189.1 | 3.21% | **-0.9%** |

- **Selected on validation:** XGBoost direct with the full feature set (calendar and holidays), `max_depth` 8, `learning_rate` 0.03, early stopping at best iteration 188.
- **Blend:** validation chose `w = 1.0`, so the blend is identical to the tuned direct XGBoost.
- **Validation scores of tuned models are optimistic:** October was used for early stopping, tuning and the blend weight. Only the test columns are unbiased.
- The tuned XGBoost has the lowest **test RMSE** (1189.1 vs 1229.0), but on MAE, the metric used for every decision and for the skill score, the weekly baseline still wins.

### Rolling-origin check
The full procedure (fit, choose everything on the next month, then test once) repeated on three windows: train to Jul / validate Aug / test Sep; train to Aug / validate Sep / test Oct; and the main split above. Test skill vs same time last week:

| Model | Test Sep | Test Oct | Test Nov–Dec | Mean ± std |
|---|---|---|---|---|
| Same time yesterday | +28.4% | +27.1% | -9.7% | +15.3% ± 21.6 |
| Same time last week (reference) | +0.0% | +0.0% | +0.0% | +0.0% ± 0.0 |
| Random Forest (original settings) | +38.7% | +18.2% | -7.3% | +16.5% ± 23.0 |
| XGBoost (original settings) | +35.4% | +23.7% | -5.8% | +17.8% ± 21.3 |
| XGBoost direct, tuned | +34.2% | +32.3% | -0.9% | +21.9% ± 19.8 |
| XGBoost residual, tuned | +5.3% | +13.6% | -7.2% | +3.9% ± 10.5 |
| Blend (XGBoost + last week) | +34.2% | +32.3% | -0.9% | +21.9% ± 19.8 |

The tuned direct XGBoost was the model selected on validation in all three windows. Three windows is a small sample: read the ± as "the result swings a lot", not as a confidence interval.

![Test error by day of week](results/error_by_dow.png)
![Feature importance of the selected model](results/feature_importance.png)

## What changed and why
1. **Before:** the original XGBoost lost to "same time last week" on the test period (skill −5.8%), and only test metrics were saved, so nothing could be checked on validation.
2. **Changes:** validation metrics for every model; cyclical calendar features and Moroccan holiday flags; a residual XGBoost that predicts the change from last week; a small validation grid for XGBoost; a validation-chosen blend with the weekly baseline; a rolling-origin check.
3. **Result:** on the Nov–Dec test, the selected model improved from −5.8% to **−0.9% skill, which is still slightly worse than the weekly baseline**. It does beat the baseline by a wide margin when tested on September and October.
   - The calendar/holiday feature set won on validation, but only narrowly over the original features. October contains no public holiday, so validation could not really test the holiday flags.
   - The residual model lost in every grid setting on validation and lost on test.
   - The blend weight came out as 1.0, so blending added nothing on this validation month.

**Why "same time last week" is so hard to beat in Nov–Dec, and the main remaining error sources.** These are observations from the data and the plots, not computed metrics:
- The weekly baseline is excellent when one week looks like the next, which is the case for most of mid-November to December. It fails when the load level or daily shape shifts, as around Eid al-Adha and the end of summer (early September) and during a sharp load drop in late October. That is where the ML models gain, and why the Sep and Oct test windows look so different from Nov–Dec.
- The same late-October drop makes "same time last week" unusually bad on the validation month. Validation therefore favoured models that lean less on the weekly lag: the residual target and every blend weight below 1.0 lost there. With a single validation month, these choices depend on what happened in that month.
- In the first test week, both the baseline and the model mostly sit above the actual load: the load was still falling, and both carry last week's or yesterday's higher level.
- By weekday, the model clearly beats the weekly baseline only on Mondays and Wednesdays. On Tuesday, Thursday, Friday, Saturday and Sunday the weekly baseline is as accurate or more accurate. The model's worst day is Friday, and 1 December (Mawlid) was a Friday.
- The load lags dominate the feature importance. Calendar and holiday features add a little, and weather from 24 h earlier adds almost nothing.

**What I learned:** Beating a good seasonal baseline is harder than beating a weak one, and the answer depends on the period you test on. My first XGBoost beat "same time yesterday" but lost to "same time last week". Holiday and calendar features, tuning on validation and a residual variant brought the gap on Nov–Dec down from −5.8% to −0.9% skill, but did not close it. The rolling-origin check changed how I read that result: the same model is about a third better than the weekly baseline in September and October, when the load level shifts after summer and around Eid al-Adha, and slightly worse in the calm weeks of November and December, when last week's curve is almost a perfect forecast. I also learned to distrust a single validation month: October happened to contain an unusual drop, and that shaped every choice. The residual model, which I expected to help, lost because it inherits last week's errors exactly when last week is a poor guide. Next, I would use weather forecasts instead of yesterday's weather, add a Ramadan flag and more years of data, and select models across several validation windows instead of one.

## Limitations
- One city zone, one year, one validation month. The test covers only Nov–Dec, so summer peaks are not tested.
- October (validation) has no public holiday, so the holiday features were chosen without a holiday to check them on. The religious holiday dates are approximate.
- No Ramadan flag. Ramadan 2017 (late May to late June) falls in the training period and shifts the daily load shape.
- Real day-ahead planning would use **weather forecasts** for tomorrow. Here, weather from 24 h earlier stands in, which is a conservative choice.
- The Random Forest is not tuned and uses only the original features.
- One random seed and point forecasts only, with no prediction intervals. XGBoost was trained on an NVIDIA GPU (CUDA); a CPU-only run may differ slightly in the last digits.

## How to run
**Requirements: Python 3.12** (exact package versions in `requirements.txt`).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**One command** reproduces `results/metrics.json` and the plots (the CSV must be at `data/Tetuan City power consumption.csv`, otherwise it is fetched with `ucimlrepo`):
```powershell
.venv\Scripts\python.exe -m src.forecast
```
It takes about 2 minutes with an NVIDIA GPU (RTX 5050 Laptop) and longer on CPU. `--no-rolling` skips the two extra windows, but then `metrics.json` will not contain the rolling-origin results.

Leakage check (exit code 0 = pass):
```powershell
.venv\Scripts\python.exe -m tests.check_leakage
```

Offline pipeline check without the real data: `.venv\Scripts\python.exe tests/make_synthetic.py data/_synthetic.csv`, then `.venv\Scripts\python.exe -m src.forecast --csv data/_synthetic.csv` (meaningless numbers by design; re-run on the real CSV afterwards, because it overwrites `results/`).
