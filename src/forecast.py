"""Day-ahead (24 h) forecasting of Tetouan city power load at 10-minute resolution.

Every feature is known at least 24 h before the target time, so there is no leakage:
lagged load (1 day, 1 day + 10 min, 2 days, 1 week), lagged weather (1 day), daily rolling stats
ending 24 h before, and calendar features. Split is chronological:
train Jan-Sep 2017, validation Oct 2017 (early stopping / model choice), test Nov-Dec 2017.

python -m src.forecast --csv "data/Tetuan City power consumption.csv" --target zone1
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DAY, WEEK = 144, 1008          # 10-minute steps
OUT = Path("results")


def load(csv):
    p = Path(csv)
    if p.exists():
        df = pd.read_csv(p)
    else:                                    # fallback: official UCI loader
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=849)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        if "DateTime" not in df.columns and ds.data.ids is not None:
            df.insert(0, "DateTime", ds.data.ids.iloc[:, 0])
    df.columns = [" ".join(c.split()).lower() for c in df.columns]   # normalise double spaces
    ren = {"datetime": "time", "temperature": "temp", "humidity": "hum", "wind speed": "wind",
           "general diffuse flows": "gdf", "diffuse flows": "df",
           "zone 1 power consumption": "zone1", "zone 2 power consumption": "zone2",
           "zone 3 power consumption": "zone3"}
    df = df.rename(columns=ren)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").set_index("time")
    df["total"] = df[["zone1", "zone2", "zone3"]].sum(axis=1)
    return df


def features(df, target):
    y = df[target]
    X = pd.DataFrame(index=df.index)
    for name, lag in [("lag_1d", DAY), ("lag_1d_10m", DAY + 1), ("lag_2d", 2 * DAY), ("lag_1w", WEEK)]:
        X[name] = y.shift(lag)
    past = y.shift(DAY)
    X["roll_mean_1d"] = past.rolling(DAY).mean()
    X["roll_max_1d"] = past.rolling(DAY).max()
    X["roll_std_1d"] = past.rolling(DAY).std()
    for w in ["temp", "hum", "wind", "gdf", "df"]:
        X[f"{w}_lag_1d"] = df[w].shift(DAY)
    idx = df.index
    minute_of_day = idx.hour * 60 + idx.minute
    X["tod_sin"], X["tod_cos"] = np.sin(2 * np.pi * minute_of_day / 1440), np.cos(2 * np.pi * minute_of_day / 1440)
    X["dow"] = idx.day_of_week
    X["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * idx.day_of_year / 365), np.cos(2 * np.pi * idx.day_of_year / 365)
    return X, y


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAPE": float(np.mean(np.abs((y - p) / y)) * 100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/Tetuan City power consumption.csv")
    ap.add_argument("--target", default="zone1", choices=["zone1", "zone2", "zone3", "total"])
    ap.add_argument("--train-end", default="2017-09-30 23:50")
    ap.add_argument("--val-end", default="2017-10-31 23:50")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    df = load(a.csv)
    X, y = features(df, a.target)
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X[ok], y[ok]
    tr, va, te = X.index <= a.train_end, (X.index > a.train_end) & (X.index <= a.val_end), X.index > a.val_end
    print(f"rows train={tr.sum()} val={va.sum()} test={te.sum()} | test {X.index[te][0]} -> {X.index[te][-1]}")

    preds, results, timing = {}, {}, {}
    preds["seasonal_naive_day"] = X.loc[te, "lag_1d"].values
    preds["seasonal_naive_week"] = X.loc[te, "lag_1w"].values

    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42)
    rf.fit(X[tr], y[tr]); preds["random_forest"] = rf.predict(X[te]); timing["random_forest_s"] = time.time() - t0

    t0 = time.time()
    device = "cuda" if xgb.build_info().get("USE_CUDA") else "cpu"
    params = dict(n_estimators=2000, learning_rate=0.03, max_depth=7, subsample=0.8, colsample_bytree=0.8,
                  early_stopping_rounds=100, eval_metric="mae", random_state=42, tree_method="hist")
    try:
        model = xgb.XGBRegressor(device=device, **params)
        model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    except xgb.core.XGBoostError:
        device = "cpu"; model = xgb.XGBRegressor(device="cpu", **params)
        model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    preds["xgboost"] = model.predict(X[te]); timing["xgboost_s"] = time.time() - t0

    y_te = y[te].values
    for k, p in preds.items():
        results[k] = metrics(y_te, p)
        print(f"{k:22s} MAE={results[k]['MAE']:9.1f}  RMSE={results[k]['RMSE']:9.1f}  MAPE={results[k]['MAPE']:5.2f}%")
    gain = 100 * (1 - results["xgboost"]["MAE"] / results["seasonal_naive_day"]["MAE"])
    print(f"XGBoost MAE is {gain:.1f}% lower than same-time-yesterday")

    summary = {"target": a.target, "horizon": "24 h ahead, 10-minute steps", "units": "kW (as in the UCI dataset)",
               "split": {"train_end": a.train_end, "val_end": a.val_end,
                         "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}},
               "test": results, "gain_vs_seasonal_naive_day_pct": gain,
               "xgboost_best_iteration": int(model.best_iteration), "xgboost_device_requested": device,
               "fit_time_s": timing, "features": list(X.columns)}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))

    # plots: one test week + feature importance
    wk = slice(0, 7 * DAY)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    t = X.index[te][wk]
    ax.plot(t, y_te[wk], label="actual", color="black", lw=1.2)
    ax.plot(t, preds["xgboost"][wk], label="XGBoost (24 h ahead)", lw=1)
    ax.plot(t, preds["seasonal_naive_day"][wk], label="same time yesterday", lw=1, ls="--")
    ax.set_ylabel(f"{a.target} load (kW)"); ax.legend(); ax.set_title("First test week")
    fig.tight_layout(); fig.savefig(OUT / "test_week.png", dpi=140); plt.close(fig)

    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6, 5)); imp.plot.barh(ax=ax); ax.set_title("XGBoost feature importance (gain)")
    fig.tight_layout(); fig.savefig(OUT / "feature_importance.png", dpi=140); plt.close(fig)
    print("Wrote results/metrics.json, test_week.png, feature_importance.png")


if __name__ == "__main__":
    main()
