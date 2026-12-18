"""Day-ahead (24 h) forecasting of Tetouan city power load at 10-minute resolution.

Every load or weather input is at least 24 h (144 steps) old at the target time, so there is
no leakage; calendar and holiday flags describe the target timestamp itself, which is known
in advance. check_no_leakage() asserts this on every run.

Split is chronological: train Jan-Sep 2017, validation Oct 2017, test Nov-Dec 2017.
Every modelling choice (feature set, direct vs residual target, XGBoost depth and learning
rate, number of trees via early stopping, blend weight) is made on the validation month only.
The test period is scored once, at the end, for every model.

The same procedure is repeated on two earlier windows (rolling origin) to show how stable
the skill score is.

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
MIN_LAG = DAY                  # every observed input must be at least this many steps old
OUT = Path("results")

# Moroccan public holidays in 2017. The religious dates follow the lunar calendar and the
# official moon-sighting announcement, so they are approximate (+/- 1 day).
HOLIDAYS_FIXED = {
    "2017-01-01": "New Year's Day",
    "2017-01-11": "Proclamation of Independence Manifesto",
    "2017-05-01": "Labour Day",
    "2017-07-30": "Throne Day",
    "2017-08-14": "Oued Ed-Dahab Day",
    "2017-08-20": "Revolution of the King and the People",
    "2017-08-21": "Youth Day",
    "2017-11-06": "Green March",
    "2017-11-18": "Independence Day",
}
HOLIDAYS_RELIGIOUS_APPROX = {
    "2017-06-26": "Eid al-Fitr (day 1)",
    "2017-06-27": "Eid al-Fitr (day 2)",
    "2017-09-01": "Eid al-Adha (day 1)",
    "2017-09-02": "Eid al-Adha (day 2)",
    "2017-09-22": "Islamic New Year 1439",
    "2017-12-01": "Mawlid (Prophet's birthday)",
}
HOLIDAYS = {**HOLIDAYS_FIXED, **HOLIDAYS_RELIGIOUS_APPROX}

# Minimum age, in 10-minute steps, of the observed data behind each lagged feature.
# Rolling stats cover the 144 steps ending at t - 144, so their newest point is 144 steps old.
LAG_STEPS = {"lag_1d": DAY, "lag_1d_10m": DAY + 1, "lag_2d": 2 * DAY, "lag_1w": WEEK,
             "roll_mean_1d": DAY, "roll_max_1d": DAY, "roll_std_1d": DAY,
             **{f"{w}_lag_1d": DAY for w in ["temp", "hum", "wind", "gdf", "df"]}}
# Features computed from the target timestamp only (known in advance, no observed data).
CALENDAR_V1 = ["tod_sin", "tod_cos", "dow", "is_weekend", "doy_sin", "doy_cos"]
CALENDAR_V2 = ["hour_sin", "hour_cos", "minute_of_day", "dow_sin", "dow_cos",
               "is_holiday", "is_day_before_holiday", "is_day_after_holiday",
               "holiday_1d_ago", "holiday_1w_ago"]
FEATURES_V1 = list(LAG_STEPS) + CALENDAR_V1          # the original feature set, original order
FEATURES_V2 = FEATURES_V1 + CALENDAR_V2              # + hour/weekday cycles and holidays

XGB_GRID = [(d, lr) for d in (4, 6, 8) for lr in (0.03, 0.1)]
BLEND_WEIGHTS = [round(0.1 * i, 1) for i in range(11)]
BASELINES = ["seasonal_naive_day", "seasonal_naive_week"]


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


def holiday_flags(idx):
    day = idx.normalize()
    hol = pd.DatetimeIndex(pd.to_datetime(list(HOLIDAYS)))
    is_hol = day.isin(hol)
    prev_hol = (day - pd.Timedelta(days=1)).isin(hol)
    return {"is_holiday": is_hol.astype(int),
            "is_day_before_holiday": ((day + pd.Timedelta(days=1)).isin(hol) & ~is_hol).astype(int),
            "is_day_after_holiday": (prev_hol & ~is_hol).astype(int),
            "holiday_1d_ago": prev_hol.astype(int),          # the day the 1-day lag comes from
            "holiday_1w_ago": (day - pd.Timedelta(days=7)).isin(hol).astype(int)}  # 1-week lag's day


def features(df, target):
    y = df[target]
    X = pd.DataFrame(index=df.index)
    for name in ["lag_1d", "lag_1d_10m", "lag_2d", "lag_1w"]:
        X[name] = y.shift(LAG_STEPS[name])
    past = y.shift(DAY)
    X["roll_mean_1d"] = past.rolling(DAY).mean()
    X["roll_max_1d"] = past.rolling(DAY).max()
    X["roll_std_1d"] = past.rolling(DAY).std()
    for w in ["temp", "hum", "wind", "gdf", "df"]:
        X[f"{w}_lag_1d"] = df[w].shift(LAG_STEPS[f"{w}_lag_1d"])
    idx = df.index
    minute_of_day = idx.hour * 60 + idx.minute
    X["tod_sin"], X["tod_cos"] = np.sin(2 * np.pi * minute_of_day / 1440), np.cos(2 * np.pi * minute_of_day / 1440)
    X["dow"] = idx.day_of_week
    X["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * idx.day_of_year / 365), np.cos(2 * np.pi * idx.day_of_year / 365)
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    X["minute_of_day"] = minute_of_day
    X["dow_sin"], X["dow_cos"] = np.sin(2 * np.pi * idx.day_of_week / 7), np.cos(2 * np.pi * idx.day_of_week / 7)
    for k, v in holiday_flags(idx).items():
        X[k] = v
    return X[FEATURES_V2], y


def check_no_leakage(X):
    """Every column must be either a registered lag of >= 144 steps or a calendar feature."""
    assert all(lag >= MIN_LAG for lag in LAG_STEPS.values()), f"lag under {MIN_LAG} steps: {LAG_STEPS}"
    unknown = set(X.columns) - set(LAG_STEPS) - set(CALENDAR_V1) - set(CALENDAR_V2)
    assert not unknown, f"unregistered features (lag unknown): {sorted(unknown)}"
    return min(LAG_STEPS.values())


def metrics(y, p):
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)   # XGBoost predicts float32
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAPE": float(np.mean(np.abs((y - p) / y)) * 100)}


def make_splits(index, train_end, val_end, test_end=None):
    tr = index <= train_end
    va = (index > train_end) & (index <= val_end)
    te = index > val_end
    if test_end is not None:
        te &= index <= test_end
    return tr, va, te


def pick_device():
    if not xgb.build_info().get("USE_CUDA"):
        return "cpu"
    try:
        xgb.XGBRegressor(device="cuda", n_estimators=2).fit(np.random.rand(64, 3), np.random.rand(64))
        return "cuda"
    except xgb.core.XGBoostError:
        return "cpu"


def fit_xgb(Xtr, ytr, Xva, yva, depth, lr, device, n_estimators=3000):
    m = xgb.XGBRegressor(n_estimators=n_estimators, learning_rate=lr, max_depth=depth, subsample=0.8,
                         colsample_bytree=0.8, early_stopping_rounds=100, eval_metric="mae",
                         random_state=42, tree_method="hist", device=device)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    m.set_params(device="cpu")      # inputs are pandas on the CPU: predict there, no device-mismatch fallback
    return m


def run_fold(X, y, tr, va, te, device):
    """Fit every model on train, make every choice on validation, then score val and test."""
    t_start = time.time()
    y_tr, y_va, y_te = y[tr].values, y[va].values, y[te].values
    week = {"tr": X.loc[tr, "lag_1w"].values, "va": X.loc[va, "lag_1w"].values, "te": X.loc[te, "lag_1w"].values}
    pv, pt, config, xgb_models = {}, {}, {}, {}

    for name, col in [("seasonal_naive_day", "lag_1d"), ("seasonal_naive_week", "lag_1w")]:
        pv[name], pt[name] = X.loc[va, col].values, X.loc[te, col].values
        config[name] = {"rule": f"load at the same time {'yesterday' if col == 'lag_1d' else 'last week'}"}

    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42)
    rf.fit(X.loc[tr, FEATURES_V1], y_tr)
    pv["random_forest"], pt["random_forest"] = rf.predict(X.loc[va, FEATURES_V1]), rf.predict(X.loc[te, FEATURES_V1])
    config["random_forest"] = {"features": "v1", "n_estimators": 300, "min_samples_leaf": 3,
                               "note": "original settings, not tuned"}

    # Original XGBoost (previous version of this project), kept unchanged for comparison.
    m = fit_xgb(X.loc[tr, FEATURES_V1], y_tr, X.loc[va, FEATURES_V1], y_va, 7, 0.03, device, n_estimators=2000)
    pv["xgboost_original"], pt["xgboost_original"] = m.predict(X.loc[va, FEATURES_V1]), m.predict(X.loc[te, FEATURES_V1])
    config["xgboost_original"] = {"target": "direct", "features": "v1", "max_depth": 7, "learning_rate": 0.03,
                                  "best_iteration": int(m.best_iteration), "note": "original settings, not tuned"}
    xgb_models["xgboost_original"] = (m, FEATURES_V1)

    # Tuning on validation: feature set x depth x learning rate, trees by early stopping.
    tuning = []
    for kind in ("direct", "residual"):
        off_tr = week["tr"] if kind == "residual" else 0.0
        off_va = week["va"] if kind == "residual" else 0.0
        best = None
        for fs, cols in (("v1", FEATURES_V1), ("v2", FEATURES_V2)):
            for depth, lr in XGB_GRID:
                m = fit_xgb(X.loc[tr, cols], y_tr - off_tr, X.loc[va, cols], y_va - off_va, depth, lr, device)
                val_mae = metrics(y_va, m.predict(X.loc[va, cols]) + off_va)["MAE"]
                row = {"target": kind, "features": fs, "max_depth": depth, "learning_rate": lr,
                       "best_iteration": int(m.best_iteration), "val_MAE": val_mae}
                tuning.append(row)
                if best is None or val_mae < best[0]:
                    best = (val_mae, m, cols, row)
        _, m, cols, row = best
        name = f"xgboost_{kind}_tuned"
        off_te = week["te"] if kind == "residual" else 0.0
        pv[name], pt[name] = m.predict(X.loc[va, cols]) + off_va, m.predict(X.loc[te, cols]) + off_te
        config[name] = {k: row[k] for k in ("target", "features", "max_depth", "learning_rate", "best_iteration")}
        xgb_models[name] = (m, cols)

    # Blend the better tuned XGBoost (on validation) with the weekly baseline; weight chosen on validation.
    comp = min(("xgboost_direct_tuned", "xgboost_residual_tuned"), key=lambda k: metrics(y_va, pv[k])["MAE"])
    val_by_w = {w: metrics(y_va, w * pv[comp] + (1 - w) * pv["seasonal_naive_week"])["MAE"] for w in BLEND_WEIGHTS}
    w = min(BLEND_WEIGHTS, key=val_by_w.get)
    pv["blend"] = w * pv[comp] + (1 - w) * pv["seasonal_naive_week"]
    pt["blend"] = w * pt[comp] + (1 - w) * pt["seasonal_naive_week"]
    config["blend"] = {"formula": f"{w} * {comp} + {round(1 - w, 1)} * seasonal_naive_week",
                       "weight_on_xgboost": w, "xgboost_component": comp, "val_MAE_by_weight": val_by_w}
    xgb_models["blend"] = xgb_models[comp]

    scores = {}
    for split, preds, yt in (("val", pv, y_va), ("test", pt, y_te)):
        week_mae = metrics(yt, preds["seasonal_naive_week"])["MAE"]
        scores[split] = {}
        for k, p in preds.items():
            s = metrics(yt, p)
            s["skill_vs_week_pct"] = 100 * (1 - s["MAE"] / week_mae)
            scores[split][k] = s
    # Lowest validation MAE wins; ties (to 1e-6 kW, e.g. a blend with weight 1.0, which equals its
    # XGBoost component) go to the simpler model, listed first.
    order = list(pv)
    rank = lambda k: (round(scores["val"][k]["MAE"], 6), order.index(k))
    selected = min(pv, key=rank)
    best_ml = min((k for k in pv if k not in BASELINES), key=rank)
    return {"rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
            "val": scores["val"], "test": scores["test"], "config": config, "tuning": tuning,
            "selected_on_validation": selected, "best_non_baseline_on_validation": best_ml,
            "run_s": time.time() - t_start, "_pt": pt, "_models": xgb_models}


def plots(X, y, te, res, target):
    best = res["best_non_baseline_on_validation"]
    pt, idx, y_te = res["_pt"], X.index[te], y[te].values

    wk = slice(0, 7 * DAY)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(idx[wk], y_te[wk], label="actual", color="black", lw=1.2)
    ax.plot(idx[wk], pt["seasonal_naive_week"][wk], label="same time last week", lw=1, ls="--")
    label = res["config"][best]["formula"] if best == "blend" else best
    ax.plot(idx[wk], pt[best][wk], label=f"{label} (best on validation)", lw=1)
    ax.set_ylabel(f"{target} load (kW)"); ax.legend(loc="upper left", fontsize=8)
    ax.set_title("First test week: 24 h-ahead forecasts")
    fig.tight_layout(); fig.savefig(OUT / "test_week.png", dpi=140); plt.close(fig)

    names = ["seasonal_naive_day", "seasonal_naive_week", best]
    dow = idx.day_of_week
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, n in enumerate(names):
        err = pd.Series(np.abs(y_te - pt[n])).groupby(np.asarray(dow)).mean()
        ax.bar(np.arange(7) + (i - 1) * 0.27, err.reindex(range(7)).values, width=0.27, label=n)
    ax.set_xticks(range(7), days); ax.set_ylabel("test MAE (kW)"); ax.legend(fontsize=8)
    ax.set_title("Test error by day of week (Nov–Dec 2017)")
    fig.tight_layout(); fig.savefig(OUT / "error_by_dow.png", dpi=140); plt.close(fig)

    model, cols = res["_models"][best]
    imp = pd.Series(model.feature_importances_, index=cols).sort_values()
    fig, ax = plt.subplots(figsize=(6, 6.5)); imp.plot.barh(ax=ax)
    ax.set_title(f"Feature importance (gain): XGBoost in {best}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "feature_importance.png", dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/Tetuan City power consumption.csv")
    ap.add_argument("--target", default="zone1", choices=["zone1", "zone2", "zone3", "total"])
    ap.add_argument("--train-end", default="2017-09-30 23:50")
    ap.add_argument("--val-end", default="2017-10-31 23:50")
    ap.add_argument("--no-rolling", action="store_true", help="skip the rolling-origin windows")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    df = load(a.csv)
    X, y = features(df, a.target)
    min_lag = check_no_leakage(X)
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X[ok], y[ok]
    device = pick_device()

    folds = [] if a.no_rolling else [
        {"name": "val_aug_test_sep", "train_end": "2017-07-31 23:50", "val_end": "2017-08-31 23:50",
         "test_end": "2017-09-30 23:50"},
        {"name": "val_sep_test_oct", "train_end": "2017-08-31 23:50", "val_end": "2017-09-30 23:50",
         "test_end": "2017-10-31 23:50"}]
    folds.append({"name": "main", "train_end": a.train_end, "val_end": a.val_end, "test_end": None})

    runs = {}
    for f in folds:
        tr, va, te = make_splits(X.index, f["train_end"], f["val_end"], f["test_end"])
        print(f"[{f['name']}] train={tr.sum()} val={va.sum()} test={te.sum()} "
              f"| test {X.index[te][0]} -> {X.index[te][-1]} | device={device}")
        runs[f["name"]] = run_fold(X, y, tr, va, te, device)
        print(f"[{f['name']}] done in {runs[f['name']]['run_s']:.0f} s")

    res = runs["main"]
    print(f"\n{'model':24s} {'val MAE':>9s} {'val skill':>9s} | {'test MAE':>9s} {'RMSE':>8s} {'MAPE':>6s} {'skill':>7s}")
    for k in res["val"]:
        v, t = res["val"][k], res["test"][k]
        print(f"{k:24s} {v['MAE']:9.1f} {v['skill_vs_week_pct']:8.1f}% | {t['MAE']:9.1f} {t['RMSE']:8.1f} "
              f"{t['MAPE']:5.2f}% {t['skill_vs_week_pct']:6.1f}%")
    print(f"selected on validation: {res['selected_on_validation']} | "
          f"best non-baseline on validation: {res['best_non_baseline_on_validation']}")

    rolling = None
    if len(runs) > 1:
        rolling = {"note": "each window repeats the full procedure: fit on train, every choice on its own "
                           "validation month, then one test score; skill = % MAE improvement vs same time last week",
                   "windows": [{**f, "rows": runs[f["name"]]["rows"],
                                "selected_on_validation": runs[f["name"]]["selected_on_validation"],
                                "test_skill_vs_week_pct": {k: v["skill_vs_week_pct"]
                                                           for k, v in runs[f["name"]]["test"].items()}}
                               for f in folds],
                   "summary_test_skill_vs_week_pct": {}}
        for k in res["test"]:
            vals = [runs[f["name"]]["test"][k]["skill_vs_week_pct"] for f in folds]
            rolling["summary_test_skill_vs_week_pct"][k] = {"mean": float(np.mean(vals)),
                                                            "std": float(np.std(vals, ddof=1)),
                                                            "min": float(min(vals)), "max": float(max(vals)),
                                                            "n_windows": len(vals)}
        print("\nrolling-origin test skill vs same time last week (mean ± std over "
              f"{len(folds)} windows):")
        for k, s in rolling["summary_test_skill_vs_week_pct"].items():
            print(f"  {k:24s} {s['mean']:6.1f}% ± {s['std']:.1f}")

    summary = {
        "target": a.target, "horizon": "24 h ahead, 10-minute steps", "units": "kW (as in the UCI dataset)",
        "selection_rule": "all choices on validation MAE only; test scored once at the end",
        "split": {"train_end": a.train_end, "val_end": a.val_end, "rows": res["rows"]},
        "validation_caveat": "validation is used for early stopping, tuning and the blend weight, "
                             "so validation scores of tuned models are optimistic; test is untouched",
        "val": res["val"], "test": res["test"],
        "selected_on_validation": res["selected_on_validation"],
        "best_non_baseline_on_validation": res["best_non_baseline_on_validation"],
        "config": res["config"], "tuning": res["tuning"],
        "rolling_origin": rolling,
        "leakage_check": {"min_lag_steps": min_lag, "required_steps": MIN_LAG, "passed": True},
        "holidays": {"fixed": HOLIDAYS_FIXED, "religious_approximate": HOLIDAYS_RELIGIOUS_APPROX},
        "xgboost_device": device,
        "features": {"v1": FEATURES_V1, "v2": FEATURES_V2},
        "fit_time_s": {f["name"]: runs[f["name"]]["run_s"] for f in folds},
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))

    plots(X, y, make_splits(X.index, a.train_end, a.val_end)[2], res, a.target)
    print("\nWrote results/metrics.json, test_week.png, error_by_dow.png, feature_importance.png")


if __name__ == "__main__":
    main()
