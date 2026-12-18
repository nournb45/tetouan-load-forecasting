"""Leakage check: no feature may use data from less than 24 h (144 steps) before the target time.

1. Static: every registered lag is >= 144 steps and every column is registered.
2. Empirical: change the load and weather at one time step k; feature rows before k + 144 must
   not change, and some row at or after k + 144 must (so the test can actually detect a change).

python -m tests.check_leakage      (exit code 0 = pass)
"""
import numpy as np
import pandas as pd

from src.forecast import DAY, LAG_STEPS, MIN_LAG, check_no_leakage, features

assert MIN_LAG == DAY == 144
assert all(lag >= 144 for lag in LAG_STEPS.values()), LAG_STEPS
print("static: all", len(LAG_STEPS), "lagged features are >= 144 steps old; min =", min(LAG_STEPS.values()))

t = pd.date_range("2017-03-01", periods=4 * 1008, freq="10min")
rng = np.random.default_rng(1)
cols = ["temp", "hum", "wind", "gdf", "df", "zone1", "zone2", "zone3", "total"]
df = pd.DataFrame(rng.uniform(1, 100, (len(t), len(cols))), index=t, columns=cols)

X, _ = features(df, "zone1")
check_no_leakage(X)
for k in (1500, 2222, 3000):
    df2 = df.copy()
    df2.iloc[k] += 1e6                                   # a shock in every observed series at time k
    X2, _ = features(df2, "zone1")
    assert X.iloc[:k + 144].equals(X2.iloc[:k + 144]), f"feature changed less than 144 steps after a shock at {k}"
    assert not X.iloc[k + 144:].equals(X2.iloc[k + 144:]), "perturbation never reached the features"
print("empirical: a shock at step k changes no feature before k + 144 (3 positions checked)")
print("PASS")
