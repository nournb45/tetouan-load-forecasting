"""FAKE Tetouan-shaped CSV, only to check that the pipeline runs. Never report its numbers."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/_synthetic.csv")
out.parent.mkdir(parents=True, exist_ok=True)
t = pd.date_range("2017-01-01", "2017-12-30 23:50", freq="10min")
rng = np.random.default_rng(0)
m = t.hour * 60 + t.minute
base = 30000 + 8000 * np.sin(2 * np.pi * (m - 600) / 1440) - 2000 * (t.day_of_week >= 5)
temp = 18 + 8 * np.sin(2 * np.pi * (t.day_of_year - 100) / 365) + rng.normal(0, 1, len(t))
df = pd.DataFrame({"DateTime": t.strftime("%m/%d/%Y %H:%M"), "Temperature": temp,
                   "Humidity": rng.uniform(40, 90, len(t)), "Wind Speed": rng.uniform(0, 5, len(t)),
                   "general diffuse flows": rng.uniform(0, 500, len(t)), "diffuse flows": rng.uniform(0, 300, len(t)),
                   "Zone 1 Power Consumption": base + 200 * temp + rng.normal(0, 800, len(t)),
                   "Zone 2  Power Consumption": 0.7 * base + rng.normal(0, 600, len(t)),
                   "Zone 3  Power Consumption": 0.5 * base + rng.normal(0, 500, len(t))})
df.to_csv(out, index=False); print("wrote", out, len(df), "rows")
