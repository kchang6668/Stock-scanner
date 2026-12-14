"""
Tests candidate filters for the TREND buy signal on the S&P 500 (10 years of daily data).
Each variant = baseline TREND rules + one extra condition. Coil trades are turned off so
only TREND is measured. Results are split into an early period (tuning) and the last
3 years (held out), so a filter only counts if it helps in BOTH.

    python research/trend_research.py [--universe sp500] [--period 10y]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import signal_scanner as s  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--universe", default="sp500")
ap.add_argument("--period", default="10y")
args = ap.parse_args()

symbols = s.get_universe(args.universe)
data = s.load_data(symbols + ["SPY"], period=args.period)
spy = s.add_indicators(data.pop("SPY"))
mkt_up = (spy["close"] > spy["ema200"]).rename("mkt_up")
mkt_strong = ((spy["close"] > spy["ema50"]) & (spy["ema50"] > spy["ema200"])).rename("mkt_strong")

dfs = {k: s.add_indicators(v) for k, v in data.items() if len(v) >= s.MIN_BARS}
# cross-sectional momentum: 6-month return (skipping the last month) ranked across the universe
ret = pd.DataFrame({k: d["close"].shift(21) / d["close"].shift(126) - 1 for k, d in dfs.items()})
rs_rank = ret.rank(axis=1, pct=True)
# stock vs SPY over 3 months
spy_r63 = spy["close"] / spy["close"].shift(63) - 1

for k, d in dfs.items():
    d["rs_rank"] = rs_rank[k].reindex(d.index)
    d["mkt_up"] = mkt_up.reindex(d.index).ffill().fillna(False).astype(bool)
    d["mkt_strong"] = mkt_strong.reindex(d.index).ffill().fillna(False).astype(bool)
    d["rel63"] = d["close"] / d["close"].shift(63) - 1 - spy_r63.reindex(d.index)
    d["hi252"] = d["high"].rolling(252).max()
    d["near_hi"] = d["close"] >= 0.85 * d["hi252"]
    d["ema50_up"] = d["ema50"] > d["ema50"].shift(10)
    up = (d["close"] > d["close"].shift(1)).astype(float)
    d["updown_vol"] = (d["volume"] * up).rolling(50).sum() / (d["volume"] * (1 - up)).rolling(50).sum()
    d["not_extended"] = (d["close"] - d["ema20"]) / d["atr"] <= 2.0
    d["is_coil"] = False  # TREND only

BASE = s.trend_signal
VARIANTS = {
    "baseline": lambda d: BASE(d),
    "+ SPY > 200 EMA": lambda d: BASE(d) & d["mkt_up"],
    "+ SPY 50>200 & above 50": lambda d: BASE(d) & d["mkt_strong"],
    "+ RS rank top 30%": lambda d: BASE(d) & (d["rs_rank"] >= 0.70),
    "+ beats SPY over 3 mo": lambda d: BASE(d) & (d["rel63"] > 0),
    "+ within 15% of 52w high": lambda d: BASE(d) & d["near_hi"],
    "+ EMA50 rising": lambda d: BASE(d) & d["ema50_up"],
    "+ up/down volume > 1.1": lambda d: BASE(d) & (d["updown_vol"] > 1.1),
    "+ not > 2 ATR above EMA20": lambda d: BASE(d) & d["not_extended"],
    "pullbacks only (no breakout)": lambda d: BASE(d) & ~d["broke"],
    "breakouts only": lambda d: BASE(d) & d["broke"],
    "+ SPY>200 & RS top 30%": lambda d: BASE(d) & d["mkt_up"] & (d["rs_rank"] >= 0.70),
    "+ SPY>200 & RS30 & 52w-high": lambda d: BASE(d) & d["mkt_up"] & (d["rs_rank"] >= 0.70) & d["near_hi"],
}

all_dates = sorted({t for d in dfs.values() for t in d.index})
split = all_dates[-1] - pd.Timedelta(days=3 * 365)


def stats(rs):
    if len(rs) == 0:
        return "   0 trades"
    a = np.array(rs)
    w, l = a[a > 0].sum(), abs(a[a < 0].sum())
    pf = w / l if l else np.nan
    return f"{len(a):5d} tr  win {(a > 0).mean():4.0%}  avg {a.mean():+.2f}R  PF {pf:4.2f}"


print(f"{len(dfs)} symbols, {all_dates[0].date()} .. {all_dates[-1].date()}, held-out from {split.date()}")
print(f"{'variant':<30} | {'EARLY (in-sample)':<40} | {'LAST 3 YEARS (held out)':<40}")
for name, fn in VARIANTS.items():
    s.trend_signal = fn
    trades = []
    for d in dfs.values():
        trades += s.simulate(d)
    early = [t["r"] for t in trades if t["entry_date"] < split]
    late = [t["r"] for t in trades if t["entry_date"] >= split]
    print(f"{name:<30} | {stats(early):<40} | {stats(late):<40}")
s.trend_signal = BASE
