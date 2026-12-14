"""
Tests candidate filters and exit settings for the COIL (pre-breakout) signal on the S&P 500.
TREND trades are turned off so only COIL is measured. Results are split into 2016-2023 and the
last 3 years (held out); a change only counts if it helps in BOTH.

    python research/coil_research.py [--universe sp500] [--period 10y]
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
ap.add_argument("--combos", action="store_true", help="only run the combination tests")
args = ap.parse_args()

symbols = s.get_universe(args.universe)
data = s.load_data(symbols + ["SPY"], period=args.period)
spy = s.add_indicators(data.pop("SPY"))
mkt_up = spy["close"] > spy["ema200"]
mkt_strong = (spy["close"] > spy["ema50"]) & (spy["ema50"] > spy["ema200"])

dfs = {k: s.add_indicators(v) for k, v in data.items() if len(v) >= s.MIN_BARS}
ret = pd.DataFrame({k: d["close"].shift(21) / d["close"].shift(126) - 1 for k, d in dfs.items()})
rs_rank = ret.rank(axis=1, pct=True)

for k, d in dfs.items():
    d["base_coil"] = d["is_coil"].copy()
    d["base_stop"] = d["coil_stop"].copy()
    d["rs_rank"] = rs_rank[k].reindex(d.index)
    d["mkt_up"] = mkt_up.reindex(d.index).ffill().fillna(False).astype(bool)
    d["mkt_strong"] = mkt_strong.reindex(d.index).ffill().fillna(False).astype(bool)
    d["hi252"] = d["high"].rolling(252).max()
    low10 = d["low"].rolling(s.COIL_RANGE_DAYS).min()
    d["low10"] = low10
    d["range_atr"] = (d["high"].rolling(s.COIL_RANGE_DAYS).max() - low10) / d["atr"]
    d["ema50_up"] = d["ema50"] > d["ema50"].shift(10)
    up = (d["close"] > d["close"].shift(1)).astype(float)
    d["updown_vol"] = (d["volume"] * up).rolling(50).sum() / (d["volume"] * (1 - up)).rolling(50).sum()
    d["prior_run"] = d["close"] / d["close"].rolling(126).min() - 1   # gain off the 6-month low
    d["close_pos"] = (d["close"] - d["low"]) / (d["high"] - d["low"]).replace(0, np.nan)

s.trend_signal = lambda d: pd.Series(False, index=d.index)  # COIL only

FILTERS = {
    "baseline": lambda d: True,
    "+ SPY > 200 EMA": lambda d: d["mkt_up"],
    "+ SPY 50>200 & above 50": lambda d: d["mkt_strong"],
    "+ RS rank top 30%": lambda d: d["rs_rank"] >= 0.70,
    "+ RS rank top 50%": lambda d: d["rs_rank"] >= 0.50,
    "+ 60d high is ~52w high": lambda d: d["resistance"] >= 0.97 * d["hi252"],
    "+ tighter base (<=2.5 ATR)": lambda d: d["range_atr"] <= 2.5,
    "+ within 2% of high": lambda d: d["dist_to_res"] <= 0.02,
    "+ ATR <= 85% of avg": lambda d: d["atr"] <= 0.85 * d["atr_avg20"],
    "+ volume dry-up <= 80%": lambda d: d["vol_avg5"] <= 0.80 * d["vol_avg20"],
    "+ EMA50 rising": lambda d: d["ema50_up"],
    "+ up/down volume > 1.1": lambda d: d["updown_vol"] > 1.1,
    "+ up 30%+ off 6-mo low": lambda d: d["prior_run"] >= 0.30,
    "+ closed in top half of bar": lambda d: d["close_pos"] >= 0.5,
}
EXITS = {
    "stop at base low (no buffer)": dict(buf=0.0),
    "stop 1 ATR under base low": dict(buf=1.0),
    "buy-stop valid 3 days": dict(COIL_VALID_DAYS=3),
    "buy-stop valid 10 days": dict(COIL_VALID_DAYS=10),
    "trail 4 ATR": dict(TRAIL_ATR_MULT=4.0),
    "trail 2 ATR": dict(TRAIL_ATR_MULT=2.0),
    "hold up to 80 days": dict(MAX_HOLD_DAYS=80),
    "hold up to 20 days": dict(MAX_HOLD_DAYS=20),
}

all_dates = sorted({t for d in dfs.values() for t in d.index})
split = all_dates[-1] - pd.Timedelta(days=3 * 365)


def stats(rs):
    if len(rs) == 0:
        return "   0 trades"
    a = np.array(rs)
    w, lo = a[a > 0].sum(), abs(a[a < 0].sum())
    pf = w / lo if lo else np.nan
    return f"{len(a):5d} tr  win {(a > 0).mean():4.0%}  avg {a.mean():+.2f}R  PF {pf:4.2f}"


def run(label, filt=lambda d: True, buf=s.COIL_STOP_ATR_BUFFER):
    trades = []
    for d in dfs.values():
        d["is_coil"] = d["base_coil"] & filt(d)
        d["coil_stop"] = d["low10"] - buf * d["atr"]
        trades += s.simulate(d)
    early = [t["r"] for t in trades if t["entry_date"] < split]
    late = [t["r"] for t in trades if t["entry_date"] >= split]
    hold = np.mean([(t["exit_date"] - t["entry_date"]).days for t in trades]) if trades else 0
    print(f"{label:<30} | {stats(early):<40} | {stats(late):<40} | {hold:4.0f}d", flush=True)


print(f"{len(dfs)} symbols, {all_dates[0].date()} .. {all_dates[-1].date()}, held-out from {split.date()}")
print(f"{'variant':<30} | {'2016-2023 (in-sample)':<40} | {'LAST 3 YEARS (held out)':<40} | avg hold")
defaults = {k: getattr(s, k) for k in ("COIL_VALID_DAYS", "TRAIL_ATR_MULT", "MAX_HOLD_DAYS")}
if not args.combos:
    print("-- entry filters (added to the current COIL rules) --")
    for name, f in FILTERS.items():
        run(name, f)
    print("-- exits / order settings (current COIL rules) --")
    for name, cfg in EXITS.items():
        cfg = dict(cfg)
        buf = cfg.pop("buf", s.COIL_STOP_ATR_BUFFER)
        for k, v in {**defaults, **cfg}.items():
            setattr(s, k, v)
        run(name, buf=buf)
    for k, v in defaults.items():
        setattr(s, k, v)

print("-- combinations --")
MKT = FILTERS["+ SPY 50>200 & above 50"]
COMBOS = {
    "market filter (repeat)": (MKT, {}),
    "market + trail 4": (MKT, dict(TRAIL_ATR_MULT=4.0)),
    "market + valid 10d": (MKT, dict(COIL_VALID_DAYS=10)),
    "market + trail 4 + valid 10d": (MKT, dict(TRAIL_ATR_MULT=4.0, COIL_VALID_DAYS=10)),
    "mkt + trail4 + valid10 + ATR85": (lambda d: MKT(d) & (d["atr"] <= 0.85 * d["atr_avg20"]),
                                       dict(TRAIL_ATR_MULT=4.0, COIL_VALID_DAYS=10)),
}
for name, (f, cfg) in COMBOS.items():
    for k, v in {**defaults, **cfg}.items():
        setattr(s, k, v)
    run(name, f)
for k, v in defaults.items():
    setattr(s, k, v)
