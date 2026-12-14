"""
Which ranking puts the better trades at the top of the alert list?

Fits the breakout odds model on data before the holdout (so the test years are unseen), then runs
the real TREND and COIL rules (signal_scanner.simulate, real exits) over the whole market and
splits the held-out trades into thirds by each candidate ranking.

    python research/ranking_research.py [--universe all] [--period 10y]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import breakout_model as bm  # noqa: E402
import signal_scanner as s  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--universe", default="all")
ap.add_argument("--period", default="10y")
args = ap.parse_args()

symbols = s.get_universe(args.universe)
data = s.load_data(symbols + [s.COIL_MARKET_SYMBOL], period=args.period)
spy = s.add_indicators(data.pop(s.COIL_MARKET_SYMBOL))
mkt = s.coil_market_ok_series(spy)

ds = bm.build_dataset(data, spy, s.add_indicators, s.MIN_BARS)
split = ds.index.max() - pd.Timedelta(days=365 * bm.HOLDOUT_YEARS)
model = bm.fit(ds[ds.index < split])
print(f"Model fitted on {int((ds.index < split).sum()):,} candidate days before {split.date()}; "
      f"testing trades signalled after that.\n")

rows = []
for sym, raw in data.items():
    if len(raw) < s.MIN_BARS:
        continue
    df = bm.add_features(s.add_indicators(raw), spy)
    df["is_coil"] = df["is_coil"] & mkt.reindex(df.index).ffill().fillna(False).astype(bool)
    cand = df["cand"].to_numpy()
    p = pd.DataFrame(np.nan, index=df.index, columns=["p_fill", "p_win", "ev"])
    if cand.any():
        p.loc[df.index[cand]] = bm.predict(model, df[cand]).to_numpy()
    for t in s.simulate(df):
        i0 = df.index.get_loc(t["entry_date"])
        sig = df.index[i0 - 1]
        if sig < split:
            continue
        rows.append(dict(sym=sym, kind=t["kind"], r=t["r"], rr=df.at[sig, "rr"], dist=df.at[sig, "dist_to_res"],
                         broke=bool(df.at[sig, "broke"]), **p.loc[sig].to_dict()))

tr = pd.DataFrame(rows)


def line(g):
    if len(g) == 0:
        return "no trades"
    a = g["r"].to_numpy()
    w, lo = a[a > 0].sum(), abs(a[a < 0].sum())
    return f"{len(a):5d} tr  win {(a > 0).mean():4.0%}  avg {a.mean():+.2f}R  PF {w / lo if lo else np.nan:4.2f}"


for kind in ("trend", "coil"):
    k = tr[tr["kind"] == kind]
    print(f"===== {kind.upper()} trades in the held-out years: {line(k)}")
    has = k["p_win"].notna()
    print(f"  with odds (near a 60-day high): {line(k[has])}")
    print(f"  no odds (fresh breakout or further below the high): {line(k[~has])}")
    if kind == "trend":
        print(f"    of which fresh breakouts: {line(k[k['broke']])}")
    cols = [("rr", "reward:risk (current TREND order)"), ("dist", "closeness to high (lower first)"),
            ("p_fill", "breakout odds"), ("p_win", "+2R odds"), ("ev", "expected value")]
    for col, lab in cols:
        sub = k[has] if col in ("p_fill", "p_win", "ev") else k
        if len(sub) < 300:
            continue
        key = -sub[col] if col == "dist" else sub[col]
        grp = pd.qcut(key.rank(method="first"), 3, labels=["low", "mid", "high"])
        parts = " | ".join(f"{n}: {line(g)}" for n, g in sub.groupby(grp, observed=True))
        print(f"  by {lab:<36} {parts}")
    print()
