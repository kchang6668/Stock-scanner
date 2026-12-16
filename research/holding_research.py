"""
How long do the scanner's trades last?

Runs the real TREND and COIL rules (signal_scanner.simulate, real exits, COIL market filter)
over the whole liquid US market for 10 years and reports trading days held, for winners and
losers, all years and the last 3 years.

    python research/holding_research.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import breakout_model as bm  # noqa: E402
import signal_scanner as s  # noqa: E402

symbols = s.get_universe("all")
data = s.load_data(symbols + [s.COIL_MARKET_SYMBOL], period="10y")
spy = s.add_indicators(data.pop(s.COIL_MARKET_SYMBOL))
mkt = s.coil_market_ok_series(spy)
split = spy.index.max() - pd.Timedelta(days=365 * bm.HOLDOUT_YEARS)

rows = []
for sym, raw in data.items():
    if len(raw) < s.MIN_BARS:
        continue
    df = s.add_indicators(raw)
    df["is_coil"] = df["is_coil"] & mkt.reindex(df.index).ffill().fillna(False).astype(bool)
    for t in s.simulate(df):
        if t["open"]:
            continue
        i0, i1 = df.index.get_loc(t["entry_date"]), df.index.get_loc(t["exit_date"])
        rows.append(dict(kind=t["kind"], r=t["r"], days=i1 - i0, recent=t["entry_date"] >= split))
tr = pd.DataFrame(rows)
print(f"{len(tr):,} closed trades, {tr['kind'].value_counts().to_dict()}\n")

BUCKETS = [(0, 2, "0-2 days"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 20, "11-20"), (21, 30, "21-30"),
           (31, s.MAX_HOLD_DAYS - 1, f"31-{s.MAX_HOLD_DAYS - 1}"), (s.MAX_HOLD_DAYS, 999, f"{s.MAX_HOLD_DAYS} (time limit)")]


def describe(g, label):
    if len(g) < 30:
        print(f"  {label:<22} too few ({len(g)})")
        return
    d = g["days"]
    print(f"  {label:<22} {len(g):6,} trades  median {d.median():4.0f}  middle half {d.quantile(.25):.0f}-{d.quantile(.75):.0f}"
          f"  90% done by {d.quantile(.9):.0f}  avg {d.mean():4.1f}  avg R {g['r'].mean():+.2f}")


for kind in ("trend", "coil"):
    for period, sel in (("all 10 years", slice(None)), ("last 3 years", "recent")):
        k = tr[tr["kind"] == kind] if sel == slice(None) else tr[(tr["kind"] == kind) & tr["recent"]]
        print(f"===== {kind.upper()} ({period}), trading days from entry to exit")
        describe(k, "all trades")
        describe(k[k["r"] > 0], "winners")
        describe(k[k["r"] <= 0], "losers")
        describe(k[k["r"] >= 2], "winners of 2R or more")
        dist = " | ".join(f"{lab}: {((k['days'] >= lo) & (k['days'] <= hi)).mean():.0%}" for lo, hi, lab in BUCKETS)
        print(f"  share of trades: {dist}")
        tl = k[k["days"] >= s.MAX_HOLD_DAYS]
        print(f"  hit the {s.MAX_HOLD_DAYS}-day limit: {len(tl) / len(k):.0%}, avg {tl['r'].mean():+.2f}R\n")
