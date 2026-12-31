"""Does the SPY daily-range gate (ATR / price) also hold for reversals bought at the next open after the close confirms them?"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signal_scanner as ss  # noqa: E402
from early_reversal_research import run, st, thin  # noqa: E402

data = ss.load_data(ss.all_us_stocks() + [ss.COIL_MARKET_SYMBOL], period="10y")
spy = ss.add_indicators(data.pop(ss.COIL_MARKET_SYMBOL))
weak, swing = ~ss.coil_market_ok_series(spy), spy["atr"] / spy["close"]
rows = []
for sym, raw in data.items():
    if len(raw) < ss.MIN_BARS:
        continue
    d = ss.add_indicators(raw)
    A = o, h, l, c, atr = [d[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr")]
    ok = (d["liquid"] & d["score"].notna()).to_numpy(bool) & weak.reindex(d.index).ffill().fillna(False).to_numpy(bool)
    stop, sw = d["rev_stop"].to_numpy(), swing.reindex(d.index).ffill().to_numpy()
    for rule in ("higher_low", "reclaim"):
        for t in thin(np.flatnonzero(d["rev_" + rule].to_numpy(bool) & ok)):
            if t + 1 < len(c) and stop[t] < o[t + 1] <= c[t] + ss.MAX_CHASE_ATR * atr[t]:
                rows.append((sym, d.index[t], rule, sw[t], run(A, t + 1, t + 1, o[t + 1], stop[t], c[t] - stop[t])))
R = pd.DataFrame(rows, columns=["sym", "date", "rule", "sw", "r"]).dropna(subset=["r"])
split = spy.index[-1] - pd.Timedelta(days=3 * 365)
print(f"RESULTS next-open entry, split {split.date()}")
for rule in ("higher_low", "reclaim"):
    for lab, q in (("all", R["sw"] > 0), ("SPY range < 1.75%", R["sw"] < .0175), ("SPY range >= 1.75%", R["sw"] >= .0175)):
        g = R[(R["rule"] == rule) & q]
        print(f"  {rule:<11}{lab:<20}{st(g[g['date'] < split])}| {st(g[g['date'] >= split])}")
print("SPY", " ".join(f"{i.date()}:{v:.2%}" for i, v in swing.tail(3).items()), "\nEND")
