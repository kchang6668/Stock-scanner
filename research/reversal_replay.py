"""Replay the last session: the reversal list as it stood the night before, then the market-hours check every 30 minutes."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signal_scanner as ss  # noqa: E402
import yfinance as yf  # noqa: E402

data = ss.load_data(ss.all_us_stocks())
day = max(d.index[-1] for d in data.values())
cands, full = [], {}
for s, d in data.items():
    if len(d) < ss.MIN_BARS + 1 or d.index[-1] != day:
        continue
    last = ss.add_indicators(d).iloc[-1]
    if last["rev_higher_low"] and last["liquid"]:
        full[s] = last["close"]
    a = ss.analyze(s, ss.add_indicators(d.iloc[:-1]))
    if a:
        cands.append(a)
near, more, live = ss.pick_rev_watch(cands)
print(day.date(), "| list:", [a["symbol"] for a in near], "+", len(more), "| followed", len(live), "| full signals at the close", len(full))
W = {w["symbol"]: w for w in live}
raw = yf.download(list(W), period="1d", interval="5m", auto_adjust=False, group_by="ticker", threads=True, progress=False)
first = {}
for t in pd.date_range("10:00", "15:30", freq="30min"):
    for s, w in W.items():
        b = raw[s].rename(columns=str.lower).dropna(subset=["close"])
        b = b[b.index.tz_convert("America/New_York").strftime("%H:%M") < f"{t:%H:%M}"]
        if s not in first and len(b) and (h := ss.rev_hit(w, b)):
            first[s] = (f"{t:%H:%M}", h["price"], h["trigger"], h["stop"], s in full)
for s, x in sorted(first.items(), key=lambda x: x[1]):
    print(f"  {x[0]} {s:<6} at {x[1]} trigger {x[2]} stop {x[3]} {'full signal at close' if x[4] else 'fell back / not confirmed'} close {data[s]['close'].iloc[-1]:.2f}")
print("full signals not caught:", {s: ("not on list" if s not in W else "on list") for s in full if s not in first})
print("DOCU ESTC DT NTNX FSLY:", {s: first.get(s, "missed") for s in ("DOCU", "ESTC", "DT", "NTNX", "FSLY")})
