"""
Can the scanner catch rallies earlier, as a stock turns up from a pullback or a decline?

Tests candidate REVERSAL rules on 10 years of the whole liquid US market. Each signal is checked
at the close; entry at the next open (skipped if it gaps more than 0.5 ATR above the close);
stop under the recent swing low; the scanner's usual exits (4 ATR trail once +1R, 40 sessions).
One position per stock at a time. Results for all years and the last 3 years, with SPY's trend
on and off, against a baseline of random entries with the same exits.

    python research/reversal_research.py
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
SLIP = s.SLIPPAGE_BPS / 10000.0


def rules(d):
    c, h, lo, v = d["close"], d["high"], d["low"], d["volume"]
    rsi, atr = d["rsi"], d["atr"]
    e20, e50, e200 = d["ema20"], d["ema50"], d["ema200"]
    hi60 = h.rolling(60).max()
    below_hi = 1 - c / hi60
    vol_r = v / v.rolling(20).mean().shift(1)
    rising200 = e200 > e200.shift(20)
    low10 = lo.rolling(10).min()
    low20_prev = lo.shift(10).rolling(20).min()
    rng20 = h.rolling(20).max() - lo.rolling(20).min()
    squeeze = (rng20 / c) <= (rng20 / c).rolling(120).min().shift(1) * 1.05
    below50_days = (c < e50).astype(int).rolling(20).sum()
    r = {
        "1 oversold bounce, long-term uptrend":
            (c > e200) & rising200 & (rsi.rolling(5).min() < 35) & (c > h.shift(1)) & (c > c.shift(1)),
        "2 pullback reclaims 20-day":
            below_hi.between(0.10, 0.35) & rising200 & (c > e20) & (c.shift(1) <= e20.shift(1)) & (vol_r >= 1.2),
        "3 downtrend turn: reclaims 50-day":
            (below50_days.shift(1) >= 20) & (c > e50) & (vol_r >= 1.5),
        "4 higher low + 10-day high":
            (low10 > low20_prev) & (below_hi >= 0.10) & (c > h.shift(1).rolling(10).max()),
        "5 squeeze after a drop":
            squeeze.shift(1).fillna(False) & (c < e50) & (c > h.shift(1).rolling(20).max()),
    }
    # stop: under the 10-day low, at least 1 ATR below the close
    stop = np.minimum(low10 - 0.25 * atr, c - 1.0 * atr)
    ok = d["liquid"] & d["score"].notna()
    return {k: (x & ok).fillna(False) for k, x in r.items()}, stop


def run(d, sig, stop):
    o, h, lo, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr, stp, sg = d["atr"].to_numpy(), stop.to_numpy(), sig.to_numpy()
    out, pos = [], None
    for i in range(1, len(d)):
        p = i - 1
        if pos is None and sg[p] and stp[p] < c[p] and o[i] <= c[p] + s.MAX_CHASE_ATR * atr[p] and o[i] > stp[p]:
            e = o[i] * (1 + SLIP)
            pos = dict(entry=e, stop=stp[p], risk=c[p] - stp[p], high=e, armed=False, i0=i, sig=d.index[p])
            if pos["risk"] <= 0:
                pos = None
                continue
        if pos is None:
            continue
        px = None
        if lo[i] <= pos["stop"]:
            px = min(o[i], pos["stop"]) * (1 - SLIP)
        elif i - pos["i0"] >= s.MAX_HOLD_DAYS:
            px = c[i] * (1 - SLIP)
        if px is None:
            s.update_trail(pos, h[i], atr[i])
            continue
        out.append(dict(r=(px - pos["entry"]) / pos["risk"], sig=pos["sig"], days=i - pos["i0"]))
        pos = None
    return out


rows, today = [], []
rng = np.random.default_rng(0)
for sym, raw in data.items():
    if len(raw) < s.MIN_BARS:
        continue
    d = s.add_indicators(raw)
    sigs, stop = rules(d)
    # baseline: random liquid days (about 1 in 40), same stop and exits
    base = d["liquid"] & d["score"].notna() & pd.Series(rng.random(len(d)) < 0.025, index=d.index)
    sigs["0 baseline: random entries"] = base
    for name, sg in sigs.items():
        for t in run(d, sg, stop):
            t.update(rule=name, sym=sym)
            rows.append(t)
        if name[0] != "0" and bool(sg.iloc[-1]):
            today.append((name, sym, round(float(d["close"].iloc[-1]), 2), round(float(stop.iloc[-1]), 2)))
tr = pd.DataFrame(rows)
tr["recent"] = tr["sig"] >= split
tr["mkt"] = mkt.reindex(pd.DatetimeIndex(tr["sig"])).fillna(False).to_numpy()


def stat(g):
    if len(g) < 30:
        return f"{len(g):6,} tr (too few)"
    a = g["r"].to_numpy()
    w, l_ = a[a > 0].sum(), -a[a < 0].sum()
    return f"{len(a):6,} tr  win {(a > 0).mean():4.0%}  avg {a.mean():+.2f}R  PF {w / l_ if l_ else np.nan:4.2f}  days {np.median(g['days']):.0f}"


print(f"Trades per rule, signals at the close, next-open entry. Last 3 years start {split.date()}.\n")
for name in sorted(tr["rule"].unique()):
    k = tr[tr["rule"] == name]
    print(f"===== {name}")
    print(f"  all 10 years        {stat(k)}")
    print(f"  last 3 years        {stat(k[k['recent']])}")
    print(f"  SPY uptrend         {stat(k[k['mkt']])}   | last 3y {stat(k[k['mkt'] & k['recent']])}")
    print(f"  SPY not in uptrend  {stat(k[~k['mkt']])}   | last 3y {stat(k[~k['mkt'] & k['recent']])}")
    yrs = (tr["sig"].max() - tr["sig"].min()).days / 365
    print(f"  about {len(k) / yrs / 252:.1f} trades per trading day across the market\n")

print(f"Would qualify on the latest close ({spy.index[-1].date()}): {len(today)}")
for name, sym, c, st in sorted(today)[:60]:
    print(f"  {name:<38} {sym:<6} close {c:<9} stop {st}")
for w in ("AMD", "MRNA", "SNDK", "NFLX", "NVDA", "MSFT", "INTC", "MU", "TSLA"):
    hits = [n for n, sy, _, _ in today if sy == w]
    print(f"  watchlist {w}: {', '.join(hits) if hits else 'no reversal signal'}")
