"""
Buy low, sell high: buying pullbacks in uptrending stocks and selling into the bounce, whole market,
10 years. Every setup is run with every exit, next to a control (random days in the same kind of
uptrending stock, same exits): a setup only has an edge if it beats the control.
Pick on 2016-2023, then check the pick on the last 3 years.

Entries: OPEN = next open | LIMIT = next session only, limit 0.5 ATR under the signal close.
Exits (stop checked first when stop and target share a bar; 5 bps slippage each way):
  bounce   sell at the first close above the 5-day average; stop 3 ATR; max 10 sessions
  +1R      sell at +1R; stop 2 ATR; max 20 sessions
  high     sell at the old 60-day high; stop 3 ATR; max 40 sessions
  trail    the scanner's own exit (4-ATR trail after +1R); stop 2 ATR; max 40 sessions
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signal_scanner as ss  # noqa: E402

SLIP = ss.SLIPPAGE_BPS / 1e4
EXITS = {"bounce": (3, 10), "+1R": (2, 20), "high": (3, 40), "trail": (2, 40)}


def trade(A, t, ex, limit):
    o, h, l, c, atr, ma5, hi60 = A
    n, i0, a = len(c), t + 1, atr[t]
    if i0 >= n or not a > 0:
        return None
    if limit:
        lim = c[t] - .5 * a
        if l[i0] > lim:
            return None
        e = min(o[i0], lim)
    else:
        e = o[i0]
    k, mx = EXITS[ex]
    risk = k * a
    stop = e - risk
    tgt = e + risk if ex == "+1R" else hi60[t] if ex == "high" else None
    if tgt is not None and tgt <= e:
        return None
    hh, armed = e, False
    for i in range(i0, n):
        px = None
        if l[i] <= stop:
            px = min(o[i], stop) if i > i0 else stop
        elif tgt is not None and h[i] >= tgt and (i > i0 or not limit):
            px = max(o[i], tgt) if i > i0 else tgt
        elif ex == "bounce" and i > i0 and c[i] > ma5[i]:
            px = c[i]
        elif i - i0 >= mx:
            px = c[i]
        if px is not None:
            e2, p2 = e * (1 + SLIP), px * (1 - SLIP)
            return (p2 - e2) / risk, p2 / e2 - 1, i - i0
        if ex == "trail":
            hh = max(hh, h[i])
            armed = armed or hh >= e + risk
            if armed:
                stop = max(stop, hh - 4 * atr[i])
    return None


def thin(mask, gap=10):
    out, last = [], -10**9
    for t in np.flatnonzero(mask):
        if t - last >= gap:
            out.append(int(t))
            last = t
    return out


def setups(d):
    c = d["close"]
    up = d["liquid"] & (c > d["ema200"]) & (d["ema50"] > d["ema200"]) & (d["ema200"] > d["ema200"].shift(20))
    r2 = ss.rsi(c, 2)
    below = d["dist_to_res"]
    lo60 = d["low"].rolling(60).min()
    place = (c - lo60) / (d["resistance"] - lo60)
    S = {
        "RSI2<10": up & (r2 < 10),
        "RSI2<5": up & (r2 < 5),
        "RSI2<10, 5-15% off high": up & (r2 < 10) & below.between(.05, .15),
        "dip to 50-day": up & (d["low"] <= d["ema50"]) & (c > d["ema50"] * .97) & (d["ema20"] > d["ema50"]) & (d["rsi"] < 50),
        "bottom quarter of range": up & (place <= .25),
        "3 ATR under 10-day high": up & ((d["high"].rolling(10).max() - c) >= 3 * d["atr"]),
        "coil (current early buy)": d["is_coil"],
        "TREND rule": ss.trend_signal(d),
    }
    return S, up


def analyse(data):
    spy = ss.add_indicators(data.pop(ss.COIL_MARKET_SYMBOL))
    spy_up = spy["close"] > spy["ema200"]
    rng, rows, ret = np.random.default_rng(3), [], {}
    for k, (sym, raw) in enumerate(data.items()):
        if len(raw) < ss.MIN_BARS:
            continue
        d = ss.add_indicators(raw)
        ret[sym] = (d["close"] / d["close"].shift(126) - 1).astype("float32")
        S, up = setups(d)
        warm = np.arange(len(d)) >= ss.WARMUP
        S["CONTROL random uptrend day"] = up & (rng.random(len(d)) < .04)
        A = [x.tolist() for x in (d["open"], d["high"], d["low"], d["close"], d["atr"],
                                  d["close"].rolling(5).mean(), d["resistance"])]
        mk = spy_up.reindex(d.index).ffill().fillna(False).to_numpy(bool)
        atrp = (d["atr"] / d["close"]).to_numpy()
        for name, m in S.items():
            for t in thin(m.fillna(False).to_numpy(bool) & warm):
                for lim in (False, True):
                    for ex in EXITS:
                        x = trade(A, t, ex, lim)
                        if x:
                            rows.append((sym, d.index[t], name, ex, lim, bool(mk[t]), atrp[t], *x))
        if k % 300 == 0:
            print(f"  {k}/{len(data)}", flush=True)
    T = pd.DataFrame(rows, columns=["sym", "date", "s", "ex", "lim", "mk", "atrp", "r", "pct", "bars"])
    for q in ("sym", "s", "ex"):
        T[q] = T[q].astype("category")
    pct = pd.DataFrame(ret).rank(axis=1, pct=True)
    T["rs"] = pct.to_numpy()[pct.index.get_indexer(T["date"]), pct.columns.get_indexer(T["sym"].astype(str))]
    split = T["date"].max() - pd.Timedelta(days=365 * 3)
    T["new"] = T["date"] >= split
    T["mo"] = T["date"].dt.to_period("M").astype(str)

    def st(g):
        if len(g) < 60:
            return "too few".ljust(55)
        z = g.groupby("mo")["r"].agg(["sum", "size"])
        m = g["r"].mean()
        se = np.sqrt(((z["sum"] - m * z["size"]) ** 2).sum()) / len(g)
        w, ls = g.loc[g["r"] > 0, "r"].sum(), -g.loc[g["r"] < 0, "r"].sum()
        return (f"n{len(g):>6} win {(g['r'] > 0).mean():>4.0%} {m:+.3f}R(+/-{2 * se:.2f}) PF{w / ls:5.2f} "
                f"{g['pct'].mean():+.2%} {g['bars'].mean():4.0f}d")

    print(f"\nsplit {split.date()}   (left: 2016-2023 | right: LAST 3 YEARS)   SPY above its 200-day only")
    B = T[T["mk"]]
    names = list(setups_order(T))
    for lim in (False, True):
        for ex in EXITS:
            print(f"\n=== {'LIMIT' if lim else 'OPEN'} entry, exit: {ex}")
            for s in names:
                g = B[(B["lim"] == lim) & (B["ex"] == ex) & (B["s"] == s)]
                print(f"  {s:<27}{st(g[~g['new']])} | {st(g[g['new']])}")
    print("\n=== filters (SPY above 200-day)")
    for s in ("RSI2<10", "3 ATR under 10-day high", "CONTROL random uptrend day"):
        for ex in ("bounce", "+1R", "high"):
            for lim in (False, True):
                g = B[(B["lim"] == lim) & (B["ex"] == ex) & (B["s"] == s)]
                for lab, q in (("RS top 30%", g["rs"] >= .7), ("RS top 10%", g["rs"] >= .9), ("RS below 50%", g["rs"] < .5),
                               ("ATR 3%+", g["atrp"] >= .03), ("ATR <2%", g["atrp"] < .02)):
                    f = g[q]
                    print(f"  {s[:12]:<13}{ex:<7}{'LIM' if lim else 'OPEN':<5}{lab:<13}{st(f[~f['new']])} | {st(f[f['new']])}")
    print("\n=== SPY BELOW its 200-day")
    for s in names:
        g = T[~T["mk"] & (T["ex"] == "bounce") & ~T["lim"] & (T["s"] == s)]
        print(f"  {s:<27}{st(g[~g['new']])} | {st(g[g['new']])}")
    print("\n=== by year, SPY above 200-day, avg R (win)")
    for s, ex, lim in (("RSI2<10", "bounce", False), ("RSI2<10", "bounce", True), ("RSI2<10", "high", True),
                       ("3 ATR under 10-day high", "bounce", True), ("CONTROL random uptrend day", "bounce", False)):
        g = B[(B["lim"] == lim) & (B["ex"] == ex) & (B["s"] == s)]
        print(f"  {s} {ex} {'LIM' if lim else 'OPEN'}: " + "  ".join(
            f"{y}:{v['r'].mean():+.2f}({(v['r'] > 0).mean():.0%})" for y, v in g.groupby(g["date"].dt.year)))
    print("\nToday's stock list (survivorship bias flatters dip-buying in particular).")


def setups_order(T):
    return sorted(T["s"].cat.categories, key=lambda x: (x.startswith("CONTROL"), x))


if __name__ == "__main__":
    t0 = time.time()
    data = ss.load_data(ss.all_us_stocks() + [ss.COIL_MARKET_SYMBOL], period="10y")
    print(f"{len(data)} stocks loaded", flush=True)
    analyse(data)
    print(f"{time.time() - t0:.0f}s")
