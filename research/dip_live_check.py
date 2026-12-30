"""
The BUY THE DIP rule exactly as it can be traded from an after-the-close alert: limit order for the
next session only, sold at the NEXT OPEN after the bounce shows up (or by a resting limit sell).
Same universe, costs and market filter as buy_low_research.py. Stop 3 ATR under the fill, max 10 sessions.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_scanner as ss  # noqa: E402
from buy_low_research import SLIP, thin  # noqa: E402

EX = {"bounce, sell at that close": None, "bounce, sell at NEXT OPEN": None,
      "limit sell +1 ATR": 1.0, "limit sell +1.5 ATR": 1.5, "limit sell +2 ATR": 2.0}


def trade(A, t, ex):
    o, h, l, c, atr, ma5 = A
    n, i0 = len(c), t + 1
    if i0 >= n:
        return None
    lim = c[t] - .5 * atr[t]
    if l[i0] > lim:
        return None
    e = min(o[i0], lim)
    risk, tg = 3 * atr[t], EX[ex]
    stop, tgt = e - risk, e + tg * atr[t] if tg else None
    sell_open = False
    for i in range(i0, n):
        px = None
        if sell_open:
            px = o[i]
        elif l[i] <= stop:
            px = min(o[i], stop) if i > i0 else stop
        elif tgt and i > i0 and h[i] >= tgt:
            px = max(o[i], tgt)
        elif i > i0 and ((not tgt and c[i] > ma5[i]) or i - i0 >= 10):
            if ex.endswith("NEXT OPEN") or tgt:
                sell_open = True
            else:
                px = c[i]
        if px is not None:
            a, b = e * (1 + SLIP), px * (1 - SLIP)
            return (b - a) / risk, b / a - 1, i - i0
    return None


def main(data):
    spy = ss.add_indicators(data.pop(ss.COIL_MARKET_SYMBOL))
    ok = spy["close"] > spy["ema200"]
    rows, ret, rng = [], {}, np.random.default_rng(5)
    for sym, raw in data.items():
        if len(raw) < ss.MIN_BARS:
            continue
        d = ss.add_indicators(raw)
        ret[sym] = (d["close"] / d["close"].shift(126) - 1).astype("float32")
        c = d["close"]
        atrp = d["atr"] / c
        base = (d["liquid"] & (c > d["ema200"]) & (d["ema50"] > d["ema200"]) & (d["ema200"] > d["ema200"].shift(20))
                & (atrp >= .03) & ok.reindex(d.index).ffill().fillna(False).astype(bool)
                & (np.arange(len(d)) >= ss.WARMUP))
        r2 = ss.rsi(c, 2)
        A = [x.tolist() for x in (d["open"], d["high"], d["low"], c, d["atr"], c.rolling(5).mean())]
        for s, m in (("dip", base & (r2 < 10)), ("control", base & (rng.random(len(d)) < .06))):
            for t in thin(m.to_numpy(bool)):
                for ex in EX:
                    x = trade(A, t, ex)
                    rows.append((sym, d.index[t], s, ex, atrp.iat[t], r2.iat[t], *(x or (np.nan,) * 3)))
    T = pd.DataFrame(rows, columns="sym date s ex atrp r2 r pct bars".split())
    P = pd.DataFrame(ret).rank(axis=1, pct=True)
    T["rs"] = P.to_numpy()[P.index.get_indexer(T["date"]), P.columns.get_indexer(T["sym"])]
    T["rank"] = T.groupby(["s", "ex", "date"])["rs"].rank(ascending=False, method="first")
    split = T["date"].max() - pd.Timedelta(days=365 * 3)

    def st(g):
        k = g.dropna(subset=["r"])
        if len(k) < 50:
            return f"{len(k)} trades"
        z = k.groupby(k["date"].dt.to_period("M"))["r"].agg(["sum", "size"])
        m = k["r"].mean()
        se = np.sqrt(((z["sum"] - m * z["size"]) ** 2).sum()) / len(k)
        w, ls = k["r"][k["r"] > 0], -k["r"][k["r"] < 0]
        return (f"n{len(k):>5} fill {len(k) / len(g):.0%} win {(k['r'] > 0).mean():.0%} {m:+.3f}R(+/-{2 * se:.2f}) "
                f"w{w.mean():+.2f}/l{-ls.mean():+.2f} PF{w.sum() / ls.sum():.2f} {k['pct'].mean():+.2%} {k['bars'].mean():.1f}d")

    print(f"\nsplit {split.date()}  (2016-2023 | last 3 years)")
    for lab, q in (("all", T["rs"] >= 0), ("RS top 30%", T["rs"] >= .7), ("RS top half", T["rs"] >= .5),
                   ("best 10 a day by RS", T["rank"] <= 10), ("best 5 a day by RS", T["rank"] <= 5)):
        for s in ("dip", "control"):
            print(f"\n{s}: {lab}")
            for ex in EX:
                g = T[q & (T["s"] == s) & (T["ex"] == ex)]
                print(f"  {ex:<27}{st(g[g['date'] < split])} | {st(g[g['date'] >= split])}")
    for ex in list(EX)[1:4]:
        g = T[(T["s"] == "dip") & (T["ex"] == ex) & (T["rs"] >= .7)].dropna(subset=["r"])
        print(ex, "RS top 30% by year:", "  ".join(f"{y}:{v['r'].mean():+.2f}({(v['r'] > 0).mean():.0%},{len(v)})"
                                                   for y, v in g.groupby(g["date"].dt.year)))


if __name__ == "__main__":
    main(ss.load_data(ss.all_us_stocks() + [ss.COIL_MARKET_SYMBOL], period="10y"))
    print("DONE")
