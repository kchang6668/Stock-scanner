"""
Can the REVERSAL WATCH buy-stop win more often? Filters known before the order is placed, and other exits.
Weak SPY only, trigger within 1 ATR, whole market. Cut-offs and the score are fitted on the years before the
last 3, then checked on the last 3 years.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signal_scanner as ss  # noqa: E402
from early_reversal_research import thin  # noqa: E402

SLIP = ss.SLIPPAGE_BPS / 1e4
# name: (target R, share sold there, stop to break-even after it, trail, max sessions)
EXITS = {"current": (None, 0, False, True, 40), "sell all +0.5R": (.5, 1, False, False, 20), "sell all +1R": (1, 1, False, False, 40),
         "sell all +1.5R": (1.5, 1, False, False, 40), "sell all +2R": (2, 1, False, False, 40),
         "half +1R, rest b/e + trail": (1, .5, True, True, 40), "half +1R, rest trail": (1, .5, False, True, 40),
         "10-day time exit": (None, 0, False, True, 10)}


def run(A, i0, entry, stop0, risk, ex):
    o, h, l, c, atr = A
    tgt, part, be, trail, mx = EXITS[ex]
    e, stop, left, got, hh, armed = entry * (1 + SLIP), stop0, 1.0, 0.0, entry, False
    if not (risk > 0 and stop < entry):
        return None
    for i in range(i0, len(c)):
        if l[i] <= stop:      # stop first when both are touched
            px = stop if i == i0 else min(o[i], stop)
            return got + left * (px * (1 - SLIP) - e) / risk
        if tgt and left == 1 and h[i] >= e + tgt * risk:
            px = e + tgt * risk if i == i0 else max(o[i], e + tgt * risk)
            got, left = part * (px * (1 - SLIP) - e) / risk, 1 - part
            if left == 0:
                return got
            if be:
                stop = max(stop, e)
        if i - i0 >= mx:
            return got + left * (c[i] * (1 - SLIP) - e) / risk
        if trail:
            hh = max(hh, h[i])
            armed = armed or hh >= e + risk
            if armed:
                stop = max(stop, hh - 4 * atr[i])
    return None


def st(g, col="current"):
    r = g[col].dropna()
    if len(r) < 60:
        return f"n{len(r):>5} too few".ljust(47)
    z = r.groupby(g.loc[r.index, "date"].dt.to_period("M")).agg(["sum", "size"])
    m = r.mean()
    se = np.sqrt(((z["sum"] - m * z["size"]) ** 2).sum()) / len(r)
    return f"n{len(r):>5} win {(r > 0).mean():4.0%} {m:+.2f}R(+/-{2 * se:.2f}) PF{r[r > 0].sum() / -r[r < 0].sum():5.2f}".ljust(47)


def main():
    data = ss.load_data(ss.all_us_stocks() + [ss.COIL_MARKET_SYMBOL], period="10y")
    spy = ss.add_indicators(data.pop(ss.COIL_MARKET_SYMBOL))
    weak = ~ss.coil_market_ok_series(spy)
    S = pd.DataFrame({"spy_vs200": spy["close"] / spy["ema200"] - 1, "spy_vs20": spy["close"] / spy["ema20"] - 1,
                      "spy_5d": spy["close"].pct_change(5), "spy_rsi": spy["rsi"],
                      "spy_atr": spy["atr"] / spy["close"]})
    spy_gap = (spy["open"] / spy["close"].shift(1) - 1)
    rows, mom, above = [], {}, {}
    for sym, raw in data.items():
        if len(raw) < ss.MIN_BARS:
            continue
        d = ss.add_indicators(raw)
        mom[sym], above[sym] = d["close"].pct_change(126).astype("float32"), (d["close"] > d["ema20"]).astype("float32")
        A = o, h, l, c, atr = [d[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr")]
        T, near = d["revw_trigger"].to_numpy(), ((d["revw_trigger"] - d["close"]) / d["atr"]).to_numpy()
        wk = weak.reindex(d.index).ffill().fillna(False).to_numpy(bool)
        F = pd.DataFrame({
            "dist_atr": near, "stop_pct": 1 - d["revw_stop"] / d["revw_trigger"], "stop_atr": (d["revw_trigger"] - d["revw_stop"]) / d["atr"],
            "atr_pct": d["atr"] / d["close"], "below_high": 1 - d["revw_trigger"] / d["revw_hi59"],
            "vs_ema20": d["close"] / d["ema20"] - 1, "vs_ema50": d["close"] / d["ema50"] - 1, "vs_ema200": d["close"] / d["ema200"] - 1,
            "ema200_slope": d["ema200"].pct_change(20), "rsi": d["rsi"], "adx": d["adx"], "vol_5_20": d["vol_avg5"] / d["vol_avg20"],
            "ret_5d": c / d["close"].shift(5) - 1, "log_dollar_vol": np.log10(d["dollar_vol20"]),
            "higher_low_by": (d["revw_low9"] - d["revw_prior_low"]) / d["atr"]}, index=d.index)
        cand = np.flatnonzero(np.isfinite(T) & wk & (near >= 0) & (near < 1))
        cand = [t for t in cand if t + 1 < len(c) and h[t + 1] > T[t] and o[t + 1] <= T[t] + ss.MAX_CHASE_ATR * atr[t]]
        stop = d["revw_stop"].to_numpy()
        for t in thin(cand):
            e = max(o[t + 1], T[t])
            rows.append(dict(sym=sym, date=d.index[t], next=d.index[t + 1], **F.iloc[t], stock_gap=o[t + 1] / c[t] - 1,
                             **{x: run(A, t + 1, e, stop[t], T[t] - stop[t], x) for x in EXITS}))
    X = pd.DataFrame(rows)
    pct = pd.DataFrame(mom).rank(axis=1, pct=True)
    X["rs_6m"] = pct.to_numpy()[pct.index.get_indexer(X["date"]), pct.columns.get_indexer(X["sym"])]
    X["breadth20"] = pd.DataFrame(above).mean(axis=1).reindex(X["date"]).to_numpy()
    for k in S:
        X[k] = S[k].reindex(X["date"]).to_numpy()
    X["spy_gap"] = spy_gap.reindex(X["next"]).to_numpy()
    X = X.dropna(subset=["current"]).reset_index(drop=True)
    split = max(X["date"].max(), spy.index[-1]) - pd.Timedelta(days=3 * 365)
    old, new = X[X["date"] < split], X[X["date"] >= split]
    print(f"\nRESULTS split {split.date()}  (left: before | right: last 3 years)")
    print("--- exits, all trades")
    for x in EXITS:
        print(f"  {x:<28}{st(old, x)}| {st(new, x)}")
    feats = [k for k in X.columns if k not in EXITS and k not in ("sym", "date", "next")]
    print("--- filters, current exit: bottom / middle / top third (cut-offs from the old years)")
    for f in feats:
        a, b = old[f].quantile([1 / 3, 2 / 3])
        for lab, q in ((f"low  <{a:.3g}", lambda g: g[f] < a), ("mid", lambda g: g[f].between(a, b)), (f"high >{b:.3g}", lambda g: g[f] > b)):
            print(f"  {f:<15}{lab:<14}{st(old[q(old)])}| {st(new[q(new)])}")
    # one score from everything, fitted on the old years only (ridge logistic regression on "won")
    med, sd = old[feats].median(), old[feats].std()
    Z = lambda g: np.c_[np.ones(len(g)), ((g[feats].fillna(med) - med) / sd).clip(-3, 3).to_numpy()]
    for lab, use in (("all", feats), ("stock only", [f for f in feats if not f.startswith("spy") and f != "breadth20"])):
        m = np.r_[True, [f in use for f in feats]]
        A_, y, w = Z(old)[:, m], (old["current"] > 0).to_numpy(float), np.zeros(m.sum())
        for _ in range(30):
            p = 1 / (1 + np.exp(-A_ @ w))
            H = A_.T @ (A_ * (p * (1 - p))[:, None]) + 50 * np.eye(len(w))
            w -= np.linalg.solve(H, A_.T @ (p - y) + 50 * np.r_[0, w[1:]])
        so, sn = A_ @ w, Z(new)[:, m] @ w
        print(f"--- score ({lab}):", {f: round(v, 2) for f, v in sorted(zip(use, w[1:]), key=lambda x: -abs(x[1]))[:8]})
        for q0, q1 in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1), (.8, 1)):
            lo, hi = np.quantile(so, [q0, q1])
            hi = np.inf if q1 == 1 else hi
            lo = -np.inf if q0 == 0 else lo
            go, gn = old[(so >= lo) & (so < hi)], new[(sn >= lo) & (sn < hi)]
            for x in ("current", "sell all +1R", "half +1R, rest b/e + trail"):
                print(f"  score {q0:.0%}-{q1:.0%} {x:<28}{st(go, x)}| {st(gn, x)}")
    print("--- by year, current exit / sell all +1R")
    for y, g in X.groupby(X["date"].dt.year):
        print(f"  {y} {st(g)}| {st(g, 'sell all +1R')}")
    print("--- market gates: price swing of SPY (ATR / price) the night before")
    for th in (.012, .015, .0175, .0194, .022):
        for lab, q in ((f"SPY ATR <  {th:.2%}", lambda g: g["spy_atr"] < th), (f"SPY ATR >= {th:.2%}", lambda g: g["spy_atr"] >= th)):
            for x in ("current", "sell all +1R"):
                print(f"  {lab} {x:<13}{st(old[q(old)], x)}| {st(new[q(new)], x)}")
    print("--- inside / outside the 1.94% gate, does anything about the stock help?")
    for lab, m in (("calm", X["spy_atr"] < .0194), ("volatile", X["spy_atr"] >= .0194)):
        for f, c in (("atr_pct", .0527), ("stop_pct", .152), ("below_high", .211), ("rs_6m", .537), ("higher_low_by", .547)):
            for side, q in (("above", X[f] > c), ("below", X[f] <= c)):
                g = X[m & q]
                print(f"  {lab:<9}{f:<14}{side} {c:<6}{st(g[g['date'] < split])}| {st(g[g['date'] >= split])}")
    print("--- every weak spell (a new one after 30+ days without a trade)")
    dd = np.sort(X["date"].unique())
    ep = pd.Series((np.diff(dd, prepend=dd[0]) > np.timedelta64(30, "D")).cumsum(), index=dd)
    X["ep"] = X["date"].map(ep)
    for (e, v), g in X.groupby(["ep", X["spy_atr"] >= .0194]):
        r = g["current"]
        print(f"  {g['date'].min().date()} to {g['date'].max().date()} {'VOLATILE' if v else 'calm    '} n{len(g):>5} on {g['date'].nunique():>3} days "
              f"win {(r > 0).mean():4.0%} {r.mean():+.2f}R | +1R exit win {(g['sell all +1R'] > 0).mean():4.0%} {g['sell all +1R'].mean():+.2f}R")
    m = spy.iloc[-1]
    print(f"--- today {spy.index[-1].date()}: SPY ATR {m['atr'] / m['close']:.2%}, vs 200-day {m['close'] / m['ema200'] - 1:+.2%}, "
          f"vs 20-day {m['close'] / m['ema20'] - 1:+.2%}, weak={bool(weak.iloc[-1])}, last 10 ATR%: "
          + " ".join(f"{v:.2%}" for v in (spy["atr"] / spy["close"]).tail(10)))
    print("END")


if __name__ == "__main__":
    main()
