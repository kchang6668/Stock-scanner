"""
Can a REVERSAL be bought during market hours instead of after the close that confirms it?
Weak markets only (SPY not in an uptrend at the PRIOR close, all that is known during the day). Same exits everywhere
(4-ATR trail after +1R, 40 sessions, 5 bps slippage). Picks were compared on both halves of the history.

Part 1, daily bars, 10 years:
  OPEN   the current plan: confirmed at the close, bought at the next open (skipped above close + 0.5 ATR)
  CLOSE  bought at the confirming close itself (what a perfect check minutes before the close would get)
  STOP   armed the night before, bought the moment price touches the trigger, confirmed or not
Part 2, hourly bars, last ~2 years: check the rule at 10:30 ... 15:30 ET and buy right then.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signal_scanner as ss  # noqa: E402

SLIP = ss.SLIPPAGE_BPS / 1e4
RULES = ("higher_low", "reclaim")
CHECKS = ("10:30", "11:30", "12:30", "13:30", "14:30", "15:30")


def run(A, first, i0, entry, stop, risk):
    """Exit rules of ss.track_replay. first = first daily bar on which the stop is checked, i0 = entry bar."""
    o, h, l, c, atr = A
    if not risk > 0 or not stop < entry:
        return None
    e = entry * (1 + SLIP)
    pos = dict(entry=e, stop=stop, risk=risk, high=e, armed=False)
    for i in range(first, len(c)):
        if l[i] <= pos["stop"]:
            px = pos["stop"] if i == i0 and entry != o[i] else min(o[i], pos["stop"])
        elif i - i0 >= ss.MAX_HOLD_DAYS:
            px = c[i]
        else:
            ss.update_trail(pos, h[i], atr[i])
            continue
        return (px * (1 - SLIP) - e) / risk
    return None


def prep(d):
    p = {}
    lo10 = d["low"].rolling(10).min()
    p["prior_low"] = d["low"].shift(10).rolling(20).min()
    p["lo10"], p["hi10"] = lo10, d["high"].rolling(10).max()
    p["hi60"], p["lo9"] = d["high"].rolling(60).max(), d["low"].rolling(9).min()
    p["prior_low_next"] = d["low"].shift(9).rolling(20).min()   # the window as it will stand tomorrow
    p["hi59"] = d["high"].rolling(59).max()
    p["up200"] = d["ema200"] > d["ema200"].shift(20)
    p["ok"] = d["liquid"] & d["score"].notna()
    return pd.DataFrame(p)


def thin(ts, gap=10):
    out, last = [], -10**9
    for t in ts:
        if t - last >= gap:
            out.append(int(t))
            last = t
    return out


def armed(d, p):
    """Known after the close of bar t: tomorrow's trigger price for each rule (NaN = not armed)."""
    hl = p["hi10"].where(p["ok"] & (p["lo9"] > p["prior_low_next"]) & (d["close"] <= p["hi10"])
                         & (p["hi10"] <= .9 * p["hi59"]))
    below = 1 - d["ema20"] / p["hi59"]
    rc = d["ema20"].where(p["ok"] & p["up200"] & (d["close"] <= d["ema20"]) & below.between(.10, .35))
    return {"higher_low": hl, "reclaim": rc}


def st(g):
    if len(g) < 40:
        return f"n{len(g):>5} too few".ljust(47)
    m, z = g["r"].mean(), g.groupby(g["date"].dt.to_period("M"))["r"].agg(["sum", "size"])
    se = np.sqrt(((z["sum"] - m * z["size"]) ** 2).sum()) / len(g)
    w, ls = g.loc[g["r"] > 0, "r"].sum(), -g.loc[g["r"] < 0, "r"].sum()
    return f"n{len(g):>5} win {(g['r'] > 0).mean():>4.0%} {m:+.2f}R(+/-{2 * se:.2f}) PF{w / ls if ls else 9:5.2f}".ljust(47)


def daily(D, weak):
    rows, arm = [], []
    for sym, d in D.items():
        p = prep(d)
        wk = weak.reindex(d.index).ffill().fillna(False).to_numpy(bool)
        wkp = np.r_[False, wk[:-1]]
        A = o, h, l, c, atr = [d[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr")]
        rstop, ok, lo10 = d["rev_stop"].to_numpy(), p["ok"].to_numpy(bool), p["lo10"].to_numpy()
        trg = armed(d, p)
        for rule in RULES:
            sig = d["rev_" + rule].to_numpy(bool)
            for t in thin(np.flatnonzero(sig & ok & wkp)):
                if t + 1 >= len(c):
                    continue
                risk = c[t] - rstop[t]
                if rstop[t] < o[t + 1] <= c[t] + ss.MAX_CHASE_ATR * atr[t]:
                    rows.append((sym, d.index[t], rule, "OPEN", run(A, t + 1, t + 1, o[t + 1], rstop[t], risk)))
                rows.append((sym, d.index[t], rule, "CLOSE", run(A, t + 1, t, c[t], rstop[t], risk)))
            T = trg[rule].to_numpy()
            near = (T - c) / atr
            for band, lo, hi in (("STOP <0.5ATR", 0, .5), ("STOP 0.5-1ATR", .5, 1), ("STOP 1-2ATR", 1, 2)):
                cand = np.flatnonzero(np.isfinite(T) & wk & (near >= lo) & (near < hi))
                cand = cand[cand + 1 < len(c)]
                for t in cand:
                    hit = h[t + 1] > T[t]
                    arm.append((d.index[t], rule, band, hit, hit and bool(sig[t + 1]), hit and c[t + 1] > T[t]))
                fills = [t for t in cand if h[t + 1] > T[t] and o[t + 1] <= T[t] + ss.MAX_CHASE_ATR * atr[t]]
                for t in thin(fills):
                    stop = min(lo10[t] - .25 * atr[t], T[t] - atr[t])
                    e = max(o[t + 1], T[t])
                    rows.append((sym, d.index[t + 1], rule, band, run(A, t + 1, t + 1, e, stop, T[t] - stop)))
    R = pd.DataFrame(rows, columns=["sym", "date", "rule", "how", "r"]).dropna(subset=["r"])
    split = max(d.index[-1] for d in D.values()) - pd.Timedelta(days=3 * 365)
    print(f"\n=== DAILY, weak market. left: before {split.date()} | right: last 3 years")
    for rule in RULES:
        for how in ("OPEN", "CLOSE", "STOP <0.5ATR", "STOP 0.5-1ATR", "STOP 1-2ATR"):
            g = R[(R["rule"] == rule) & (R["how"] == how)]
            print(f"  {rule:<11}{how:<15}{st(g[g['date'] < split])}| {st(g[g['date'] >= split])}")
    M = pd.DataFrame(arm, columns=["date", "rule", "band", "hit", "confirmed", "held"])
    print("\nArmed the night before: how many a day, touched the trigger next day, of those confirmed at the close")
    for (rule, band), g in M.groupby(["rule", "band"]):
        t = g[g["hit"]]
        print(f"  {rule:<11}{band:<15}{len(g) / g['date'].nunique():6.1f}/day  touched {g['hit'].mean():.0%}  "
              f"full signal {t['confirmed'].mean():.0%}  closed above trigger {t['held'].mean():.0%}")


def intraday(D, weak, H):
    fr = {k: [] for k in CHECKS}
    day = {}
    for sym, x in H.items():
        d = D[sym]
        x = x.copy()
        x["day"], x["t"] = x.index.normalize(), x.index.strftime("%H:%M")
        g = x.groupby("day")
        x["hh"], x["ll"], x["vv"] = g["high"].cummax(), g["low"].cummin(), g["volume"].cumsum()
        x["rem"] = x["low"][::-1].groupby(x["day"][::-1]).cummin()[::-1]
        x["rem"] = x.groupby("day")["rem"].shift(-1)
        x["k"] = d["close"].reindex(x["day"]).to_numpy() / g["close"].transform("last").to_numpy()
        # a bar is labelled by its start: the 09:30 bar is complete at 10:30
        x["chk"] = x["t"].map(dict(zip(("09:30", "10:30", "11:30", "12:30", "13:30", "14:30"), CHECKS)))
        x = x.dropna(subset=["chk", "k"])
        x["fr"] = x["vv"] / d["volume"].reindex(x["day"]).to_numpy()
        for k, q in x.groupby("chk"):
            fr[k].append(q["fr"].median())
        day[sym] = x
    fr = {k: float(np.nanmedian(v)) for k, v in fr.items()}
    print("\nShare of the day's volume done by each check:", {k: round(v, 2) for k, v in fr.items()})
    rows, seen, base = [], [], []
    for sym, x in day.items():
        d = D[sym]
        p = prep(d)
        wk = weak.reindex(d.index).ffill().fillna(False).to_numpy(bool)
        A = o, h, l, c, atr = [d[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr")]
        ok, lo9 = p["ok"].to_numpy(bool), p["lo9"].to_numpy()
        pl, hi10, hi59, up200 = (p[k].to_numpy() for k in ("prior_low_next", "hi10", "hi59", "up200"))
        ema, va = d["ema20"].to_numpy(), d["vol_avg20"].to_numpy()
        full = {r: d["rev_" + r].to_numpy(bool) & ok for r in RULES}
        rstop = d["rev_stop"].to_numpy()
        pos = d.index.get_indexer(x["day"])
        early = {}
        for t, chk, px, hh, ll, vv, rem, k in zip(pos, x["chk"], x["close"], x["hh"], x["ll"], x["vv"], x["rem"], x["k"]):
            if t < 1 or t + 1 >= len(c) or not wk[t - 1] or not ok[t - 1]:
                continue
            px, hh, ll, rem = px * k, hh * k, ll * k, rem * k
            y, lo = t - 1, min(lo9[t - 1], ll)
            bh = 1 - px / max(hi59[y], hh)
            a = (atr[y] * 13 + max(hh - ll, abs(hh - c[y]), abs(ll - c[y]))) / 14
            now = {"higher_low": lo > pl[y] and bh >= .10 and px > hi10[y],
                   "reclaim": .10 <= bh <= .35 and up200[y] and px > ema[y] and c[y] <= ema[y] and vv / fr[chk] / va[y] >= 1.2}
            stop = min(lo - .25 * a, px - a)
            for r in RULES:
                if full[r][t]:
                    seen.append((r, chk, now[r]))
                if now[r]:
                    out = ((stop * (1 - SLIP) - px * (1 + SLIP)) / (px - stop) if rem <= stop
                           else run(A, t + 1, t, px, stop, px - stop))
                    rows.append((sym, d.index[t], r, chk, bool(full[r][t]), out, px / hi10[y] - 1, t))
        for r in RULES:
            for t in np.flatnonzero(full[r]):
                if 0 < t < len(c) - 1 and wk[t - 1] and d.index[t] >= x["day"].min() and rstop[t] < o[t + 1] <= c[t] + ss.MAX_CHASE_ATR * atr[t]:
                    base.append((sym, d.index[t], r, "close", True, run(A, t + 1, t + 1, o[t + 1], rstop[t], c[t] - rstop[t]), 0, t))
    cols = ["sym", "date", "rule", "chk", "held", "r", "ext", "t"]
    R, B, S = pd.DataFrame(rows, columns=cols), pd.DataFrame(base, columns=cols), pd.DataFrame(seen, columns=["rule", "chk", "now"])
    days = pd.concat([R, B])["date"].nunique()
    print(f"=== HOURLY, {min(x['day'].min() for x in day.values()).date()} on, {days} weak-market days with signals")

    def one(g):  # one trade per stock per 10 sessions, as the alerts do
        keep = [i for _, q in g.sort_values("t").groupby("sym") for i in q.index[np.isin(q["t"], thin(q["t"]))]]
        return g.loc[keep].dropna(subset=["r"])
    for r in RULES:
        print(f"  {r:<11}{'next open':<10}{len(B[B['rule'] == r]) / days:5.1f}/day {'':<38}{st(one(B[B['rule'] == r]))}")
        for k in CHECKS:
            g = R[(R["rule"] == r) & (R["chk"] == k)]
            s = S[(S["rule"] == r) & (S["chk"] == k)]
            print(f"  {r:<11}{k:<10}{len(g) / days:5.1f}/day  still valid at close {g['held'].mean():4.0%}  "
                  f"catches {s['now'].mean():4.0%}  {st(one(g))}")


def main():
    t0 = time.time()
    data = ss.load_data(ss.all_us_stocks() + [ss.COIL_MARKET_SYMBOL], period="10y")
    spy = ss.add_indicators(data.pop(ss.COIL_MARKET_SYMBOL))
    weak = ~ss.coil_market_ok_series(spy)
    print(f"{len(data)} stocks, weak on {weak.mean():.0%} of days, {time.time() - t0:.0f}s", flush=True)
    D = {s: ss.add_indicators(x) for s, x in data.items() if len(x) >= ss.MIN_BARS}
    daily(D, weak)
    print(f"{time.time() - t0:.0f}s", flush=True)
    import yfinance as yf
    H, syms = {}, list(D)
    for i in range(0, len(syms), 40):
        try:
            raw = yf.download(syms[i:i + 40], period="729d", interval="1h", auto_adjust=True, group_by="ticker",
                              threads=True, progress=False)
        except Exception as exc:
            print("hourly batch failed", exc)
            continue
        for s in syms[i:i + 40]:
            if s in raw.columns.get_level_values(0):
                x = raw[s].dropna().rename(columns=str.lower)
                if len(x) > 200:
                    x.index = x.index.tz_convert("America/New_York").tz_localize(None)
                    H[s] = x[["open", "high", "low", "close", "volume"]]
        time.sleep(.5)
    print(f"{len(H)} stocks with hourly bars, {time.time() - t0:.0f}s", flush=True)
    intraday(D, weak, H)
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
