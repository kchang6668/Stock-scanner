"""
Buying BEFORE the breakout vs buying AS it breaks out, on the scanner's own BREAKOUT WATCH (COIL)
signals. Whole market, 10 years, same signals for every entry, the scanner's stop / 4-ATR trail /
40-session exit, 5 bps slippage. Signals only while SPY passes the market filter; the same stock is
not signalled again within 10 sessions.

  STOP   : today's rule, a buy-stop above the 60-day high, live for 10 sessions
  EARLY  : buy at the next open, while still under the high (skipped if it opens above the buy-stop)
  +CUT   : EARLY, but sell at the close of session 10 if it still has not made a new high
  TIGHT  : EARLY with a stop 1.5 ATR under the close instead of under the base
  DIP    : limit order 0.5 ATR under the close, live for 5 sessions

Controls (EARLY rules, no COIL): liquid uptrend stocks within 8% of the high that are NOT coiled, and
any liquid uptrend stock (sampled). If EARLY does not beat these, the setup itself adds nothing.
A filter only counts if it helps in both 2016-2023 and the last 3 years. Cut-offs were set beforehand.
"""
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import breakout_model as bm  # noqa: E402
import signal_scanner as ss  # noqa: E402
from edge_research import earnings_calendar  # noqa: E402

YEARS, GAP = 10, 10
SLIP = ss.SLIPPAGE_BPS / 1e4
MODES = ("STOP", "EARLY", "EARLY+CUT", "TIGHT", "DIP")


def trade(A, t, mode):
    """One signal on bar t. Returns (r, pct, bars held) or None if never entered / not finished."""
    o, h, l, c, atr, trig, base = A
    n, i0, stop = len(c), None, base[t]
    if mode == "TIGHT":
        stop = max(stop, c[t] - ss.ATR_STOP_MULT * atr[t])
    if mode == "STOP":
        for i in range(t + 1, min(n, t + 1 + ss.COIL_VALID_DAYS)):
            if h[i] >= trig[t]:
                i0, e = i, max(o[i], trig[t])
                break
        risk = trig[t] - stop
    elif mode == "DIP":
        lim = c[t] - 0.5 * atr[t]
        for i in range(t + 1, min(n, t + 6)):
            if l[i] <= lim:
                i0, e = i, min(o[i], lim)
                break
        risk = lim - stop
    else:
        if t + 1 < n and stop < o[t + 1] < trig[t]:
            i0, e = t + 1, o[t + 1]
            risk = e - stop
    if i0 is None or risk <= 0 or e <= stop:
        return None
    e *= 1 + SLIP
    pos = dict(entry=e, stop=stop, risk=risk, high=e, armed=False)
    for i in range(i0, n):
        px = None
        if l[i] <= pos["stop"]:
            px = min(o[i], pos["stop"]) if i > i0 else pos["stop"]
        elif i - i0 >= ss.MAX_HOLD_DAYS:
            px = c[i]
        elif mode == "EARLY+CUT" and i == t + bm.BO_WINDOW and h[t + 1:i + 1].max() < trig[t]:
            px = c[i]
        if px is not None:
            px *= 1 - SLIP
            return (px - e) / risk, px / e - 1, i - i0
        ss.update_trail(pos, h[i], atr[i])
    return None


def thin(mask, gap=GAP):
    out, last = [], -10**9
    for t in np.flatnonzero(mask):
        if t - last >= gap:
            out.append(t)
            last = t
    return out


def main():
    end = date.today()
    cal = {}
    try:  # slow (one request per day, 10 years) and sometimes throttled, so only with --earnings
        cal = {} if "--earnings" not in sys.argv else earnings_calendar(end - timedelta(days=365 * YEARS), end + timedelta(days=30))
    except Exception as exc:
        print(f"Earnings calendar failed ({exc})")
    print("Downloading prices", flush=True)
    data = ss.load_data(ss.all_us_stocks() + [ss.COIL_MARKET_SYMBOL], period=f"{YEARS}y")
    print(f"{len(data)} stocks loaded", flush=True)
    analyse(data, cal)


def analyse(data, cal):
    spy = ss.add_indicators(data.pop(ss.COIL_MARKET_SYMBOL))
    ok_mkt = ss.coil_market_ok_series(spy)
    rng, rows, cands, ret = np.random.default_rng(7), [], [], {}
    for k, (sym, raw) in enumerate(data.items()):
        if len(raw) < ss.MIN_BARS:
            continue
        d = bm.add_labels(bm.add_features(ss.add_indicators(raw), spy))
        ret[sym] = d["f_ret126"].astype("float32")
        s = d[d["cand"] & d["y_fill"].notna()]
        if len(s):
            cands.append(s[bm.FEATURES + ["y_fill", "y_win"]].copy())
        A = [d[x].to_numpy() for x in ("open", "high", "low", "close", "atr", "coil_trigger", "coil_stop")]
        mk = ok_mkt.reindex(d.index).ffill().fillna(False).astype(bool).to_numpy()
        up = ((d["close"] > d["ema50"]) & (d["ema50"] > d["ema200"]) & d["liquid"]).to_numpy().copy()
        up[:ss.WARMUP] = False
        coil, cand = d["is_coil"].to_numpy() & mk, d["cand"].to_numpy() & mk
        groups = dict(coil=thin(coil),
                      near=[t for t in thin(cand & ~d["is_coil"].to_numpy()) if rng.random() < .25],
                      any=[t for t in thin(up & mk) if rng.random() < .2])
        rep = pd.DatetimeIndex(sorted(cal.get(sym, ())))
        for g, ts in groups.items():
            for t in ts:
                dt = d.index[t]
                j = rep.searchsorted(dt, side="right")
                row = dict(sym=sym, date=dt, g=g, dist=d["dist_to_res"].iat[t], cand=bool(d["cand"].iat[t]),
                           atrp=A[4][t] / A[3][t], riskatr=(A[3][t] - A[6][t]) / A[4][t],
                           earn=(np.busday_count(dt.date(), rep[j].date()) if j < len(rep) else np.nan),
                           broke=bool((A[1][t + 1:t + 11] >= A[5][t]).any()) if t + 10 < len(d) else np.nan)
                for m in (MODES if g == "coil" else ("EARLY",)):
                    if g != "coil" and not np.isfinite(A[6][t]):
                        continue
                    x = trade(A, t, m)
                    row[m], row[m + "_pct"], row[m + "_bars"] = x if x else (np.nan,) * 3
                if g == "coil":
                    row.update({f: d[f].iat[t] for f in bm.FEATURES})
                rows.append(row)
        if k % 400 == 0:
            print(f"  {k}/{len(data)}", flush=True)
    T = pd.DataFrame(rows)
    pct = pd.DataFrame(ret).rank(axis=1, pct=True)
    T["rs"] = [pct.at[a, b] for a, b in zip(T["date"], T["sym"])]
    split = T["date"].max() - pd.Timedelta(days=365 * 3)
    C = pd.concat(cands)
    m = bm.fit(C[C.index < split])
    tc = C[C.index >= split]
    pt = bm.predict(m, tc)
    f = (tc["y_fill"] == 1).to_numpy()
    m["cal_fill"] = bm._calib_map(pt["p_fill"].to_numpy(), tc["y_fill"].to_numpy(float))
    m["cal_win"] = bm._calib_map(pt["p_win"].to_numpy()[f], tc["y_win"].to_numpy(float)[f])
    K = T[T["g"] == "coil"].copy()
    K["p_fill"] = K["p_win"] = np.nan
    good = (K["cand"] & K[bm.FEATURES].notna().all(axis=1)).to_numpy()
    p = bm.predict(m, K[good])
    K.loc[good, "p_fill"], K.loc[good, "p_win"] = p["p_fill"].to_numpy(), p["p_win"].to_numpy()
    print(f"\n{len(K):,} breakout-watch signals, {K['date'].min().date()} .. {K['date'].max().date()}; "
          f"split {split.date()}; {K['broke'].mean():.0%} reached the buy-stop within 10 sessions")

    def line(name, g, mode="EARLY"):
        x = g[mode].dropna()
        if len(x) < 30:
            return print(f"  {name:<44} {len(x)} trades, too few")
        se = g.loc[x.index].groupby(g.loc[x.index, "date"].dt.to_period("M"))[mode].agg(["sum", "size"])
        # month-clustered standard error of the mean
        res = se["sum"] - x.mean() * se["size"]
        e = np.sqrt((res ** 2).sum()) / len(x)
        w, ls = x[x > 0].sum(), -x[x < 0].sum()
        print(f"  {name:<44} n {len(x):>6,} | win {(x > 0).mean():>4.0%} | avg {x.mean():+.3f}R (+/-{2 * e:.3f}) | "
              f"PF {w / ls:.2f} | {g[mode + '_pct'].mean():+.2%} in {g[mode + '_bars'].mean():.0f} sessions")

    P = (("2016-2023", lambda g: g[g["date"] < split]), ("LAST 3 YEARS", lambda g: g[g["date"] >= split]))
    for lab, cut in P:
        k = cut(K)
        print(f"\n================ {lab}: same signals, different entries ================")
        for md in MODES:
            line(md, k, md)
        b = k.dropna(subset=["EARLY"])
        yes, no = b[b["broke"] == True], b[b["broke"] == False]  # noqa: E712
        line("EARLY, when it did break out in 10", yes)
        line("EARLY, when it did not", no)
        line("control: near the high, not coiled", cut(T[T["g"] == "near"]))
        line("control: any liquid uptrend stock", cut(T[T["g"] == "any"]))
        print("  -- which early buys do better (EARLY, then the same signals with STOP) --")
        F = [("under 2% below the high", k["dist"] < .02), ("2-4% below the high", k["dist"] >= .02),
             ("6-month strength top 30%", k["rs"] >= .7), ("6-month strength top 10%", k["rs"] >= .9),
             ("6-month strength below top 30%", k["rs"] < .7),
             ("earnings within 12 sessions", k["earn"] <= 12),
             ("base stop under 2.5 ATR away", k["riskatr"] < 2.5), ("base stop 2.5+ ATR away", k["riskatr"] >= 2.5),
             ("volatile (ATR 3%+ of price)", k["atrp"] >= .03), ("quiet (ATR under 2%)", k["atrp"] < .02)]
        if lab.startswith("LAST"):
            F += [("breakout odds 70%+", k["p_fill"] >= .7), ("breakout odds 50-70%", k["p_fill"].between(.5, .7)),
                  ("breakout odds under 50%", k["p_fill"] < .5), ("+2R odds 28%+", k["p_win"] >= .28),
                  ("+2R odds under 20%", k["p_win"] < .20)]
        for name, q in F:
            line(name, k[q])
            line("      ... STOP", k[q], "STOP")
    print("\nEARLY by year:")
    for y, g in K.groupby(K["date"].dt.year):
        line(str(y), g)
        line("      ... STOP", g, "STOP")
    print("\nToday's stock list (survivorship bias): compare rows with each other, not with zero.")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s")
