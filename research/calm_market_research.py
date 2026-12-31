"""Which alerts make money in which market? Each live rule, replayed with the live results code (ss.track_replay), by market state.
Calm = SPY daily range (ATR / price) under 1.75%. Uptrend = price > 50-day > 200-day (the breakout filter)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signal_scanner as ss  # noqa: E402
from early_reversal_research import st, thin  # noqa: E402

STATES = ("calm, uptrend", "calm, weak, SPY over 200-day", "calm, SPY under 200-day", "volatile")


def main():
    data = ss.load_data(ss.all_us_stocks() + [ss.COIL_MARKET_SYMBOL], period="10y")
    spy = ss.add_indicators(data.pop(ss.COIL_MARKET_SYMBOL))
    up, sw, o200 = ss.coil_market_ok_series(spy), spy["atr"] / spy["close"], spy["close"] > spy["ema200"]
    state = pd.Series(np.select([sw >= ss.REV_MIN_SPY_RANGE, up, o200], [3, 0, 1], default=2), index=spy.index)
    state.iloc[:ss.WARMUP] = -1
    c0 = pd.DataFrame({s: d["close"] for s, d in data.items()})
    rs = (c0 / c0.shift(126) - 1).rank(axis=1, pct=True)
    rng, rows = np.random.default_rng(4), []
    for k, (sym, raw) in enumerate(data.items()):
        if len(raw) < ss.MIN_BARS:
            continue
        d = ss.add_indicators(raw)
        r = rs[sym].reindex(d.index)
        ok, strong = d["liquid"] & d["score"].notna(), r >= .7
        elig = ok & strong & (d["close"] > d["ema200"]) & (d["ema50"] > d["ema200"]) & (d["ema200"] > d["ema200"].shift(20)) \
            & (d["atr"] / d["close"] >= ss.DIP_MIN_ATR_PCT)
        rnd = pd.Series(rng.random(len(d)), index=d.index)
        tr = ss.trend_signal(d)
        S = {"Buy the dip": (d["is_dip"] & strong, "dip"),
             "  random day, same dip orders": (elig & (rnd < .05), "dip"),
             "TREND, strong, not broken out": (tr & strong & ~d["broke"], "trend"),
             "TREND, already broken out": (tr & d["broke"], "trend"),
             "Breakout buy-stop (coil)": (d["is_coil"], "coil"),
             "Early buy (coil at next open)": (d["is_coil"] & ((d["close"] - d["coil_stop"]) / d["close"] >= ss.EARLY_MIN_STOP), "early"),
             "Reversal, higher low": (ok & d["rev_higher_low"], "rev"),
             "Reversal, back over 20-day": (ok & d["rev_reclaim"], "rev"),
             "  random day, reversal exits": (ok & (rnd < .01), "rev")}
        lc, la = d["close"].to_numpy(), d["atr"].to_numpy()
        for name, (m, kind) in S.items():
            for t in thin(np.flatnonzero(m.fillna(False).to_numpy(bool))):
                w = d.iloc[t:t + 58]
                if len(w) < 2:
                    continue
                x, c, a = d.iloc[t], lc[t], la[t]
                rec = dict(kind=kind, signal_date=str(d.index[t].date()), close=c, status="waiting")
                if kind == "dip":
                    rec.update(limit=c - ss.DIP_LIMIT_ATR * a, atr=a)
                elif kind == "trend":
                    rec.update(stop=x["stop"], max_entry=c + ss.MAX_CHASE_ATR * a, target=c + x["rr"] * (c - x["stop"]))
                elif kind == "coil":
                    rec.update(stop=x["coil_stop"], trigger=x["coil_trigger"])
                elif kind == "early":
                    rec.update(stop=x["coil_stop"], max_entry=x["coil_trigger"])
                else:
                    rec.update(stop=x["rev_stop"], max_entry=c + ss.MAX_CHASE_ATR * a)
                ss.track_replay(rec, w)
                if rec["status"] == "closed":
                    pc = (rec["r"] * rec["risk"] / rec["entry"])
                    rows.append((name, d.index[t], rec["r"], pc))
        if k % 400 == 0:
            print(k, flush=True)
    R = pd.DataFrame(rows, columns=["s", "date", "r", "pct"])
    R["state"] = state.reindex(R["date"]).to_numpy()
    split = spy.index[-1] - pd.Timedelta(days=3 * 365)
    print(f"RESULTS split {split.date()} (left: before | right: last 3 years)")
    for i, lab in enumerate(STATES):
        print(f"--- {lab}: {(state == i).mean():.0%} of days")
        for s in dict.fromkeys(R["s"]):
            g = R[(R["s"] == s) & (R["state"] == i)]
            print(f"  {s:<31}{st(g[g['date'] < split])}| {st(g[g['date'] >= split])} avg {g['pct'].mean():+.2%}")
    print("--- calm weak, SPY over 200-day, by year")
    for s in ("Buy the dip", "Reversal, back over 20-day", "Breakout buy-stop (coil)", "TREND, strong, not broken out"):
        g = R[(R["s"] == s) & (R["state"] == 1)]
        print(f"  {s}: " + "  ".join(f"{y}:n{len(v)} {(v['r'] > 0).mean():.0%} {v['r'].mean():+.2f}" for y, v in g.groupby(g["date"].dt.year)))
    print("last states", {str(i.date()): STATES[int(v)] for i, v in state.tail(4).items()}, "\nEND")


if __name__ == "__main__":
    main()
