"""
Three ways to pick better winners from the scanner's own TREND / COIL trades (whole market, 10 years,
the scanner's real entry and exit rules from simulate()):

  1. ODDS    : only take trades whose breakout odds are high. The odds model is refit on the
               years BEFORE the last 3, so the last 3 years are a fair, unseen test.
  2. BREADTH : % of all stocks above their 50-day average on the signal day.
  3. SECTOR  : how strong the stock's sector is (equal-weighted from every stock in that sector):
               its 3-month return rank among sectors, and whether the sector is above its 50-day.

Every filter is judged on average R per trade (what you make), win rate, and how many trades
it leaves. Run on GitHub Actions (workflow input "research_filters").
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import breakout_model as bm  # noqa: E402
import signal_scanner as ss  # noqa: E402

NASDAQ_SCREENER = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&download=true"
MIN_SECTOR_MEMBERS = 15


def sectors() -> dict:
    req = urllib.request.Request(NASDAQ_SCREENER, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
        "Accept": "application/json, text/plain, */*", "Origin": "https://www.nasdaq.com",
        "Referer": "https://www.nasdaq.com/"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            rows = json.loads(r.read())["data"]["rows"]
    except Exception as exc:
        print(f"Sector list unavailable ({exc}); sector tests skipped.")
        return {}
    out = {}
    for x in rows:
        sec = (x.get("sector") or "").strip()
        if sec:
            out[x["symbol"].strip().replace("/", "-").replace("^", "-P")] = sec
    print(f"Sector list: {len(out)} symbols, {len(set(out.values()))} sectors")
    return out


def main():
    symbols = ss.all_us_stocks()
    data = ss.load_data(symbols + [ss.COIL_MARKET_SYMBOL], period="10y")
    spy_raw = data.pop(ss.COIL_MARKET_SYMBOL, None)
    if spy_raw is None:
        raise SystemExit("No SPY data.")
    spy = ss.add_indicators(spy_raw)
    coil_mkt = ss.coil_market_ok_series(spy) if ss.COIL_REQUIRE_MARKET else None
    sec_of = sectors()

    above50, ret63, ret1 = {}, {}, {}
    cand_rows, trades = [], []
    for k, (sym, raw) in enumerate(data.items()):
        if len(raw) < ss.MIN_BARS:
            continue
        d = ss.add_indicators(raw)
        above50[sym] = (d["close"] > d["ema50"]).astype("int8").where(d["ema50"].notna())
        ret63[sym] = (d["close"] / d["close"].shift(63) - 1).astype("float32")
        ret1[sym] = d["close"].pct_change().astype("float32")
        d = bm.add_labels(bm.add_features(d, spy))
        sel = d[d["cand"] & d["y_fill"].notna()]
        if len(sel):
            c = sel[bm.FEATURES + ["y_fill", "y_win"]].copy()
            c["sym"] = sym
            cand_rows.append(c)
        if coil_mkt is not None:
            d["is_coil"] = d["is_coil"] & coil_mkt.reindex(d.index).ffill().fillna(False).astype(bool)
        pos = {t: i for i, t in enumerate(d.index)}
        for t in ss.simulate(d):
            i = pos[t["entry_date"]] - 1          # the signal close the decision is made on
            row = d.iloc[i]
            rec = dict(sym=sym, kind=t["kind"], r=t["r"], date=d.index[i], cand=bool(row["cand"]))
            rec.update({f: row[f] for f in bm.FEATURES})
            trades.append(rec)
        if k % 300 == 0:
            print(f"  {k}/{len(data)} stocks processed")

    T = pd.DataFrame(trades)
    C = pd.concat(cand_rows)
    if T.empty:
        raise SystemExit("No trades.")

    # ---- 1. odds model refit on the years before the last 3 ----
    split = C.index.max() - pd.Timedelta(days=365 * bm.HOLDOUT_YEARS)
    m = bm.fit(C[C.index < split])
    test_c = C[C.index >= split]
    raw_p = bm.predict(m, test_c)["p_fill"].to_numpy()
    m["cal_fill"] = bm._calib_map(raw_p, test_c["y_fill"].to_numpy(float))  # same scale as the live alerts
    filled = test_c["y_fill"].to_numpy() == 1
    m["cal_win"] = bm._calib_map(bm.predict({**m, "cal_fill": None}, test_c)["p_win"].to_numpy()[filled],
                                 test_c["y_win"].to_numpy(float)[filled])
    T["p_fill"] = np.nan
    T["ev"] = np.nan
    ok = T["cand"] & T[bm.FEATURES].notna().all(axis=1)
    if ok.any():
        p = bm.predict(m, T.loc[ok])
        T.loc[ok, "p_fill"] = p["p_fill"].to_numpy()
        T.loc[ok, "ev"] = p["ev"].to_numpy()

    # ---- 2. breadth ----
    A = pd.DataFrame(above50)
    breadth = A.mean(axis=1, skipna=True)
    breadth[A.notna().sum(axis=1) < 200] = np.nan
    T["breadth"] = breadth.reindex(T["date"]).to_numpy()
    T["breadth_up"] = (breadth - breadth.shift(10)).reindex(T["date"]).to_numpy() > 0

    # ---- 3. sector strength ----
    T["sector"] = T["sym"].map(sec_of).fillna("")
    T["sec_rank"] = np.nan
    T["sec_up"] = np.nan
    if sec_of:
        R63, R1 = pd.DataFrame(ret63), pd.DataFrame(ret1)
        members = pd.Series({s: sec_of.get(s, "") for s in R63.columns})
        big = [s for s, n in members[members != ""].value_counts().items() if n >= MIN_SECTOR_MEMBERS]
        med63 = pd.DataFrame({s: R63[members.index[members == s]].median(axis=1) for s in big})
        rank = med63.rank(axis=1, ascending=False)            # 1 = strongest sector that day
        idx = (1 + pd.DataFrame({s: R1[members.index[members == s]].mean(axis=1) for s in big}).fillna(0)).cumprod()
        up = idx > idx.ewm(span=50, adjust=False).mean()
        print(f"Sectors used ({len(big)}): " + ", ".join(big))
        for s in big:
            mk = T["sector"] == s
            T.loc[mk, "sec_rank"] = rank[s].reindex(T.loc[mk, "date"]).to_numpy()
            T.loc[mk, "sec_up"] = up[s].astype(float).reindex(T.loc[mk, "date"]).to_numpy()
        n_sec = len(big)
    else:
        n_sec = 0

    # ---- report ----
    years = (T["date"].max() - T["date"].min()).days / 365.25
    test_years = bm.HOLDOUT_YEARS

    def line(name, g, yrs):
        rs = list(g["r"])
        tag = f"{len(rs) / yrs:5.0f}/yr" if yrs else ""
        print(f"  {name:<34} {tag} | {ss.summarize(rs) if rs else 'no trades'}")

    for kind in ("trend", "coil"):
        K = T[T["kind"] == kind]
        if K.empty:
            continue
        H = K[K["date"] >= split]
        print(f"\n================ {kind.upper()} ================")
        print(f"All {years:.0f} years:")
        line("all trades", K, years)
        print(f"Last {test_years} years (unseen by the odds model):")
        line("all trades", H, test_years)

        print("\n1. BREAKOUT ODDS (last 3 years, live-alert scale):")
        line("no odds (fresh breakout / not a candidate)", H[H["p_fill"].isna()], test_years)
        for lo, hi, lab in ((0, .3, "odds under 30%"), (.3, .5, "odds 30-50%"), (.5, .7, "odds 50-70%"), (.7, 1.01, "odds 70%+")):
            line(lab, H[(H["p_fill"] >= lo) & (H["p_fill"] < hi)], test_years)
        o = H.dropna(subset=["p_fill"])
        if len(o) >= 30:
            q = o["p_fill"].quantile([1 / 3, 2 / 3]).to_numpy()
            print(f"  thirds by odds (cuts at {q[0]:.0%} / {q[1]:.0%}):")
            line("  bottom third", o[o["p_fill"] < q[0]], test_years)
            line("  middle third", o[(o["p_fill"] >= q[0]) & (o["p_fill"] < q[1])], test_years)
            line("  top third", o[o["p_fill"] >= q[1]], test_years)
            qe = o["ev"].quantile([1 / 3, 2 / 3]).to_numpy()
            line("  top third by expected value", o[o["ev"] >= qe[1]], test_years)

        print("\n2. MARKET BREADTH (% of stocks above their 50-day) on the signal day:")
        for per, G, yrs in ((f"{years:.0f}y", K, years), ("3y", H, test_years)):
            line(f"[{per}] under 40%", G[G["breadth"] < .4], yrs)
            line(f"[{per}] 40-60%", G[(G["breadth"] >= .4) & (G["breadth"] < .6)], yrs)
            line(f"[{per}] over 60%", G[G["breadth"] >= .6], yrs)
            line(f"[{per}] breadth rising (vs 10 days ago)", G[G["breadth_up"]], yrs)
            line(f"[{per}] breadth falling", G[~G["breadth_up"]], yrs)

        if n_sec:
            top, bot = 3, n_sec - 2
            print(f"\n3. SECTOR STRENGTH (rank of the stock's sector by 3-month return, 1 = best of {n_sec}):")
            for per, G, yrs in ((f"{years:.0f}y", K, years), ("3y", H, test_years)):
                line(f"[{per}] top 3 sectors", G[G["sec_rank"] <= top], yrs)
                line(f"[{per}] middle sectors", G[(G["sec_rank"] > top) & (G["sec_rank"] < bot)], yrs)
                line(f"[{per}] bottom 3 sectors", G[G["sec_rank"] >= bot], yrs)
                line(f"[{per}] sector above its 50-day", G[G["sec_up"] == 1], yrs)
                line(f"[{per}] sector below its 50-day", G[G["sec_up"] == 0], yrs)
                line(f"[{per}] sector unknown", G[G["sec_rank"].isna()], yrs)

        print("\nCOMBINED (last 3 years):")
        b = H["breadth"] >= .5
        s = H["sec_up"] == 1 if n_sec else pd.Series(True, index=H.index)
        hi_odds = H["p_fill"] >= (o["p_fill"].quantile(2 / 3) if len(o) >= 30 else .5)
        line("breadth >= 50%", H[b], test_years)
        if n_sec:
            line("sector above 50-day", H[s], test_years)
            line("breadth >= 50% + sector above 50-day", H[b & s], test_years)
        line("top-third odds + breadth >= 50%", H[hi_odds & b], test_years)
        if n_sec:
            line("top-third odds + breadth + sector", H[hi_odds & b & s], test_years)

    out = Path(__file__).with_name("filters_trades.csv")
    T.drop(columns=bm.FEATURES).to_csv(out, index=False)
    print(f"\nSaved {out.name}. Avg R is what counts: a filter that raises win rate but lowers avg R, "
          "or leaves too few trades a year, is not an improvement. Stock list is today's (survivorship), "
          "and breadth / sector cut-offs were picked before looking, so they are not tuned.")


if __name__ == "__main__":
    main()
