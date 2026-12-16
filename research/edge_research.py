"""
More ways to raise win rate / profit per trade, tested on the whole US market (stocks the scanner
can trade: >= $10, >= $50M a day), 10 years, the scanner's own stop / trailing / time-exit rules.

NEW SETUPS (each entered at the next open, stop under the signal day's low, then the scanner's
trailing stop: +1R arms a 4-ATR trail, 40-session time exit, 5 bps slippage):
  EARNINGS GAP-UP : gaps up >= 4% on the earnings reaction day, holds the gain into the close,
                    on >= 2x normal volume (post-earnings drift). Earnings dates from Nasdaq's calendar.
  INSIDER BUYING  : open-market purchases by company insiders from SEC Form 4 filings
                    (cluster = 2+ insiders within 30 days, or one purchase >= $250k).

FILTERS ON YOUR EXISTING TREND / COIL TRADES:
  relative strength (6-month return percentile vs every other stock that day),
  distance to the 52-week high, a recent earnings gap-up, a recent insider purchase.

Run on GitHub Actions (workflow input "research_edges"). Each part is independent: if one data
source is unavailable, the others still run.
"""
import io
import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import breakout_model as bm  # noqa: E402
import signal_scanner as ss  # noqa: E402

YEARS = 10
GAP_MIN = 0.04
GAP_VOL = 2.0
CLUSTER_DAYS = 30
BIG_BUY = 250_000
SEC_UA = "StockScanner research stock-scanner-research@users.noreply.github.com"
NASDAQ_HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/120 Safari/537.36", "Accept": "application/json, text/plain, */*",
              "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}


# ------------------------------ data sources ------------------------------
def earnings_calendar(start: date, end: date) -> dict:
    """{symbol: set of report dates} from Nasdaq's daily earnings calendar."""
    days = [d.date() for d in pd.bdate_range(start, end)]

    def one(d):
        url = f"https://api.nasdaq.com/api/calendar/earnings?date={d.isoformat()}"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=NASDAQ_HDR), timeout=20) as r:
                    rows = (json.loads(r.read()).get("data") or {}).get("rows") or []
                return d, [(x.get("symbol") or "").strip().replace("/", "-") for x in rows]
            except Exception:
                time.sleep(1 + attempt)
        return d, None

    out, ok, fail = {}, 0, 0
    with ThreadPoolExecutor(6) as ex:
        for d, syms in ex.map(one, days):
            if syms is None:
                fail += 1
                continue
            ok += 1
            for s in syms:
                if s:
                    out.setdefault(s, set()).add(d)
    print(f"Earnings calendar: {ok} days fetched, {fail} failed, {sum(len(v) for v in out.values()):,} reports")
    return out


def insider_buys(start_year: int, end: date) -> pd.DataFrame:
    """Open-market insider purchases (Form 4, code P) from the SEC's quarterly Form 3/4/5 data sets."""
    frames = []
    for y in range(start_year, end.year + 1):
        for q in range(1, 5):
            if date(y, 3 * q - 2, 1) > end:
                break
            z, err = None, ""
            for host in ("https://www.sec.gov", "https://dcm.sec.gov"):
                url = f"{host}/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": SEC_UA, "Accept-Encoding": "identity"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        z = zipfile.ZipFile(io.BytesIO(r.read()))
                    break
                except Exception as exc:
                    err = str(exc)[:80]
            try:
                if z is None:
                    raise RuntimeError(err)
                names = {n.split("/")[-1].upper(): n for n in z.namelist()}

                def tsv(name, cols):
                    return pd.read_csv(z.open(names[name]), sep="\t", usecols=cols, dtype=str,
                                       on_bad_lines="skip", low_memory=False)
                sub = tsv("SUBMISSION.TSV", ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERTRADINGSYMBOL", "DOCUMENT_TYPE"])
                own = tsv("REPORTINGOWNER.TSV", ["ACCESSION_NUMBER", "RPTOWNERCIK"])
                tr = tsv("NONDERIV_TRANS.TSV", ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES",
                                               "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])
                tr = tr[(tr["TRANS_CODE"] == "P") & (tr["TRANS_ACQUIRED_DISP_CD"] == "A")].copy()
                tr["value"] = pd.to_numeric(tr["TRANS_SHARES"], errors="coerce") * \
                    pd.to_numeric(tr["TRANS_PRICEPERSHARE"], errors="coerce")
                v = tr.groupby("ACCESSION_NUMBER")["value"].sum().rename("value").reset_index()
                sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])]
                m = v.merge(sub, on="ACCESSION_NUMBER").merge(
                    own.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER", how="left")
                frames.append(m)
            except Exception as exc:
                print(f"  SEC {y}q{q} unavailable ({str(exc)[:80]})")
            time.sleep(0.3)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    df["filed"] = pd.to_datetime(df["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
    df["sym"] = df["ISSUERTRADINGSYMBOL"].str.strip().str.upper().str.replace(".", "-", regex=False)
    df = df.dropna(subset=["filed", "sym", "value"])
    df = df[df["value"] > 0]
    print(f"Insider purchases: {len(df):,} Form 4 filings, {df['sym'].nunique():,} companies")
    return df[["sym", "filed", "value", "RPTOWNERCIK"]]


def insider_signals(ins: pd.DataFrame, sym: str, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Per trading day: was there a qualifying insider signal filed that day (acted on next open)?"""
    g = ins[ins["sym"] == sym].sort_values("filed")
    cl = pd.Series(False, index=idx)
    big = pd.Series(False, index=idx)
    for r in g.itertuples():
        win = g[(g["filed"] > r.filed - pd.Timedelta(days=CLUSTER_DAYS)) & (g["filed"] <= r.filed)]
        i = idx.searchsorted(r.filed)            # first trading day on/after the filing
        if i >= len(idx):
            continue
        if win["RPTOWNERCIK"].nunique() >= 2:
            cl.iloc[i] = True
        if r.value >= BIG_BUY:
            big.iloc[i] = True
    return pd.DataFrame(dict(ins_cluster=cl, ins_big=big))


# --------------------------------- simulation ---------------------------------
def sim(d: pd.DataFrame, sig: np.ndarray, stop: np.ndarray, kind: str) -> list[dict]:
    """Enter at the next open after a signal; the scanner's stop / trailing / time-exit rules."""
    o, h, l, c, atr = (d[k].to_numpy() for k in ("open", "high", "low", "close", "atr"))
    slip = ss.SLIPPAGE_BPS / 10000.0
    out, pos = [], None
    for i in range(1, len(d)):
        if pos is None:
            p = i - 1
            if sig[p] and np.isfinite(stop[p]) and stop[p] < o[i]:
                e = o[i] * (1 + slip)
                pos = dict(entry=e, stop=stop[p], risk=e - stop[p], high=e, armed=False, i0=i, sig=p)
            else:
                continue
        px = None
        if l[i] <= pos["stop"]:
            px = min(o[i], pos["stop"]) * (1 - slip)
        elif i - pos["i0"] >= ss.MAX_HOLD_DAYS:
            px = c[i] * (1 - slip)
        if px is None:
            ss.update_trail(pos, h[i], atr[i])
            continue
        if pos["risk"] > 0:
            out.append(dict(kind=kind, r=(px - pos["entry"]) / pos["risk"], date=d.index[pos["sig"]]))
        pos = None
    return out


# ----------------------------------- main -----------------------------------
def main():
    end = date.today()
    start = end - timedelta(days=365 * YEARS)
    symbols = ss.all_us_stocks()
    try:
        cal = earnings_calendar(start, end)
    except Exception as exc:
        print(f"Earnings calendar failed ({exc})")
        cal = {}
    try:
        ins = insider_buys(start.year, end)
    except Exception as exc:
        print(f"Insider data failed ({exc})")
        ins = pd.DataFrame()

    data = ss.load_data(symbols + [ss.COIL_MARKET_SYMBOL], period=f"{YEARS}y")
    spy = data.pop(ss.COIL_MARKET_SYMBOL, None)
    spy_i = ss.add_indicators(spy) if spy is not None else None
    coil_mkt = ss.coil_market_ok_series(spy_i) if spy_i is not None and ss.COIL_REQUIRE_MARKET else None
    cand_rows = []

    trades, new, ret126 = [], [], {}
    ins_syms = set(ins["sym"]) if len(ins) else set()
    for k, (sym, raw) in enumerate(data.items()):
        if len(raw) < ss.MIN_BARS:
            continue
        d = ss.add_indicators(raw)
        ret126[sym] = (d["close"] / d["close"].shift(126) - 1).astype("float32")
        hi252 = d["high"].rolling(252).max()
        prev = d["close"].shift(1)
        gap = d["open"] / prev - 1
        vol_r = d["volume"] / d["vol_avg20"].shift(1)
        gap_up = (gap >= GAP_MIN) & (d["close"] >= d["open"]) & (vol_r >= GAP_VOL) & d["liquid"]
        # earnings reaction day = report day (before the open) or the session after (after the close)
        rep = cal.get(sym, set())
        if rep:
            rd = pd.DatetimeIndex(sorted(rep))
            day_of = d.index.isin(rd)
            day_after = pd.Series(day_of, index=d.index).shift(1, fill_value=False).to_numpy()
            is_earn = pd.Series(day_of | day_after, index=d.index)
        else:
            is_earn = pd.Series(False, index=d.index)
        e_gap = gap_up & is_earn
        o_gap = gap_up & ~is_earn
        stop_gap = np.minimum(d["low"], d["close"] - ss.ATR_STOP_MULT * d["atr"]).to_numpy()
        up200 = d["close"] > d["ema200"]
        if cal:
            new += sim(d, (e_gap).to_numpy(), stop_gap, "earn_gap")
            new += sim(d, (e_gap & up200).to_numpy(), stop_gap, "earn_gap_uptrend")
            new += sim(d, (e_gap & (gap >= 0.08)).to_numpy(), stop_gap, "earn_gap_8pct")
            new += sim(d, (o_gap).to_numpy(), stop_gap, "gap_no_earnings")
        isig = None
        if sym in ins_syms:
            isig = insider_signals(ins, sym, d.index)
            stop_ins = (d["close"] - 2 * d["atr"]).to_numpy()
            liq = d["liquid"].to_numpy()
            new += sim(d, isig["ins_cluster"].to_numpy() & liq, stop_ins, "insider_cluster")
            new += sim(d, isig["ins_big"].to_numpy() & liq, stop_ins, "insider_big")
            new += sim(d, (isig["ins_cluster"] | isig["ins_big"]).to_numpy() & liq & up200.to_numpy(),
                       stop_ins, "insider_any_uptrend")

        # context for the scanner's own trades
        recent_egap = e_gap.astype(int).rolling(20, min_periods=1).max().astype(bool)
        recent_ins = ((isig["ins_cluster"] | isig["ins_big"]).astype(int).rolling(90, min_periods=1).max().astype(bool)
                      if isig is not None else pd.Series(False, index=d.index))
        d = bm.add_labels(bm.add_features(d, spy_i))
        sel = d[d["cand"] & d["y_fill"].notna()]
        if len(sel):
            cand_rows.append(sel[bm.FEATURES + ["y_fill", "y_win"]].copy())
        if coil_mkt is not None:
            d["is_coil"] = d["is_coil"] & coil_mkt.reindex(d.index).ffill().fillna(False).astype(bool)
        pos = {t: i for i, t in enumerate(d.index)}
        for t in ss.simulate(d):
            i = pos[t["entry_date"]] - 1
            trades.append(dict(sym=sym, kind=t["kind"], r=t["r"], date=d.index[i],
                               near_hi=d["close"].iloc[i] / hi252.iloc[i] if hi252.iloc[i] > 0 else np.nan,
                               egap20=bool(recent_egap.iloc[i]), ins90=bool(recent_ins.iloc[i]),
                               cand=bool(d["cand"].iloc[i]), **{f: d[f].iloc[i] for f in bm.FEATURES}))
        if k % 300 == 0:
            print(f"  {k}/{len(data)} stocks processed")

    T, N = pd.DataFrame(trades), pd.DataFrame(new)
    R = pd.DataFrame(ret126)
    pct = R.rank(axis=1, pct=True)
    T["rs_pct"] = [pct.at[dt, s] if dt in pct.index else np.nan for dt, s in zip(T["date"], T["sym"])]
    split = T["date"].max() - pd.Timedelta(days=365 * 3)
    # breakout odds from a model fit only on the years before the last 3 (as in filters_research.py)
    C = pd.concat(cand_rows)
    m = bm.fit(C[C.index < split])
    tc = C[C.index >= split]
    m["cal_fill"] = bm._calib_map(bm.predict(m, tc)["p_fill"].to_numpy(), tc["y_fill"].to_numpy(float))
    T["p_fill"] = np.nan
    ok = T["cand"] & T[bm.FEATURES].notna().all(axis=1)
    if ok.any():
        T.loc[ok, "p_fill"] = bm.predict(m, T.loc[ok])["p_fill"].to_numpy()
    del C, tc
    yrs = (T["date"].max() - T["date"].min()).days / 365.25

    def line(name, g, y):
        rs = list(g["r"])
        print(f"  {name:<36} {len(rs) / y:6.0f}/yr | {ss.summarize(rs) if rs else 'no trades'}")

    def both(name, g):
        line(f"[{yrs:.0f}y] {name}", g, yrs)
        line(f"[3y] {name}", g[g["date"] >= split], 3)

    print("\n================ NEW SETUPS ================")
    if N.empty:
        print("  none (no earnings or insider data)")
    for kind, lab in (("earn_gap", "earnings gap-up >= 4%"), ("earn_gap_uptrend", "  ... and above its 200-day"),
                      ("earn_gap_8pct", "  ... gap >= 8%"), ("gap_no_earnings", "gap-up NOT on earnings"),
                      ("insider_cluster", "insider cluster buy (2+ in 30d)"), ("insider_big", "insider buy >= $250k"),
                      ("insider_any_uptrend", "insider buy, above 200-day")):
        if not N.empty and (N["kind"] == kind).any():
            both(lab, N[N["kind"] == kind])

    for kind in ("trend", "coil"):
        K = T[T["kind"] == kind]
        if K.empty:
            continue
        print(f"\n================ FILTERS ON {kind.upper()} ================")
        both("all trades", K)
        both("RS top 10% of market (6-month)", K[K["rs_pct"] >= .9])
        both("RS top 30%", K[K["rs_pct"] >= .7])
        both("RS below top 30%", K[K["rs_pct"] < .7])
        both("within 5% of 52-week high", K[K["near_hi"] >= .95])
        both("5-15% under 52-week high", K[(K["near_hi"] >= .85) & (K["near_hi"] < .95)])
        both("15%+ under 52-week high", K[K["near_hi"] < .85])
        if cal:
            both("earnings gap-up in last 20 sessions", K[K["egap20"]])
            both("no recent earnings gap-up", K[~K["egap20"]])
        if len(ins):
            both("insider buy in last 90 days", K[K["ins90"]])

    H = T[(T["kind"] == "trend") & (T["date"] >= split)]
    hi = H["p_fill"] >= ss.TREND_MIN_ODDS
    rs = H["rs_pct"] >= .7
    eg = H["egap20"]
    print(f"\n================ TREND, LAST 3 YEARS: ON TOP OF THE ODDS >= {ss.TREND_MIN_ODDS:.0%} RULE ================")
    line("odds >= 30% (current rule)", H[hi], 3)
    line("odds >= 30% + RS top 30%", H[hi & rs], 3)
    line("odds >= 30% + RS below top 30%", H[hi & ~rs], 3)
    line("odds >= 30% + recent earnings gap-up", H[hi & eg], 3)
    line("odds under 30% + recent earnings gap-up", H[~hi & eg], 3)
    line("odds >= 30% OR recent earnings gap-up", H[hi | eg], 3)
    line("(odds >= 30% OR earnings gap) + RS top 30%", H[(hi | eg) & rs], 3)
    if len(ins):
        line("odds >= 30% + insider buy in 90 days", H[hi & H["ins90"]], 3)

    print("\nA filter only counts if it beats 'all trades' in BOTH periods (10 years and the last 3), "
          "with enough trades. Stock list is today's (survivorship bias); cut-offs were set before looking.")


if __name__ == "__main__":
    main()
