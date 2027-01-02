"""
Which market gauge best tells when breakouts work? SPY (current filter) vs alternatives.

Gauges, all known at the close of the signal day:
  spy_trend   SPY > 50-day > 200-day (the current COIL filter)
  spy_200     SPY above its 200-day
  rsp_trend   equal-weight S&P 500 (RSP) > 50-day > 200-day
  iwm_trend   small caps (IWM) > 50-day > 200-day
  breadth     % of the liquid US market above its 50-day average (> 50% = on)
  nhnl        new 60-day highs minus new lows, % of the market (> 0 = on)
  follow      of stocks that made a new 60-day high in the last 20 sessions, % still above
              that breakout level (> 50% = on)
  vix_low     VIX below 20
  vix_term    VIX below VIX3M (no panic / backwardation)
  credit      HYG / LQD above its 50-day average (risk appetite)
  sector      the stock's own sector ETF > 50-day > 200-day

1. Real TREND and COIL trades (signal_scanner.simulate, real exits, NO market filter), split by
   each gauge: average R when it is on vs off and how many trades it keeps.
2. The breakout odds model refitted on data before the last 3 years with each gauge added,
   compared on the held-out 3 years.

    python research/regime_research.py
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import breakout_model as bm  # noqa: E402
import signal_scanner as s  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


SECTOR_ETF = {"Technology": "XLK", "Healthcare": "XLV", "Financial Services": "XLF",
              "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Industrials": "XLI",
              "Energy": "XLE", "Utilities": "XLU", "Real Estate": "XLRE", "Basic Materials": "XLB",
              "Communication Services": "XLC"}
MARKET = ["SPY", "RSP", "IWM", "^VIX", "^VIX3M", "HYG", "LQD"] + sorted(set(SECTOR_ETF.values()))

symbols = s.get_universe("all")
mk = s.load_data(MARKET, period="10y")
for k in MARKET:
    if k not in mk:
        try:
            mk[k] = s.fetch(k, period="10y")
        except Exception as exc:
            log(f"  {k} failed: {exc!r}")
log(f"market series: {sorted(mk)}")
data = {k: v for k, v in s.load_data(symbols, period="10y").items() if len(v) >= s.MIN_BARS}
spy = s.add_indicators(mk["SPY"])
log(f"prices: {len(data)} stocks")


def trend(sym):
    if sym not in mk or mk[sym].empty:
        return None
    d = mk[sym]
    c = d["close"]
    e50, e200 = c.ewm(span=50, adjust=False).mean(), c.ewm(span=200, adjust=False).mean()
    return ((c > e50) & (e50 > e200)).where(np.arange(len(c)) >= 200)


# ------------------------------------------------------------------ stock-level work
dfs = {k: bm.add_features(s.add_indicators(v), spy) for k, v in data.items()}
log("indicators done")

above = pd.DataFrame({k: (d["close"] > d["ema50"]).astype(float) for k, d in dfs.items()})
hi = pd.DataFrame({k: d["broke"].astype(float) for k, d in dfs.items()})
lo = pd.DataFrame({k: (d["close"] <= d["low"].rolling(60).min().shift(1)).astype(float) for k, d in dfs.items()})
count = above.notna().sum(axis=1)


def follow_series(d):
    """1 if the stock's latest 60-day-high breakout (within 20 sessions) is still holding, 0 if not."""
    lvl = d["resistance"].where(d["broke"])
    pos = pd.Series(np.where(d["broke"], np.arange(len(d)), np.nan), index=d.index).ffill()
    lvl = lvl.ffill()
    age = np.arange(len(d)) - pos
    out = (d["close"] >= lvl).astype(float)
    return out.where((age >= 1) & (age <= 20))


fol = pd.DataFrame({k: follow_series(d) for k, d in dfs.items()})
ok = count >= 0.5 * count.max()

G = pd.DataFrame(index=spy.index)
G["spy_trend"] = s.coil_market_ok_series(spy).astype(float)
G["spy_200"] = (spy["close"] > spy["ema200"]).astype(float)
for name, sym in (("rsp_trend", "RSP"), ("iwm_trend", "IWM")):
    t = trend(sym)
    G[name] = t.reindex(G.index).astype(float) if t is not None else np.nan
G["breadth_pct"] = above.mean(axis=1).where(ok).reindex(G.index)
G["nhnl_pct"] = ((hi.sum(axis=1) - lo.sum(axis=1)) / count).where(ok).reindex(G.index)
G["follow_pct"] = fol.mean(axis=1).where(ok & (fol.notna().sum(axis=1) >= 30)).reindex(G.index)
G["breadth"] = (G["breadth_pct"] > 0.5).astype(float).where(G["breadth_pct"].notna())
G["nhnl"] = (G["nhnl_pct"] > 0).astype(float).where(G["nhnl_pct"].notna())
G["follow"] = (G["follow_pct"] > 0.5).astype(float).where(G["follow_pct"].notna())
vix = mk.get("^VIX")
vix3 = mk.get("^VIX3M")
if vix is not None:
    v = vix["close"].reindex(G.index).ffill()
    G["vix_level"] = v
    G["vix_low"] = (v < 20).astype(float)
    if vix3 is not None:
        G["vix_term"] = (v < vix3["close"].reindex(G.index).ffill()).astype(float)
if "HYG" in mk and "LQD" in mk:
    ratio = (mk["HYG"]["close"] / mk["LQD"]["close"]).dropna()
    G["credit"] = (ratio > ratio.rolling(50).mean()).astype(float).where(ratio.rolling(50).count() == 50) \
        .reindex(G.index).ffill()
sec_trend = {etf: trend(etf) for etf in set(SECTOR_ETF.values())}
log("market gauges: " + ", ".join(f"{c} {G[c].notna().mean():.0%}" for c in G.columns))


# sector of each stock (Yahoo profile)
def sector_of(sym):
    import yfinance as yf
    for k in range(3):
        try:
            return sym, (yf.Ticker(sym).info or {}).get("sector")
        except Exception:
            time.sleep(2 * (k + 1))
    return sym, None


with ThreadPoolExecutor(8) as ex:
    sector = dict(ex.map(sector_of, list(dfs)))
log(f"sectors: {sum(v is not None for v in sector.values())} of {len(dfs)} known")

GATES = ["spy_trend", "spy_200", "rsp_trend", "iwm_trend", "breadth", "nhnl", "follow", "vix_low", "vix_term",
         "credit", "sector"]
GATES = [g for g in GATES if g == "sector" or g in G.columns]

for k, d in dfs.items():
    g = G.reindex(d.index)
    for c in G.columns:
        d["g_" + c] = g[c].to_numpy()
    etf = SECTOR_ETF.get(sector.get(k) or "")
    st = sec_trend.get(etf) if etf else None
    d["g_sector"] = st.reindex(d.index).astype(float).to_numpy() if st is not None else np.nan

# ------------------------------------------------------------------ trades, no market filter
split = max(d.index.max() for d in dfs.values()) - pd.Timedelta(days=365 * bm.HOLDOUT_YEARS)
rows = []
for sym, d in dfs.items():
    for t in s.simulate(d):  # is_coil here has no market filter
        sig = d.index[d.index.get_loc(t["entry_date"]) - 1]
        rows.append(dict(kind=t["kind"], r=t["r"], held_out=sig >= split,
                         **{c: d.at[sig, "g_" + c] for c in GATES}))
tr = pd.DataFrame(rows)
log(f"trades: {len(tr):,}")


def stat(a):
    a = np.asarray(a)
    if len(a) < 30:
        return f"{len(a):5d} tr (too few)"
    w, l_ = a[a > 0].sum(), abs(a[a < 0].sum())
    return f"{len(a):5d} tr win {(a > 0).mean():3.0%} avg {a.mean():+.2f}R PF {w / l_ if l_ else np.nan:4.2f}"


for kind in ("coil", "trend"):
    k = tr[tr["kind"] == kind]
    for period, sub in (("ALL 10 YEARS", k), ("LAST 3 YEARS (held out)", k[k["held_out"]])):
        print(f"\n===== {kind.upper()} trades, {period}, no market filter: {stat(sub['r'])}")
        print(f"  {'gauge':<11}{'ON (would trade)':<44}{'OFF (would skip)':<44}{'kept':>6}{'gain':>8}")
        base = sub["r"].mean()
        for gname in GATES:
            on, off = sub[sub[gname] == 1], sub[sub[gname] == 0]
            if len(on) + len(off) == 0:
                continue
            kept = len(on) / (len(on) + len(off))
            print(f"  {gname:<11}{stat(on['r']):<44}{stat(off['r']):<44}{kept:>6.0%}"
                  f"{on['r'].mean() - base:>+8.2f}")

# ------------------------------------------------------------------ odds model with each gauge
log("odds model comparison ...")
parts = []
for sym, d in dfs.items():
    d = bm.add_labels(d)
    sel = d[d["cand"] & d["y_fill"].notna()]
    if len(sel):
        cols = bm.FEATURES + ["g_" + c for c in G.columns] + ["g_sector", "y_fill", "y_win", "y_r"]
        parts.append(sel[cols])
ds = pd.concat(parts)
gcols = [c for c in ds.columns if c.startswith("g_")]
ds[gcols] = ds[gcols].fillna(ds[gcols].median())
train_rows, test_rows = ds[ds.index < split], ds[ds.index >= split].reset_index(drop=True)
base_features = list(bm.FEATURES)
SETS = {
    "current model (SPY trend input)": [],
    "+ breadth & new highs/lows": ["g_breadth_pct", "g_nhnl_pct"],
    "+ breakout follow-through": ["g_follow_pct"],
    "+ RSP / IWM trend": ["g_rsp_trend", "g_iwm_trend"],
    "+ VIX level & term": [c for c in ("g_vix_level", "g_vix_term") if c in ds],
    "+ credit": [c for c in ("g_credit",) if c in ds],
    "+ sector trend": ["g_sector"],
    "+ all gauges": [c for c in gcols if c not in ("g_spy_trend",)],
}
print(f"\nOdds model, trained before {split.date()}, tested after ({len(test_rows):,} candidate days):")
print(f"  {'inputs':<34}{'breakout AUC':>13}{'+2R AUC':>9}{'top-third avg R':>17}{'bottom-third':>14}")
for name, extra in SETS.items():
    bm.FEATURES = base_features + extra
    m = bm.fit(train_rows)
    p = bm.predict(m, test_rows)
    filled = test_rows["y_fill"] == 1
    q1, q2 = p["p_win"].quantile([1 / 3, 2 / 3])
    print(f"  {name:<34}{bm._auc(test_rows['y_fill'], p['p_fill']):>13.3f}"
          f"{bm._auc(test_rows.loc[filled, 'y_win'], p.loc[filled, 'p_win']):>9.3f}"
          f"{test_rows.loc[p['p_win'] >= q2, 'y_r'].mean():>+17.3f}{test_rows.loc[p['p_win'] <= q1, 'y_r'].mean():>+14.3f}")
bm.FEATURES = base_features

today = G.dropna(how="all").iloc[-1]
print("\nGauges on the latest day:", ", ".join(f"{c}={today[c]:.2f}" for c in G.columns if pd.notna(today[c])))
log("done")
